"""Compact RGB probabilistic depth model with shared recurrent refinement."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


VARIANTS = ("control", "recurrent")


def conv_bn_act(cin, cout, kernel=1, stride=1, groups=1, act=True):
    layers = [
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


def depthwise_separable(cin, cout):
    return nn.Sequential(conv_bn_act(cin, cin, 3, groups=cin), conv_bn_act(cin, cout))


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride=1, expansion=4):
        super().__init__()
        hidden = cin * expansion
        self.residual = stride == 1 and cin == cout
        self.block = nn.Sequential(
            conv_bn_act(cin, hidden),
            conv_bn_act(hidden, hidden, 3, stride, groups=hidden),
            conv_bn_act(hidden, cout, act=False),
        )

    def forward(self, inputs):
        output = self.block(inputs)
        return inputs + output if self.residual else output


class UpFuse(nn.Module):
    def __init__(self, cin, skip_channels, cout):
        super().__init__()
        self.main = conv_bn_act(cin, cout)
        self.skip = conv_bn_act(skip_channels, cout)
        self.refine = depthwise_separable(cout, cout)

    def forward(self, inputs, skip):
        inputs = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.main(inputs) + self.skip(skip))


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell with reset/update gates and a 3x3 candidate."""
    def __init__(self, input_channels, hidden_channels):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, inputs, hidden):
        reset, update = self.gates(torch.cat([inputs, hidden], dim=1)).sigmoid().chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat([inputs, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate


class RecurrentProbDepth(nn.Module):
    """RGB encoder-decoder followed by one or more shared ConvGRU updates.

    The decoder feature is computed once. Each recurrent iteration updates a
    quarter-resolution hidden state and shared heads refine log-depth and
    predict log-variance. Iteration zero starts from a constant log-depth prior.
    """
    def __init__(self, variant="control", steps=None, max_depth=10.0, min_depth=1e-3):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant}")
        expected_steps = 1 if variant == "control" else 3
        self.variant = variant
        self.steps = expected_steps if steps is None else int(steps)
        if self.steps < 1:
            raise ValueError("steps must be at least one")
        if variant == "control" and self.steps != 1:
            raise ValueError("the control variant uses exactly one step")
        if variant == "recurrent" and self.steps < 2:
            raise ValueError("the recurrent variant needs at least two steps")
        self.max_depth = float(max_depth)
        self.min_depth = float(min_depth)
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        channels = (24, 32, 64, 112, 192)
        self.stem = conv_bn_act(3, channels[0], 3, 2)
        self.stages = nn.ModuleList([
            nn.Sequential(InvertedResidual(24, 32, 2), InvertedResidual(32, 32)),
            nn.Sequential(InvertedResidual(32, 64, 2), InvertedResidual(64, 64), InvertedResidual(64, 64)),
            nn.Sequential(InvertedResidual(64, 112, 2), InvertedResidual(112, 112), InvertedResidual(112, 112)),
            nn.Sequential(InvertedResidual(112, 192, 2), InvertedResidual(192, 192), InvertedResidual(192, 192)),
        ])
        self.up4 = UpFuse(192, 112, 112)
        self.up3 = UpFuse(112, 64, 64)
        self.up2 = UpFuse(64, 32, 32)
        self.gru = ConvGRUCell(32 + 2, 32)
        self.depth_delta = nn.Sequential(depthwise_separable(32, 32), nn.Conv2d(32, 1, 3, padding=1))
        self.log_variance = nn.Sequential(depthwise_separable(32, 32), nn.Conv2d(32, 1, 3, padding=1))
        self.initial_log_depth = math.log(min(2.5, self.max_depth))

    def forward(self, rgb):
        height, width = rgb.shape[-2:]
        x = (rgb - self.rgb_mean) / self.rgb_std
        f1 = self.stem(x)
        f2 = self.stages[0](f1)
        f3 = self.stages[1](f2)
        f4 = self.stages[2](f3)
        f5 = self.stages[3](f4)
        decoded = self.up4(f5, f4)
        decoded = self.up3(decoded, f3)
        decoded = self.up2(decoded, f2)

        quarter_size = decoded.shape[-2:]
        hidden = torch.zeros_like(decoded)
        mu = decoded.new_full((rgb.shape[0], 1, *quarter_size), self.initial_log_depth)
        log_var = torch.zeros_like(mu)
        for _ in range(self.steps):
            recurrent_input = torch.cat([decoded, mu, log_var], dim=1)
            hidden = self.gru(recurrent_input, hidden)
            mu = (mu + self.depth_delta(hidden)).clamp(math.log(self.min_depth), math.log(self.max_depth))
            log_var = self.log_variance(hidden).clamp(-6.0, 4.0)

        mu = F.interpolate(mu, size=(height, width), mode="bilinear", align_corners=False)
        log_var = F.interpolate(log_var, size=(height, width), mode="bilinear", align_corners=False)
        return mu.exp(), mu, log_var
