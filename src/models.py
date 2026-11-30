"""Models for the 2x2 ablation {bilinear, DySample} x {no context, 4-direction GRU context}.

E0   MobileNetV2-style encoder + U-Net decoder, bilinear upsampling            (baseline)
E0R  E0 + four-directional GRU pooling at the 1/32 bottleneck                 ("E0 + RNN")
E1   E0 with every bilinear upsample replaced by DySample                       ("E1")
E1R  E1 + four-directional GRU pooling at the 1/32 bottleneck                 ("E1 + RNN")

The encoder and the decoder's convolutional blocks are identical in all four models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_DMIN, LOG_DMAX = float(torch.log(torch.tensor(1e-3))), float(torch.log(torch.tensor(10.0)))


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block (expand 1x1 -> depthwise 3x3 -> project 1x1)."""

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res = (stride == 1 and inp == oup)
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(inp, hidden_dim, 1, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, bias=False), nn.BatchNorm2d(oup),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)


class DWSepConv(nn.Module):
    """Depthwise-separable 3x3 conv + BN + ReLU."""

    def __init__(self, inp, oup):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inp, inp, 3, 1, 1, groups=inp, bias=False), nn.BatchNorm2d(inp), nn.ReLU(inplace=True),
            nn.Conv2d(inp, oup, 1, bias=False), nn.BatchNorm2d(oup), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DySample2x(nn.Module):
    """Dynamic point-sampling 2x upsampler (Liu et al., "Learning to Upsample by Learning to Sample", ICCV 2023),
    LP variant with a dynamic scope factor.

    Every output pixel samples the input at (regular sub-pixel position + learned offset). Offsets are predicted by
    a 1x1 conv, scaled by 0.5*sigmoid(scope), and applied per channel group via grid_sample. The offset conv is
    zero-initialised, so the module starts out as plain bilinear-like point sampling.
    """

    def __init__(self, in_ch, groups=4):
        super().__init__()
        self.groups = groups
        self.offset = nn.Conv2d(in_ch, 2 * groups * 4, kernel_size=1)
        self.scope = nn.Conv2d(in_ch, 2 * groups * 4, kernel_size=1)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.scope.weight); nn.init.constant_(self.scope.bias, 0.0)
        g = torch.tensor([-0.25, 0.25])
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("init_pos", torch.stack([gx, gy], dim=0).reshape(1, 2, 1, 4, 1, 1))

    def forward(self, x, out_size=None):
        B, C, H, W = x.shape
        off = self.offset(x) * (0.5 * torch.sigmoid(self.scope(x)))
        off = off.view(B, 2, self.groups, 4, H, W) + self.init_pos
        off = off.permute(0, 1, 2, 4, 3, 5).reshape(B, 2, self.groups, H, 2, 2, W)
        off = off.permute(0, 2, 3, 4, 6, 5, 1).reshape(B * self.groups, 2 * H, 2 * W, 2)
        ys = torch.linspace(-1.0 + 1.0 / (2 * H), 1.0 - 1.0 / (2 * H), 2 * H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1.0 + 1.0 / (2 * W), 1.0 - 1.0 / (2 * W), 2 * W, device=x.device, dtype=x.dtype)
        by, bx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([bx, by], dim=-1).unsqueeze(0)
        norm = torch.tensor([2.0 / W, 2.0 / H], device=x.device, dtype=x.dtype).view(1, 1, 1, 2)
        grid = base + off * norm
        xg = x.reshape(B * self.groups, C // self.groups, H, W)
        out = F.grid_sample(xg.float(), grid.float(), mode="bilinear", padding_mode="border", align_corners=False)
        out = out.to(x.dtype).reshape(B, C, 2 * H, 2 * W)
        if out_size is not None and out.shape[-2:] != tuple(out_size):
            out = F.interpolate(out, size=out_size, mode="bilinear", align_corners=False)
        return out


class DecoderBlock(nn.Module):
    """U-Net decoder block: 2x upsample (bilinear or DySample) -> concat skip -> 2 x DWSepConv."""

    def __init__(self, in_ch, skip_ch, out_ch, up="bilinear"):
        super().__init__()
        self.up_mode = up
        if up == "dysample":
            self.up = DySample2x(in_ch, groups=4)
        self.refine = nn.Sequential(DWSepConv(in_ch + skip_ch, out_ch), DWSepConv(out_ch, out_ch))

    def forward(self, x, skip):
        if self.up_mode == "bilinear":
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        else:
            x = self.up(x, out_size=skip.shape[-2:])
        return self.refine(torch.cat([x, skip], dim=1))


class FourDirRNNPool(nn.Module):
    """ReNet-style bottleneck context ("RNN pooling").

    192 -> 64 channels (1x1 conv), then four GRUs (hidden 64) scan the 8x10 bottleneck left->right, right->left,
    top->bottom and bottom->top. The four position-aligned outputs are concatenated (256 ch), projected back to
    192 ch and added residually. The fuse BN gamma is zero-initialised, so the block starts as an identity.
    The recurrence runs in fp32 (autocast disabled) for stability.
    """

    def __init__(self, ch=192, red=64, hid=64):
        super().__init__()
        self.hid = hid
        self.reduce = nn.Sequential(nn.Conv2d(ch, red, 1, bias=False), nn.BatchNorm2d(red), nn.ReLU(inplace=True))
        self.cells = nn.ModuleList(nn.GRUCell(red, hid) for _ in range(4))
        self.fuse = nn.Sequential(nn.Conv2d(4 * hid, ch, 1, bias=False), nn.BatchNorm2d(ch))
        nn.init.zeros_(self.fuse[1].weight)

    def _scan(self, cell, seq):
        N, L, _ = seq.shape
        h = seq.new_zeros(N, self.hid)
        outs = []
        for t in range(L):
            h = cell(seq[:, t], h)
            outs.append(h)
        return torch.stack(outs, dim=1)

    def forward(self, x):
        B, _, H, W = x.shape
        r = self.reduce(x).float()
        C = r.shape[1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            sh = r.permute(0, 2, 3, 1).reshape(B * H, W, C)      # rows as sequences
            sv = r.permute(0, 3, 2, 1).reshape(B * W, H, C)      # columns as sequences
            lr = self._scan(self.cells[0], sh)
            rl = self._scan(self.cells[1], sh.flip(1)).flip(1)
            tb = self._scan(self.cells[2], sv)
            bt = self._scan(self.cells[3], sv.flip(1)).flip(1)
            hz = torch.cat([lr, rl], dim=-1).reshape(B, H, W, 2 * self.hid).permute(0, 3, 1, 2)
            vt = torch.cat([tb, bt], dim=-1).reshape(B, W, H, 2 * self.hid).permute(0, 3, 2, 1)
            ctx = torch.cat([hz, vt], dim=1)
        return x + self.fuse(ctx.to(x.dtype))


def _head():
    return nn.Sequential(nn.Conv2d(24, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                         nn.Conv2d(16, 1, 3, padding=1))


class DepthNet(nn.Module):
    """Encoder: stem + 4 MobileNetV2 stages (24/32/64/112/192 ch, strides 2..32).
    Decoder: 4 U-Net blocks (192->112->64->32->24), final 2x upsample, 3x3 head predicting log-depth."""

    def __init__(self, up="bilinear", rnn="none"):
        super().__init__()
        assert up in ("bilinear", "dysample") and rnn in ("none", "gru")
        self.up_mode, self.rnn_mode = up, rnn
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU6(inplace=True))
        self.stage1 = nn.Sequential(InvertedResidual(24, 24, 1, 2), InvertedResidual(24, 32, 2, 4), InvertedResidual(32, 32, 1, 4))
        self.stage2 = nn.Sequential(InvertedResidual(32, 64, 2, 4), InvertedResidual(64, 64, 1, 4), InvertedResidual(64, 64, 1, 4))
        self.stage3 = nn.Sequential(InvertedResidual(64, 112, 2, 4), InvertedResidual(112, 112, 1, 4), InvertedResidual(112, 112, 1, 4))
        self.stage4 = nn.Sequential(InvertedResidual(112, 192, 2, 4), InvertedResidual(192, 192, 1, 4))
        if rnn == "gru":
            self.rnn = FourDirRNNPool(192)
        self.up4 = DecoderBlock(192, 112, 112, up)
        self.up3 = DecoderBlock(112, 64, 64, up)
        self.up2 = DecoderBlock(64, 32, 32, up)
        self.up1 = DecoderBlock(32, 24, 24, up)
        if up == "dysample":
            self.final_up = DySample2x(24, groups=4)
        self.head = _head()

    def forward(self, x):
        h, w = x.shape[-2:]
        s1 = self.stem(x)          # 1/2,  24 ch
        s2 = self.stage1(s1)       # 1/4,  32 ch
        s3 = self.stage2(s2)       # 1/8,  64 ch
        s4 = self.stage3(s3)       # 1/16, 112 ch
        s5 = self.stage4(s4)       # 1/32, 192 ch  (8x10 for a 240x320 input)
        if self.rnn_mode != "none":
            s5 = self.rnn(s5)
        d = self.up4(s5, s4)
        d = self.up3(d, s3)
        d = self.up2(d, s2)
        d = self.up1(d, s1)
        if self.up_mode == "dysample":
            d = self.final_up(d, out_size=(h, w))
        else:
            d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        mu = self.head(d).float().clamp(LOG_DMIN, LOG_DMAX)
        return {"log_depth": mu, "depth": torch.exp(mu)}


EXPERIMENTS = {
    "E0": dict(up="bilinear", rnn="none"),
    "E0R": dict(up="bilinear", rnn="gru"),
    "E1": dict(up="dysample", rnn="none"),
    "E1R": dict(up="dysample", rnn="gru"),
}

NAMES = {"E0": "E0 (baseline)", "E0R": "E0 + RNN", "E1": "E1 (DySample)", "E1R": "E1 + RNN"}

DESCRIPTIONS = {
    "E0": "MobileNetV2 + U-Net, bilinear upsampling (baseline)",
    "E0R": "E0 + four-directional bottleneck GRU pooling",
    "E1": "E0 with DySample upsampling",
    "E1R": "E1 + four-directional bottleneck GRU pooling",
}


def build_model(exp):
    return DepthNet(**EXPERIMENTS[exp])
