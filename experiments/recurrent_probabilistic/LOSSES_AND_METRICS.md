# Losses and metrics

This reference explains the training objectives and evaluation numbers used in
the edge and recurrent experiments. A **loss** is what training optimizes. A
**metric** measures predictions on validation or test data. Lower error is
better; higher threshold accuracy is better.

## Training losses

### Gaussian negative log-likelihood in log-depth

This is the completed objective for both the edge study and the recurrent
study. Let `z = log(ground-truth depth)`, `mu` be predicted log-depth, and
`s = log_var` be predicted log-variance. For each valid pixel, the implemented
loss is:

```text
0.5 * exp(-s) * (mu - z)^2 + 0.5 * s
```

The first term penalizes depth error, with its weight reduced when the model
predicts high uncertainty. The second term penalizes excessive uncertainty.
The loss is averaged over valid training pixels. The implementation omits the
constant `0.5 * log(2π)` from the full Gaussian NLL; this does not change
training, but shifts reported numeric NLL values by a constant. A negative
value is possible and does not mean the model has negative error.

The predicted depth is `exp(mu)`. The predicted standard deviation in
log-depth space is `exp(0.5 * log_var)`. This uncertainty is dimensionless; it
is not a standard deviation in meters.

### Auxiliary edge loss (`aux` edge variant only)

The `aux` model adds an edge-prediction head during training. Its total loss is:

```text
Gaussian log-depth NLL + 0.15 * SmoothL1(predicted edge, Sobel edge target)
```

The edge target is fixed Sobel magnitude, scaled to `[0, 1]`. The edge head is
not used for depth inference. The other four edge variants train with the
Gaussian log-depth NLL alone; they use their edge features as model inputs.

### Metric-depth L1 (`l1_depth`, optional recurrent setup)

This objective is the mean absolute depth error over valid pixels:

```text
mean(abs(predicted depth - ground-truth depth))
```

It is measured in meters. It is a separate objective from Gaussian NLL and is
closer to the metric-depth L1 criterion attributed to FastDepth. It is not a
reproduction of FastDepth's full training setup. No completed `l1_depth` runs
are present in the current results. Since this loss does not train the
log-variance head, uncertainty metrics from such a run are unavailable or
untrained.

### Earlier deterministic model loss

The original deterministic trainer in `code/depth.py` uses scale-invariant
log-depth loss (SILog). For valid pixels, with `g = log(predicted depth) -
log(ground-truth depth)`, the implementation is:

```text
10 * sqrt(mean(g^2) - 0.85 * mean(g)^2)
```

It penalizes log-depth differences while subtracting much of the effect of a
uniform scale error. This loss is included as background for the original
trainer; this document does not assert which configurations of that trainer
were run.

### Validation checkpoint selection

For the edge and recurrent trainers, the saved best checkpoint is the epoch
with the lowest validation AbsRel. This is a selection rule, not an additional
training loss. For `aux`, the logged training objective includes the weighted
edge loss as well as depth NLL.

## Losses named in the literature comparison

These objectives describe the cited papers. They are not losses used by the
completed recurrent runs.

| Method | What the objective does |
| --- | --- |
| **Eigen et al. (2014): scale-invariant log-depth** | With `g = log(prediction) − log(truth)`, penalizes `mean(g²) − mean(g)²` (the reported scale-invariant error takes its square root). Removing the squared mean reduces sensitivity to a uniform multiplicative depth-scale error. |
| **Eigen et al. (2015): log-depth plus gradient matching** | Combines log-depth error with a scale-invariant term and penalties on horizontal and vertical gradients of the log-depth error. These gradient terms encourage local depth changes and boundaries to match. |
| **Laina et al.: reverse Huber (`berHu`)** | For residual `r` and threshold `c`, uses `abs(r)` when `abs(r) ≤ c`, and `(r² + c²)/(2c)` when `abs(r) > c`. Small errors act like L1; larger errors receive a quadratic penalty. |
| **Xian et al.: relative-depth ranking** | Learns pairwise order from web-stereo examples: which of two points is nearer, farther, or equal. Unequal pairs use a ranking penalty; equal pairs use a squared-difference penalty. The cited NYU comparison table does not specify the exact objective used for its metric-depth result. |
| **FastDepth: metric-depth L1** | Penalizes absolute error in metric depth. The optional `l1_depth` objective here has this form, but matching the loss alone does not reproduce FastDepth's architecture or training setup. |

Eigen et al. (2015) describe their gradient-matching term in the
[ICCV paper](https://openaccess.thecvf.com/content_iccv_2015/papers/Eigen_Predicting_Depth_Surface_ICCV_2015_paper.pdf).
Xian et al. introduce the pairwise ranking objective in their
[CVPR paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Xian_Monocular_Relative_Depth_CVPR_2018_paper.pdf).
Laina et al. introduce `berHu` in their
[FCRN paper](https://arxiv.org/abs/1606.00373).

## Depth accuracy metrics

The edge and recurrent test evaluators use valid NYU pixels in the central
evaluation crop and the 0.001–10 m depth range. They calculate each metric per
image, then average across images, so each image contributes equally. `d1`,
`d2`, and `d3` are fractions from 0 to 1 (multiply by 100 for percent).

| Metric | Meaning | Better |
| --- | --- | --- |
| **AbsRel** | Mean `abs(prediction − truth) / truth`. Relative error, without units. | Lower |
| **RMSE** | Square root of mean squared depth error, in meters. Large errors count more strongly. | Lower |
| **RMSElog** | Root mean squared difference between `log(prediction)` and `log(truth)`. | Lower |
| **MAE** | Mean absolute depth error, in meters. Recorded by the recurrent evaluator. | Lower |
| **δ1** (`d1`) | Fraction of pixels whose larger depth ratio, `max(pred/truth, truth/pred)`, is below `1.25`. | Higher |
| **δ2** (`d2`) | Same fraction, with threshold `1.25²`. | Higher |
| **δ3** (`d3`) | Same fraction, with threshold `1.25³`. | Higher |

RMSE and δ1 are the shared accuracy numbers in the literature comparison.
They remain interpretable across different training losses because they score
the predicted depth against ground truth. Differences in resolution, crop,
split, and evaluation implementation still make literature comparisons
indicative rather than perfectly controlled.

## Uncertainty metrics

These are available for Gaussian-NLL runs:

| Metric | Meaning | Interpretation |
| --- | --- | --- |
| **log-depth NLL** | The Gaussian loss above, evaluated on test pixels and averaged per image. | Lower is better within the same formula and convention. It is not a common accuracy score and is not compared numerically with papers using different losses. |
| **coverage95** | Fraction of valid pixels where `abs(mu − log(truth)) ≤ 1.96 * exp(0.5 * log_var)`. | A well-calibrated nominal 95% interval would be near `0.95`; the value measures empirical coverage, not accuracy. |
| **mean_sigma_log** | Mean of `exp(0.5 * log_var)` over valid pixels. | Typical predicted spread in log-depth space. By itself, a smaller value does not mean better calibration. |

## Model cost and runtime

These describe efficiency, not accuracy or loss:

- **Parameters (M):** number of learned scalar weights, in millions.
- **MACs (G):** multiply-accumulate operations for one forward pass, in
  billions. MAC counts depend on input resolution and counting convention.
- **CPU latency:** batch-one inference time on the named CPU, measured at the
  reported thread count. The benchmark includes warm-up and reports medians.
- **GPU model latency:** time around the model forward pass using CUDA events.
- **GPU plus input transfer:** host-to-device copy plus model forward pass.

The literature runtimes are from Jetson TX2; Plaksha timings use the recorded
HPC CPU/GPU. Those times describe different hardware and are shown as context,
not as a direct hardware speed contest.

## Reading the paper-relative report

For each paper row, the report calculates:

```text
RMSE change (%) = (our RMSE − paper RMSE) / paper RMSE * 100
δ1 difference (percentage points) = (our δ1 − paper δ1) * 100
δ1 relative change (%) = (our δ1 − paper δ1) / paper δ1 * 100
```

Positive RMSE change means our error is higher. Negative δ1 difference means
our threshold accuracy is lower. These are differences in test accuracy, not
differences in training loss.

The [FastDepth paper](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf)
defines RMSE and δ1 and lists the NYU comparison values. Its reported MACs and
latencies came from reimplemented models. The FastDepth training-loss details
are discussed in the [author's thesis](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf).
