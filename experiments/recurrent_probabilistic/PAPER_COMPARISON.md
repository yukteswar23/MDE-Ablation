# NYU Depth v2 paper comparison

## Published comparison table

The first seven entries below reproduce Table I of Wofk et al., *FastDepth:
Fast Monocular Depth Estimation on Embedded Systems*. Its paper says the MACs
and runtimes in that table came from reimplemented models, and measured their
runtime on a Jetson TX2. The input sizes differ across methods, so this is
useful historical context, not a controlled same-resolution re-evaluation.

| Method in FastDepth Table I | Input | MACs (G) | RMSE (m) ↓ | δ1 ↑ | TX2 CPU (ms) | TX2 GPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eigen et al. (2014) | 228×304 | 2.06 | 0.907 | 0.611 | 307 | 23 |
| Eigen et al. (2015), AlexNet | 228×304 | 8.39 | 0.753 | 0.697 | 1,391 | 96 |
| Eigen et al. (2015), VGG | 228×304 | 23.4 | 0.641 | 0.769 | 2,797 | 195 |
| Laina et al. (2016), UpConv | 228×304 | 22.9 | 0.604 | 0.789 | 2,384 | 237 |
| Laina et al. (2016), UpProj | 228×304 | 42.7 | 0.573 | 0.811 | 3,928 | 319 |
| Xian et al. (2018) | 384×384 | 61.8 | 0.660 | 0.781 | 4,429 | 283 |
| FastDepth final model | 224×224 | 0.37 | 0.604 | 0.771 | 37 | 5.6 |

FastDepth also reports its final model on TX2 max-Q: 64 ms CPU and 8.2 ms GPU.
The max-N values above are 37 ms CPU and 5.6 ms GPU. It uses batch size 1 and
FP32 for throughput measurements. Its final model is pruned MobileNet with a
depthwise decoder and additive skips.

## Project results

The timestamped report is generated from the selected objective's saved test
records and the newest matching benchmark per Plaksha host/GPU. It includes
the current seed mean and standard deviation, test objective/loss, RMSE, δ1,
MACs, parameter counts, CPU timing, and GPU timing. This document does not
repeat a fixed run's numbers, so it remains accurate when new runs or
benchmarks are added.

### Relative test-metric differences

The generated `relative_paper_comparison.md` compares each model's test RMSE and
δ1 against every paper row above, reporting RMSE percent change and both δ1
percentage-point and relative-percent differences. These standard test metrics
can be compared even when models were trained with different objectives; a
matching training objective is useful for a controlled recipe comparison, not a
requirement for reporting test accuracy side by side.

The report compares test RMSE and δ1 directly against every paper row above.
`comparison_with_papers.png` visualizes those two accuracy metrics, while
`relative_paper_comparison.md` gives the per-paper RMSE percent change and δ1
percentage-point and relative-percent differences. Parameters and MACs appear
as context in the combined table where published or measured; there is no
accuracy-versus-size plot. The control and recurrent variants share weights,
so recurrence changes compute and runtime rather than parameter count.

`*` The published comparison rows do not report the same probabilistic test
NLL, so this is recorded for our models only. The RMSE and δ1 relative
differences above are computed from test metrics, while noting that the
FastDepth and project protocols are not fully matched (resolution,
implementation, split details, and hardware differ).

The recurrent test results are seed-sensitive: seed 1 has RMSE 0.893 m and
AbsRel 0.316, while seeds 0 and 2 are substantially lower. Report all seeds
alongside the mean and spread; do not present only the recurrent mean as a
stable estimate.

## Loss reporting

Our optimizer minimizes per-valid-pixel Gaussian negative log-likelihood in
log-depth space:

```text
0.5 * exp(-log_var) * (mu - log(gt_depth))^2 + 0.5 * log_var
```

The FastDepth comparison table reports RMSE and δ1, not numeric training-loss
or test-loss values. The generated paper table therefore labels each method's
training objective and shows our held-out test loss only for our models. It
does not rank numeric loss values that use different formulas or scales.
RMSE and δ1 are shared outcome metrics, though the historical table's different
input sizes and evaluation implementations limit how tightly the results can
be matched.

## FastDepth-loss-matched run

FastDepth's training description reports metric-depth L1 (mean absolute error).
The experiment now supports `--objective l1_depth`; this trains the same
one-step control and three-step recurrent models with valid-pixel L1 depth
error. The existing optimizer, learning rate, OneCycle schedule, 240×320
resolution, data split, and from-scratch initialization are retained so the
control/recurrent comparison remains paired. This isolates the objective
change relative to our original NLL runs, but it is not a full FastDepth
reproduction: FastDepth used an ImageNet-pretrained MobileNet, SGD with
momentum, a stepwise learning-rate schedule, and 224×224 input.

Submit the six L1 runs sequentially in one Slurm job (the script does not start
training unless submitted):

```bash
sbatch --export=ALL,OBJECTIVE=l1_depth experiments/recurrent_probabilistic/slurm_sequential.sh
```

After all six runs finish, generate the L1-only report and plots:

```bash
python3 experiments/recurrent_probabilistic/report.py --objective l1_depth
```

That report compares test RMSE and δ1 with the published FastDepth values and
shows the seed mean and spread. NLL, interval coverage, and uncertainty are
reported as unavailable for L1-trained runs because the objective does not
train a calibrated probabilistic output. CPU timings are measured on the
cluster CPU; use `benchmark.py` / `slurm_benchmark.sh` for allocated-GPU timing.

The benchmark job and report are separate steps. After running the benchmark,
run `report.py` again for the same objective. It reads the newest matching
`benchmarks/*/benchmark.json` per host/GPU and writes `paper_comparison.md`,
`relative_paper_comparison.md`, `comparison_with_papers.png`, and
`comparison_paper_runtime.png` into a timestamped report folder. The combined
table includes literature and project test accuracy, objectives, available
MACs/parameter counts, and TX2 versus Plaksha CPU/GPU timings. Runtime is shown
in a separate plot so it does not mix with the accuracy comparison.

## Sources

- Wofk et al., [FastDepth paper](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf), Table I and Table II. The table note states that MACs/runtimes were generated from reimplemented models; the paper identifies the TX2 as the target runtime platform.
- Wofk, [author thesis](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf), Section 2.3, for FastDepth's stated training loss and recipe details.
- Wofk et al., [official FastDepth repository](https://github.com/dwofk/fast-depth), including the final model description and evaluation instructions.
- Laina et al., [Deeper Depth Prediction with Fully Convolutional Residual Networks](https://arxiv.org/abs/1606.00373), which introduces reverse Huber (berHu) for training.
- Eigen et al., [Depth Map Prediction from a Single Image using a Multi-Scale Deep Network](https://arxiv.org/abs/1406.2283), which describes its scale-invariant objective.
- Eigen and Fergus, [Predicting Depth, Surface Normals and Semantic Labels](https://openaccess.thecvf.com/content_iccv_2015/papers/Eigen_Predicting_Depth_Surface_ICCV_2015_paper.pdf), whose depth objective adds a gradient-matching term.
