# MDE-Ablation

**Lightweight monocular depth estimation on NYUv2: a controlled 2×2 ablation of learned upsampling (DySample) and
bottleneck context (four-directional RNN pooling).**

We take a ~0.9 M-parameter MobileNetV2 + U-Net depth network and ask two questions:

1. Does replacing bilinear upsampling in the decoder with **DySample** (learned, content-aware point sampling) improve depth?
2. Does adding a **four-directional GRU ("RNN pooling")** at the 1/32 bottleneck, which gives every cell an image-wide
   receptive field, improve depth? And does its benefit depend on which upsampler is used?

Both factors are crossed in a **2×2 factorial design** so every effect is measured with and without the other:

| | no context | + RNN (4-dir GRU) |
|---|---|---|
| **bilinear upsampling** | **E0**: baseline | **E0 + RNN** (`E0R`) |
| **DySample upsampling** | **E1** | **E1 + RNN** (`E1R`) |

The encoder and the decoder's convolutional blocks are identical in all four models; only the upsampling operator
and the bottleneck context module change.

---

## Key results (NYUv2 test, 654 images, seed 0)

| Model | Params | GMACs | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
|---|---|---|---|---|---|
| E0 (baseline) | 0.898 M | 0.814 | 0.1700 | 0.5925 | 0.7418 |
| E0 + RNN | 1.060 M | 0.827 | 0.1683 | 0.5837 | 0.7579 |
| E1 (DySample) | 0.925 M | 0.874 | 0.1660 | 0.5954 | 0.7389 |
| **E1 + RNN** | 1.087 M | 0.886 | **0.1655** | **0.5735** | **0.7599** |

Paired per-image tests on the same 654 test images (bootstrap 95% CI, sign-flip permutation p); **bold** = significant:

| Effect | ΔAbsRel | ΔRMSE | Δδ1 |
|---|---|---|---|
| RNN on the bilinear model (E0 → E0+RNN) | −1.0% (p=0.36) | −1.5% (p=0.15) | **+1.6 pt** (p=0.001) |
| RNN on the DySample model (E1 → E1+RNN) | −0.3% (p=0.85) | **−3.7%** (p<0.001) | **+2.1 pt** (p<0.001) |
| DySample without RNN (E0 → E1) | −2.3% (p=0.065) | +0.5% (p=0.60) | −0.3 pt (p=0.57) |
| DySample with RNN (E0+RNN → E1+RNN) | −1.6% (p=0.15) | −1.8% (p=0.08) | +0.2 pt (p=0.67) |
| **Both (E0 → E1+RNN)** | **−2.6%** (p=0.032) | **−3.2%** (p=0.001) | **+1.8 pt** (p<0.001) |
| Interaction (does one effect depend on the other?) | +0.0012 (p=0.66) | −0.013 (p=0.10) | +0.005 (p=0.47) |

**Findings**
- **The RNN context module** mainly fixes *large, global-scale* errors. It significantly raises δ1 (the fraction of
  pixels within 25% of the truth) by 1.6–2.1 points and, on the DySample model, cuts RMSE by 3.7%. It barely changes
  AbsRel (average relative error).
- **DySample** lowers AbsRel by about 2%, which is borderline (p=0.065 alone), with no effect on RMSE or δ1.
- **The two are additive.** No interaction is significant. Combined (E1 + RNN) they beat the baseline significantly
  on all three metrics, for +0.19 M parameters and +0.07 GMACs (+9%).
- **Trade-off:** in our CPU benchmark (batch 1, 4 threads) E1 + RNN is about 44% slower than E0, mostly because of
  DySample's `grid_sample`. On the bilinear model, the RNN costs only about +5 ms.

Full tables, region-specific errors (depth boundaries, low-texture areas) and all statistics are in
[`results/summary.md`](results/summary.md).

![2x2 interaction](results/figures/interaction_2x2.png)
![paired effects](results/figures/effects_forest.png)
![validation curves](results/figures/val_curves.png)
![accuracy vs cost](results/figures/accuracy_vs_cost.png)
![qualitative](results/figures/qualitative.png)

---

## Architecture

```
RGB 240×320
  │ stem  conv3×3 s2 ───────────────────────────────── s1  1/2   24 ch ─────────────┐ skip
  │ stage1 3× inverted residual (MobileNetV2) ──────── s2  1/4   32 ch ──────────┐  │
  │ stage2 3× inverted residual ────────────────────── s3  1/8   64 ch ───────┐  │  │
  │ stage3 3× inverted residual ────────────────────── s4  1/16 112 ch ────┐  │  │  │
  │ stage4 2× inverted residual ────────────────────── s5  1/32 192 ch     │  │  │  │
  ▼                                                     (8×10 grid)       │  │  │  │
[ bottleneck context: none (E0, E1) | 4-direction GRU pooling (E0R, E1R) ] │  │  │  │
  ▼                                                                        │  │  │  │
decoder block ×4: UP×2 → concat skip → 2× depthwise-separable conv  ◄──────┴──┴──┴──┘
  192→112 → 64 → 32 → 24 channels
  ▼  UP×2 to full resolution
head: conv3×3(24→16)+BN+ReLU → conv3×3(16→1) → log-depth → exp → depth (m), clamped to [1e-3, 10]

UP = bilinear interpolation (E0, E0R)  |  DySample (E1, E1R)
```

- **Encoder:** MobileNetV2-style, 0.816 M params, 0.426 GMACs, the same in every model.
- **DySample** (`DySample2x` in `src/models.py`): a 1×1 conv predicts, for each output pixel and each of 4 channel
  groups, a 2-D sampling offset (scaled by a learned dynamic scope 0.5·σ(·)). The input is resampled with `grid_sample`.
  Offsets are zero-initialised, so training starts from plain bilinear-like sampling. It replaces all 5 upsampling steps.
- **4-direction RNN pooling** (`FourDirRNNPool`, ReNet-style): 192→64 channels, then four GRUs (hidden 64) sweep the
  8×10 bottleneck left→right, right→left, top→bottom and bottom→top. The outputs are concatenated (256 ch), projected
  back to 192 ch and added residually. The output BN is zero-initialised, so the block starts as an identity.
  +0.162 M params, +0.013 GMACs.
- **Loss:** scale-invariant log loss (λ = 0.85) + 0.5 · L1 in log-depth.

## Training protocol (identical for all four)

From scratch, seed 0, one run at a time on one GPU. AdamW (lr 1e-3, weight decay 1e-2), cosine schedule over a
300-epoch cap, batch 16, mixed precision, gradient clipping at 5. Augmentation is a random 224×304 crop plus a
horizontal flip. Early stopping halts training when validation AbsRel has not improved by more than 1e-4 for 20
epochs; the best-validation checkpoint is kept. Validation is a **scene-held-out** 10% of the NYUv2 sync training
list (32,839 training / 3,557 validation frames), so validation scenes never appear in training. Testing uses the
official 654 labelled images with the Eigen crop.

---

## Repository layout

```
src/                     model + training + evaluation code
  models.py              DepthNet, DySample2x, FourDirRNNPool, EXPERIMENTS = {E0, E0R, E1, E1R}
  train.py               trainer (resumable, early stopping, time budget)
  evaluate.py            test-set evaluation -> eval_test.json, per_image_test.npz, RESULTS.md
  metrics.py             loss and per-image metrics (AbsRel, RMSE, δ, boundary / low-texture regions)
  data.py                cached NYUv2 dataset, scene-grouped train/val split, augmentation
  prepare_cache.py       one-time NYUv2 -> 240×320 .npy cache
analysis/
  benchmark.py           params, MACs, CPU latency -> results/efficiency.json
  compare.py             results tables, paired statistics, figures -> results/summary.md
  qualitative.py         prediction / error-map figure
  common.py              shared paths, colours, paired bootstrap / permutation test
  report_20261126T195444Z/  recurrent probabilistic report: comparison figures + paper comparison (copy of run_records/)
scripts/run_all.sbatch   SLURM job: train + evaluate all four sequentially, then run the analysis
experiments/<run>/       one folder per experiment
  RESULTS.md             human-readable metrics
  train.log, eval.log    training / evaluation logs
  seed0/best.pt          evaluated checkpoint (best validation AbsRel)
  seed0/config.json      exact arguments + architecture
  seed0/history.json     per-epoch training loss and validation metrics
  seed0/eval_test.json   test metrics, params, MACs, training cost
  seed0/per_image_test.npz  per-image test metrics (used for the paired tests)
results/                 summary.md, efficiency.json, figures/
```

| ID | Folder | Upsampler | Context |
|---|---|---|---|
| E0 | `experiments/E0_baseline` | bilinear | — |
| E0R (E0 + RNN) | `experiments/E0R_rnn_bilinear` | bilinear | 4-dir GRU |
| E1 | `experiments/E1_dysample` | DySample | — |
| E1R (E1 + RNN) | `experiments/E1R_rnn_dysample` | DySample | 4-dir GRU |

## Recurrent probabilistic experiment

Part of the same ablation study: a three-seed comparison of a one-step control versus three-step shared ConvGRU
refinement, with its own code, checkpoints, Slurm output, CPU/GPU benchmarks and paper-comparison figures. It is
documented in [`experiments/recurrent_probabilistic/`](experiments/recurrent_probabilistic/README.md).

## Reproducing

```bash
pip install -r requirements.txt

# 1. one-time data cache (NYUv2 sync training set + labelled test set, with train.txt / test.txt file lists)
python src/prepare_cache.py --data_dir /path/to/nyuv2 --cache_dir /path/to/nyuv2_cache

# 2a. train + evaluate one experiment
python src/train.py    --exp E1R --cache_dir /path/to/nyuv2_cache --out_dir experiments/E1R_rnn_dysample/seed0
python src/evaluate.py --exp E1R --cache_dir /path/to/nyuv2_cache --run_dir experiments/E1R_rnn_dysample/seed0

# 2b. or all four on SLURM (sequential, resumable)
CACHE=/path/to/nyuv2_cache sbatch scripts/run_all.sbatch

# 3. analysis (works from the committed results; qualitative.py needs the cache)
python analysis/benchmark.py
python analysis/qualitative.py --cache_dir /path/to/nyuv2_cache
python analysis/compare.py
```

Evaluating the committed checkpoints with `src/evaluate.py` reproduces the reported test metrics (to within about
1e-5 when run on CPU rather than GPU).

## Limitations

- **One training seed per model.** The paired tests capture variation across test images, not across training runs.
  Differences under about 2% AbsRel (for example DySample alone) should be read as trends.
- Early stopping means the models train for different numbers of epochs (66–120). Each is compared at its own
  best-validation checkpoint.
- CPU latencies were measured on a shared machine; compare them relatively, not absolutely.

## References

- W. Liu, H. Lu, H. Fu, Z. Cao. *Learning to Upsample by Learning to Sample.* ICCV 2023. (DySample)
- F. Visin, K. Kastner, K. Cho, M. Matteucci, A. Courville, Y. Bengio. *ReNet: A Recurrent Neural Network Based
  Alternative to Convolutional Networks.* arXiv 2015. (four-directional RNN sweeps)
- D. Wofk, F. Ma, T.-J. Yang, S. Karaman, V. Sze. *FastDepth: Fast Monocular Depth Estimation on Embedded Systems.* ICRA 2019.
- D. Eigen, C. Puhrsch, R. Fergus. *Depth Map Prediction from a Single Image using a Multi-Scale Deep Network.*
  NeurIPS 2014. (scale-invariant loss, NYUv2 protocol)
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- N. Silberman, D. Hoiem, P. Kohli, R. Fergus. *Indoor Segmentation and Support Inference from RGBD Images.* ECCV 2012. (NYUv2)
