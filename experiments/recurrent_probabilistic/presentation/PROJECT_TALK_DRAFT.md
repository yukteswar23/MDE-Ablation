# Project presentation: single-image depth and recurrent refinement

Draft for a roughly seven-minute presentation. Sections 1–3 describe the
shared project context; section 4 focuses on the recurrent probabilistic
experiment.

## 1. Introduction — 30 seconds

**Spoken text**

“The model takes one RGB image of an indoor scene and predicts a metric depth
value for every pixel. In the latest experiment, it also predicts how
uncertain each depth estimate is. ‘Recurrent’ here does not mean that we feed
in a video or multiple camera frames: the same image features are used while
the model refines its depth prediction several times.”

**Slide:** `RGB image → per-pixel depth map + per-pixel uncertainty`

## 2. Dataset — 30 seconds

**Spoken text**

“We use NYU Depth v2, an indoor RGB-D dataset captured with a Kinect. For our
training list, the scene-separated split contains 32,534 training samples and
3,862 validation samples; the held-out test list contains 654 images. The
network uses 240-by-320 RGB inputs and metric depth targets. Invalid or
out-of-range depth pixels are masked during training and evaluation. The
recurrent model is trained from scratch, with no external pretraining data.
That differs from FastDepth, whose MobileNet encoder was pretrained on
ImageNet.”

**Slide facts**

| Split | Samples used |
| --- | ---: |
| Training | 32,534 |
| Validation | 3,862 |
| Test | 654 |

These are counts in the project's prepared lists. NYU Depth v2 itself contains
1,449 densely labeled RGB/depth pairs as well as raw video frames; the
official dataset page describes both
([NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)).

## 3. Baseline — 2 minutes

**Spoken text**

“For an external reference, we use FastDepth because it is a compact NYU depth
model designed for efficient inference. Its encoder is MobileNet. Its decoder
uses depthwise-separable convolutions, nearest-neighbor upsampling, and
additive skip connections from encoder to decoder. The published final model
was pruned for efficiency and takes a 224-by-224 input.

“FastDepth trains metric depth with an L1, or mean absolute error, objective.
Its NYU results are RMSE 0.604 meters and delta-one accuracy 0.771. These
values give us a published point of comparison, but FastDepth is not our
matched control: the architecture, input size, pretraining, and training
recipe differ. The paper also reports stronger accuracy from some larger
models, such as Laina’s UpProj model, at RMSE 0.573 and delta-one 0.811, with
substantially higher computation.

“Our controlled baseline is instead the one-step version of our own model.
That lets us isolate the question in this experiment: does applying the same
refinement block three times help compared with applying it once?”

“FastDepth is our closest efficiency-oriented published reference, not the
most accurate row in the historical table. Laina’s UpProj model reports
RMSE 0.573 and delta-one 0.811, but uses 42.7 billion MACs and its listed TX2
latency is 319 milliseconds on GPU. FastDepth trades some accuracy for a much
smaller and faster design. This gives us two reference points: the accuracy
reported for a larger model and the accuracy/efficiency point of a compact
model.

“The comparison is descriptive, not a replication. FastDepth uses 224-by-224
images, an ImageNet-pretrained encoder, L1 training, and its own evaluation
recipe. Our current model uses 240-by-320 input, starts from random weights,
and is trained with a probabilistic log-depth objective. RMSE and delta-one
still compare the resulting depth predictions, while these protocol
differences limit how strongly we interpret the gap.”

**Slide architecture**

```mermaid
flowchart LR
    A[RGB image<br/>224×224] --> B[MobileNet encoder]
    B --> C[Depthwise-separable decoder<br/>nearest-neighbor upsampling]
    B -. additive skips .-> C
    C --> D[Metric depth map]
```

**FastDepth reference:** RMSE `0.604 m`; δ1 `0.771`; `1.34 M` parameters;
`0.37 G` MACs. Its reported speed is `37 ms` CPU and `5.6 ms` GPU on a Jetson
TX2 in max-N mode. FastDepth’s thesis describes its L1 objective and
ImageNet-pretrained encoder ([paper](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf),
[author thesis, §2.3](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf)).

## 4. Innovation and results — 4 minutes

**Spoken text**

“The intuition was that a compact encoder-decoder might benefit from making
several corrections to its first depth estimate. A single forward prediction
has to resolve both broad scene layout and local depth boundaries at once.
We therefore keep the image encoder and decoder fixed, then let a small
convolutional GRU update the depth representation repeatedly.

“The encoder-decoder runs once and produces a quarter-resolution feature map.
At each update, the GRU receives that feature map together with the previous
log-depth estimate and log-variance. It updates a hidden state. A shared head
adds a depth correction, while another shared head predicts log-variance.
The control performs one update; the recurrent model performs three. The same
GRU and prediction-head weights are reused at all three steps. This keeps the
parameter count the same as the control, while increasing the amount of
computation.”

“The control is important because it already contains one GRU update. So the
comparison asks whether two additional shared updates help. The image encoder
is not recomputed at each step. The hidden state and current depth estimate
carry information forward, while the decoder feature remains fixed. This is
intended to refine the first estimate without paying for another image
encoding pass.”

**Architecture change**

```mermaid
flowchart LR
    A[One RGB image] --> B[Encoder + skip decoder<br/>runs once]
    B --> C[Decoder feature]
    C --> D[Shared ConvGRU + shared heads]
    D --> E[Update log-depth μ<br/>and log-variance s]
    E --> F{More steps?}
    F -- control: 1 total --> G[Depth = exp(μ)<br/>uncertainty = exp(0.5s)]
    F -- recurrent: 3 total --> D
```

“We train with Gaussian negative log-likelihood in log-depth space. If `z` is
the log of ground-truth depth, `μ` is predicted log-depth, and `s` is predicted
log-variance, the per-pixel loss is:

`0.5 × exp(−s) × (μ − z)² + 0.5 × s`.

“The first term rewards accurate depth, weighted by the model’s predicted
uncertainty. The second prevents the model from explaining errors simply by
predicting unbounded uncertainty. We select the checkpoint with the lowest
validation AbsRel, then evaluate on the held-out test set. We ran three seeds
for each variant. We report RMSE in meters and delta-one, the fraction of
valid pixels whose predicted depth is within a factor of 1.25 of ground truth.
Lower RMSE is better; higher delta-one is better. These outcome metrics remain
interpretable although our Gaussian NLL objective differs from FastDepth’s L1
objective.”

“The result is that three-step refinement did not improve accuracy in this
implementation. Across seeds, the one-step control averaged RMSE 0.627 meters
and delta-one 0.718. The three-step model averaged RMSE 0.750 meters and
delta-one 0.630. The recurrent results also varied more across seeds, largely
because one seed performed poorly. So our result is not that recurrence
improves depth accuracy; it is that this particular shared ConvGRU refinement
did not outperform its one-step control.”

“Against the FastDepth published numbers, the control is about 3.9 percent
higher in RMSE and 5.3 percentage points lower in delta-one. The recurrent
mean is about 24.1 percent higher in RMSE and 14.1 points lower in delta-one.
That comparison is informative but not a controlled reproduction because
resolution, architecture, pretraining, and evaluation details differ. The
HPC runtime is measured separately from the Jetson TX2 numbers because they
are different hardware.”

“The 95-percent uncertainty interval covered about 63 percent of control
pixels and 69 percent of recurrent pixels, below the nominal 95 percent. The
recurrent intervals covered more pixels, but that did not correspond to
better depth accuracy; coverage describes uncertainty calibration, not depth
error.”

**Test results across three seeds**

| Variant | Test RMSE (m), mean ± SD | Test δ1, mean ± SD | Coverage95, mean ± SD | Steps |
| --- | ---: | ---: | ---: | ---: |
| One-step control | `0.627 ± 0.003` | `0.718 ± 0.003` | `0.629 ± 0.006` | 1 |
| Three-step recurrent | `0.750 ± 0.103` | `0.630 ± 0.070` | `0.695 ± 0.134` | 3 |
| FastDepth published reference | `0.604` | `0.771` | — | — |

**Plaksha HPC runtime** (cn03, NVIDIA RTX PRO 6000 Blackwell Server Edition,
1g.24gb MIG):

| Variant | CPU, 1 thread (ms) | CPU, 4 threads (ms) | GPU model only (ms) | GPU incl. input transfer (ms) |
| --- | ---: | ---: | ---: | ---: |
| One-step control | `21.92 ± 1.76` | `9.28 ± 0.97` | `1.84 ± 0.02` | `1.87 ± 0.01` |
| Three-step recurrent | `31.41 ± 0.33` | `12.26 ± 0.20` | `2.47 ± 0.03` | `2.51 ± 0.02` |

These are the recorded benchmark means ± standard deviations at batch size 1.
The HPC GPU results are separate from the Jetson TX2 figures above; the
hardware and measurement setup differ.

`δ1` is the fraction of valid pixels where predicted depth is within a factor
of 1.25 of ground truth. Lower RMSE is better; higher δ1 is better. The
reported spread is population standard deviation across the three seeds.

## Closing sentence

“The recurrent idea was motivated by iterative correction with shared weights.
In our NYU experiment, however, three refinement steps were less accurate
than the one-step control, so the next research question is how to make
iterative updates stable and useful rather than simply adding more steps.”

## References

- NYU Depth v2: [official dataset page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
- FastDepth: [ICRA paper](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf)
- FastDepth training details: [Diana Wofk’s thesis, Section 2.3](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf)
- Literature table used for the comparison: [`PAPER_COMPARISON.md`](../PAPER_COMPARISON.md)
