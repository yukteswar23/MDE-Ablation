# What the depth experiments test

The documents here cover two related but separate probabilistic studies. Each
changes a different part of the depth-prediction problem; their variants are
alternatives within a study, not stages of one model.

## 1. Probabilistic edge-guidance model

The later edge study (`experiments/edge_depth/`) uses a shared small
encoder-decoder. Every variant predicts depth and per-pixel uncertainty. The
RGB-only model is the control; the other four differ in where edge information
enters. Archived full-run logs show all five variants ran for seeds 0, 1, and
2. The checked-in aggregate table does not match those individual logs, so it
is not a verified summary of these runs.

| Variant | How edge information is used |
| --- | --- |
| `rgb` | No edge input or edge loss. It shows what the probabilistic model does from RGB alone. |
| `early` | Sobel magnitude, Laplacian, and local contrast are calculated from the image and joined to RGB before the encoder. The model sees these extra channels throughout feature extraction. |
| `gated` | A separate edge-feature branch feeds the decoder at two scales. Learned gates choose how much edge information to combine with each RGB feature. |
| `decoder` | A separate edge branch also feeds the decoder at two scales, where projected edge features are directly combined with the decoder features. There is no learned gate deciding whether to suppress them. |
| `aux` | The depth model receives RGB only. During training, an auxiliary head learns to predict Sobel edges; that head is not used for inference. This tests whether edge supervision can shape useful features without edge-processing cost at deployment. |

The shared probabilistic objective predicts a log-depth distribution, so the
model supplies both a depth estimate and an uncertainty estimate. The study
asks whether edge cues improve accuracy or boundaries, and whether they need
to be present at inference time.

## 2. Recurrent probabilistic model

The current study (`model.py`) also predicts depth and uncertainty from RGB,
but tests repeated refinement rather than edge cues. The encoder and decoder
run once. A ConvGRU then updates the depth and uncertainty representation at
quarter resolution. The completed NLL logs shared in this conversation show
three seeds for both variants.

| Variant | Refinement |
| --- | --- |
| `control` | One ConvGRU update. This is the single-step reference model. |
| `recurrent` | Three ConvGRU updates. The same ConvGRU and prediction-head weights are reused at each step, so the model gets more refinement computation without adding a separate copy of those weights. |

Both variants have the same RGB input, encoder-decoder, output heads, and
training/evaluation setup. The comparison asks whether three rounds of
refinement improve test accuracy or uncertainty over one round, and what
additional computation and runtime they require. Completed runs use Gaussian
negative log-likelihood in log-depth space. The optional `l1_depth` objective
is a separate training setup; it has no completed runs in the current results.

## How the studies relate

The edge study tests ways of introducing edge information into a probabilistic
model. The recurrent study tests whether a probabilistic prediction benefits
from being refined repeatedly. Each study has its own control and its own
question.

The five edge variants have archived three-seed full-run logs; the two
recurrent variants have completed three-seed NLL logs. The project
`scratch` link points to `/scratch/haridas.mahato.ug24/project/monocular_depth_estimation`,
but that target is not mounted in this workspace, so these status statements
use archived files and the recurrent logs shared in conversation rather than
a fresh scan of scratch JSON files.
