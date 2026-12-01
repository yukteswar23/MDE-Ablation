# Model architecture diagrams

These diagrams cover the two probabilistic studies with archived run results:
the five-variant edge study and the two-variant recurrent study. See
`EXPERIMENT_OVERVIEW.md` for an explanation of what each variant tests and its
run status.

## 1. Probabilistic edge-study models

These models share an encoder-decoder and predict depth and uncertainty. Their
variants differ in where edge information enters.

```mermaid
flowchart TD
    A["RGB image"] --> B["Variant-specific input"]
    B --> C["Shared encoder<br/>1/2 → 1/4 → 1/8 → 1/16 → 1/32"]
    C --> D["Decoder<br/>Upsample with encoder skips"]
    D --> E["Depth and uncertainty heads"]
    E --> F["mu: predicted log-depth"]
    E --> G["log_var: predicted log-variance"]
    F --> H["Depth = exp(mu)"]
    G --> I["Uncertainty in log-depth space"]
    A -. "early: fixed edges concatenated before stem" .-> B
    A -. "gated / decoder: fixed-edge pyramid fused in decoder" .-> D
    A -. "aux: Sobel target supervises training-only edge head" .-> J["Auxiliary edge loss"]
    D --> J
    J -. "training only; head omitted at inference" .-> E
```

| Variant | Edge use |
| --- | --- |
| `rgb` | No edge features; RGB control |
| `early` | Concatenates fixed edge features with RGB before the encoder |
| `gated` | Fuses a fixed-edge pyramid through learned gates in the decoder |
| `decoder` | Uses edge features to refine decoder features |
| `aux` | Trains an extra edge-prediction head; inference remains RGB-only |

## 2. Recurrent probabilistic model

The encoder-decoder runs once. A shared ConvGRU repeatedly refines log-depth and
uncertainty at quarter resolution. The control uses one refinement step; the
recurrent variant uses three.

```mermaid
flowchart TD
    A["RGB image"] --> B["Normalize"]
    B --> C["Encoder<br/>1/2 → 1/4 → 1/8 → 1/16 → 1/32"]
    C --> D["Skip decoder<br/>features at 1/4 resolution"]
    D --> E["Fixed decoder feature"]
    E --> F["Concatenate decoder feature<br/>+ previous mu + previous log_var"]
    F --> G["Shared ConvGRU cell"]
    G --> H["Shared prediction heads"]
    H --> I["Update mu<br/>previous mu + depth delta"]
    H --> J["Predict log_var"]
    G --> K["Updated hidden state"]
    I --> L{"More refinement steps?"}
    J --> L
    K --> F
    L -- Yes --> F
    L -- No --> M["Upsample mu and log_var"]
    M --> N["Depth estimate = exp(mu)"]
    M --> O["Uncertainty = exp(0.5 × log_var)"]
    N --> P["Control: 1 step<br/>Recurrent model: 3 shared steps"]
```

`mu` is the mean in log-depth space, so `exp(mu)` is the predicted median
depth. The uncertainty head predicts log-variance in that same space.
