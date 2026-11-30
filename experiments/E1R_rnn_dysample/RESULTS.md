# E1R — E1 + four-directional bottleneck GRU pooling

Seed 0 · best epoch 46 of 66 · params 1,087,177 · 0.886 GMACs @240×320 · training 1.20 GPU-h

## Test (NYUv2, 654 images, Eigen crop)

| AbsRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---|---|---|
| 0.1655 | 0.5735 | 0.2081 | 0.7599 | 0.9400 | 0.9823 |

| Bnd AbsRel ↓ | Bnd RMSE ↓ | Grad err ↓ | Bnd grad err ↓ | Low-tex AbsRel ↓ | Low-tex RMSE ↓ | Low-tex grad err ↓ |
|---|---|---|---|---|---|---|
| 0.2062 | 0.7230 | 0.0088 | 0.0523 | 0.1584 | 0.5212 | 0.0039 |

Single seed. Compare experiments with the paired per-image tests in `analysis/compare.py`.
