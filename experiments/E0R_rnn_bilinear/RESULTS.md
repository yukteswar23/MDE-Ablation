# E0R — E0 + four-directional bottleneck GRU pooling

Seed 0 · best epoch 59 of 79 · params 1,059,721 · 0.827 GMACs @240×320 · training 1.32 GPU-h

## Test (NYUv2, 654 images, Eigen crop)

| AbsRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---|---|---|
| 0.1683 | 0.5837 | 0.2112 | 0.7579 | 0.9378 | 0.9813 |

| Bnd AbsRel ↓ | Bnd RMSE ↓ | Grad err ↓ | Bnd grad err ↓ | Low-tex AbsRel ↓ | Low-tex RMSE ↓ | Low-tex grad err ↓ |
|---|---|---|---|---|---|---|
| 0.2071 | 0.7272 | 0.0090 | 0.0529 | 0.1630 | 0.5315 | 0.0040 |

Single seed. Compare experiments with the paired per-image tests in `analysis/compare.py`.
