# E1 — E0 with DySample upsampling

Seed 0 · best epoch 65 of 85 · params 925,385 · 0.874 GMACs @240×320 · training 1.36 GPU-h

## Test (NYUv2, 654 images, Eigen crop)

| AbsRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---|---|---|
| 0.1660 | 0.5954 | 0.2187 | 0.7389 | 0.9307 | 0.9801 |

| Bnd AbsRel ↓ | Bnd RMSE ↓ | Grad err ↓ | Bnd grad err ↓ | Low-tex AbsRel ↓ | Low-tex RMSE ↓ | Low-tex grad err ↓ |
|---|---|---|---|---|---|---|
| 0.2065 | 0.7495 | 0.0090 | 0.0534 | 0.1607 | 0.5466 | 0.0040 |

Single seed. Compare experiments with the paired per-image tests in `analysis/compare.py`.
