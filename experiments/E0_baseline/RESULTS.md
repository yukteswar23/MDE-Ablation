# E0 — MobileNetV2 + U-Net, bilinear upsampling (baseline)

Seed 0 · best epoch 100 of 120 · params 897,929 · 0.814 GMACs @240×320 · training 2.91 GPU-h

## Test (NYUv2, 654 images, Eigen crop)

| AbsRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---|---|---|---|
| 0.1700 | 0.5925 | 0.2173 | 0.7418 | 0.9300 | 0.9822 |

| Bnd AbsRel ↓ | Bnd RMSE ↓ | Grad err ↓ | Bnd grad err ↓ | Low-tex AbsRel ↓ | Low-tex RMSE ↓ | Low-tex grad err ↓ |
|---|---|---|---|---|---|---|
| 0.2061 | 0.7364 | 0.0090 | 0.0523 | 0.1660 | 0.5448 | 0.0043 |

Single seed. Compare experiments with the paired per-image tests in `analysis/compare.py`.
