# NYU Depth v2 paper comparison — probabilistic_nll

Paper values below are the rows from FastDepth Table I. Local accuracy comes from the saved NYU test-set records; local latency and MACs come from the newest matching `benchmark.json` per host/GPU. CPU and GPU timings are hardware-dependent, so TX2 and Plaksha values are displayed side by side as context, not as a same-device speed test.

Training objectives are named where identified. The supplied literature table does not report a common numeric test-loss column; local test loss is shown only for our model, using its own objective (log-depth NLL for probabilistic runs or depth MAE for L1 runs). Compare RMSE and δ1 as the shared accuracy metrics.

| Method / machine | Input | Training objective | Local test loss | Parameters (M) | MACs (G) | RMSE (m) ↓ | δ1 ↑ | CPU 1T (ms) | CPU 4T (ms) | GPU model (ms) | GPU + input transfer (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eigen et al. (2014) (TX2) | 228×304 | Scale-invariant log-depth error | — | — | 2.06 | 0.907 | 0.611 | 307 | — | 23 | — |
| Eigen et al. (2015), AlexNet (TX2) | 228×304 | Scale-invariant log-depth + gradient loss | — | — | 8.39 | 0.753 | 0.697 | 1391 | — | 96 | — |
| Eigen et al. (2015), VGG (TX2) | 228×304 | Scale-invariant log-depth + gradient loss | — | — | 23.40 | 0.641 | 0.769 | 2797 | — | 195 | — |
| Laina et al. (2016), UpConv (TX2) | 228×304 | Reverse Huber (berHu) | — | — | 22.90 | 0.604 | 0.789 | 2384 | — | 237 | — |
| Laina et al. (2016), UpProj (TX2) | 228×304 | Reverse Huber (berHu) | — | — | 42.70 | 0.573 | 0.811 | 3928 | — | 319 | — |
| Xian et al. (2018) (TX2) | 384×384 | Pairwise ranking for relative-depth learning; NYU objective not stated in FastDepth Table I | — | — | 61.80 | 0.660 | 0.781 | 4429 | — | 283 | — |
| FastDepth (TX2) | 224×224 | Metric-depth L1 (MAE) | — | 1.34 | 0.37 | 0.604 | 0.771 | 37 | — | 5.6 | — |
| control (cn03 / NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb) | 240×320 | Gaussian NLL in log-depth | 1.084 ± 0.075 | 1.248 ± 0.000 | — | 0.627 ± 0.003 | 0.718 ± 0.003 | 21.92 ± 1.76 | 9.28 ± 0.97 | 1.84 ± 0.02 | 1.87 ± 0.01 |
| recurrent (cn03 / NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb) | 240×320 | Gaussian NLL in log-depth | 1.119 ± 1.382 | 1.248 ± 0.000 | — | 0.750 ± 0.103 | 0.630 ± 0.070 | 31.41 ± 0.33 | 12.26 ± 0.20 | 2.47 ± 0.03 | 2.51 ± 0.02 |


`GPU model` is CUDA-event timing around the forward pass. `GPU + input transfer` includes host-to-device copy and synchronization. The TX2 paper timings use its own setup and do not include an identical transfer convention.

The report keeps the original test metrics even when training objectives differ: RMSE and δ1 are common outcome metrics. The objective and local test loss are shown separately; numeric training-loss values from different formulas/scales are not treated as a shared ranking.

Sources: Wofk et al., [FastDepth Table I](https://fastdepth.mit.edu/2019_icra_fastdepth.pdf); the [FastDepth author thesis](https://dwofk.github.io/docs/dwofk_meng_thesis_final.pdf) for its L1 recipe; Laina et al., [FCRN paper](https://arxiv.org/abs/1606.00373) for reverse Huber; Eigen et al., [2014 paper](https://arxiv.org/abs/1406.2283) and [2015 paper](https://openaccess.thecvf.com/content_iccv_2015/papers/Eigen_Predicting_Depth_Surface_ICCV_2015_paper.pdf) for the scale-invariant log-depth terms (the 2015 model also matches depth gradients). The Xian objective is not stated in FastDepth Table I.
