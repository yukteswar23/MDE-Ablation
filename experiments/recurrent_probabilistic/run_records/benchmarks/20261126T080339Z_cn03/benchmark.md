# Plaksha runtime benchmark — cn03

- CPU: AMD EPYC 9335 32-Core Processor
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb
- Visible GPU memory: 25.4 GB
- Input: 1×3×240×320, FP32; model forward only unless labeled H2D+model
- Warmup / timed runs: 30 / 150

| run | params (M) | AbsRel | RMSE (m) | δ1 | test log-depth NLL | CPU 1T median (ms) | CPU 4T median (ms) | GPU model-only median (ms) | GPU H2D+model median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control_seed0 | 1.248 | 0.1784 | 0.6230 | 0.7223 | 1.1855113453592034 | 24.33 | 11.94 | 1.90 | 1.93
| control_seed1 | 1.248 | 0.1819 | 0.6280 | 0.7173 | 1.0072464615046772 | 21.44 | 8.55 | 1.84 | 1.88
| control_seed2 | 1.248 | 0.1806 | 0.6314 | 0.7144 | 1.060394785104039 | 21.17 | 8.57 | 1.84 | 1.88
| recurrent_seed0 | 1.248 | 0.2109 | 0.6969 | 0.6588 | -0.742541432333683 | 31.41 | 12.33 | 2.53 | 2.59
| recurrent_seed1 | 1.248 | 0.3162 | 0.8931 | 0.5341 | 2.563712760256404 | 31.83 | 12.21 | 2.50 | 2.55
| recurrent_seed2 | 1.248 | 0.1846 | 0.6590 | 0.6974 | 1.5353295428350686 | 31.47 | 12.29 | 2.48 | 2.54
