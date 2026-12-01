# Relative test-set comparison with published NYU values

RMSE relative change is `(ours - paper) / paper × 100`; positive means higher RMSE. δ1 is shown as an absolute percentage-point difference and a relative percent change; negative means lower δ1.

| Variant | Paper reference | Test RMSE (m), mean ± SD | RMSE relative change | Test δ1, mean ± SD | δ1 difference (pp) | δ1 relative change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| control | Eigen et al. (2014) | 0.627 ± 0.003 | -30.8% | 0.718 ± 0.003 | +10.7 | +17.5% |
| control | Eigen et al. (2015), AlexNet | 0.627 ± 0.003 | -16.7% | 0.718 ± 0.003 | +2.1 | +3.0% |
| control | Eigen et al. (2015), VGG | 0.627 ± 0.003 | -2.1% | 0.718 ± 0.003 | -5.1 | -6.6% |
| control | Laina et al. (2016), UpConv | 0.627 ± 0.003 | +3.9% | 0.718 ± 0.003 | -7.1 | -9.0% |
| control | Laina et al. (2016), UpProj | 0.627 ± 0.003 | +9.5% | 0.718 ± 0.003 | -9.3 | -11.5% |
| control | Xian et al. (2018) | 0.627 ± 0.003 | -4.9% | 0.718 ± 0.003 | -6.3 | -8.1% |
| control | FastDepth | 0.627 ± 0.003 | +3.9% | 0.718 ± 0.003 | -5.3 | -6.9% |
| recurrent | Eigen et al. (2014) | 0.750 ± 0.103 | -17.3% | 0.630 ± 0.070 | +1.9 | +3.1% |
| recurrent | Eigen et al. (2015), AlexNet | 0.750 ± 0.103 | -0.4% | 0.630 ± 0.070 | -6.7 | -9.6% |
| recurrent | Eigen et al. (2015), VGG | 0.750 ± 0.103 | +17.0% | 0.630 ± 0.070 | -13.9 | -18.1% |
| recurrent | Laina et al. (2016), UpConv | 0.750 ± 0.103 | +24.1% | 0.630 ± 0.070 | -15.9 | -20.1% |
| recurrent | Laina et al. (2016), UpProj | 0.750 ± 0.103 | +30.8% | 0.630 ± 0.070 | -18.1 | -22.3% |
| recurrent | Xian et al. (2018) | 0.750 ± 0.103 | +13.6% | 0.630 ± 0.070 | -15.1 | -19.3% |
| recurrent | FastDepth | 0.750 ± 0.103 | +24.1% | 0.630 ± 0.070 | -14.1 | -18.3% |

These compare shared test metrics for objective `probabilistic_nll` against every row in the supplied NYU table. Different training objectives do not prevent comparing RMSE and δ1, though this remains a comparison of published results rather than a controlled re-evaluation. See `paper_comparison.md` for objective and runtime details.
