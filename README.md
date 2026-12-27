# BW-UCR-TSC-PRISM: Native C++20/OpenMP Multi-View Time-Series Classification & Mondrian Conformal Uncertainty Across 30 Official UCR 2018 Benchmarks

Clean-room native C++20/OpenMP + PyTorch RTX 4060 multi-view classifier (**BespokeWorks Time-Series Octathlon Pillar #8**) evaluated across **30/30 canonical official UCR 2018 multi-domain datasets** (**70,223 locked series**: 28,104 train + 42,119 test).

## Headline Leaderboard (30/30 Official UCR 2018 Datasets)

| Arm | Mean Acc | Pooled Acc | Macro-F1 | Brier | ECE | Friedman Rk (Acc) |
|---|---:|---:|---:|---:|---:|---:|
| **BW-UCR-TSC-PRISM (#1/9)** | **88.63%** | **88.02%** | **85.13%** | **0.1598** | **0.0393** | **2.65** |
| `Abl_NoDiffSpectrum` | 88.14% | 87.27% | 84.77% | 0.1670 | 0.0411 | 2.73 |
| `Abl_EqualAvg` | 88.11% | 87.20% | 84.55% | 0.1874 | 0.1033 | 3.35 |
| `SingleView_MiniRocket_Raw` | 87.29% | 85.93% | 84.29% | 0.1873 | 0.0466 | 4.25 |
| `InceptionTime_SE` | 84.92% | 85.46% | 80.35% | 0.2196 | 0.0780 | 3.93 |
| `1NN_DTW_SC` | 78.86% | 78.76% | 76.21% | 0.3031 | 0.0763 | 7.05 |

- **Mondrian 90% Conformal:** 93.58% coverage, 73.7% singletons, avg set size 1.41.
- **Mondrian 95% Conformal:** 96.39% coverage, 52.1% singletons, avg set size 4.85.
- **Hostile `y_test` Corruption:** Exact `0.000000e+00` drift.

![BW-UCR-TSC-PRISM Dashboard](results/ucr_tsc_prism_dashboard.png)
