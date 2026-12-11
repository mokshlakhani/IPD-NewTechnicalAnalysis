# 10-Iteration Quantitative Research & Engineering Overhaul Report
Universe: 503 NSE stocks (Kite Parquet + Numba JIT + Yahoo Finance OHLCV/Volume/India VIX/Global Macro), 2021–2026, `0.20%` round-trip costs, Rs 3,00,000 pooled capital.
Validation discipline: Iterations 6–10 engineered and gated strictly on Purged & Embargoed Walk-Forward CV (`2023–2025`, `< 2026-01-01`). `2026-01-01..2026-10-01` Holdout and `2026-10-02..2026-12-11` Q4 Live Unseen windows evaluated once after freezing.

## Purged Walk-Forward OOS (2023–2025)
| Version | n | Win% (Block 95% CI) | Gross avgR | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |
|---|---|---|---|---|---|---|---|---|---|---|
| Iter 0: Baseline v6 (N=90) | 124 | 39.5% [30-50] | +0.309 | +0.086 | +13,611 | 0.50 | 3.9% | 0.39 | 1.20 | 0.047 |
| Iter 0b: Clean Math (N=4) | 146 | 34.9% [27-44] | +0.182 | -0.064 | +5,432 | 0.21 | 3.9% | 0.15 | 1.07 | 0.243 |
| Iter 1: Osler + cR<=0.28 (N=8) | 97 | 40.2% [31-51] | +0.378 | +0.240 | +21,533 | 0.83 | 3.3% | 0.72 | 1.38 | 0.498 |
| Iter 2: +Corwin-Schultz + StockRS (N=14) | 73 | 46.6% [36-59] | +0.560 | +0.422 | +28,199 | 1.23 | 2.1% | 1.49 | 1.71 | 0.678 |
| Iter 3: +Kaminski-Lo Adaptive RR (N=19) | 73 | 46.6% [36-59] | +0.595 | +0.456 | +30,576 | 1.29 | 2.1% | 1.61 | 1.77 | 0.670 |
| Iter 4: +Barroso Vol + DM Breadth (N=24) | 73 | 46.6% [36-59] | +0.595 | +0.456 | +34,742 | 1.32 | 2.5% | 1.51 | 1.89 | 0.653 |
| Iter 5: +Uniqueness Ensemble & Kelly (N=40) | 66 | 51.5% [39-65] | +0.777 | +0.645 | +41,521 | 1.54 | 1.9% | 2.33 | 2.39 | 0.755 |
| Iter 6: +Volume Conviction Tilt (N=46) | 66 | 51.5% [39-65] | +0.777 | +0.645 | +45,173 | 1.55 | 2.1% | 2.36 | 2.41 | 0.738 |
| Iter 7: +RMZ ResMom+52W+FIP+BNS (N=55) | 136 | 49.3% [39-59] | +0.616 | +0.513 | +80,630 | 1.93 | 2.1% | 3.91 | 2.00 | 0.914 |
| Iter 8: +India VIX VRP + ScaleOut (N=64) | 136 | 52.9% [43-62] | +0.610 | +0.508 | +83,716 | 1.93 | 2.2% | 3.91 | 2.07 | 0.902 |
| Iter 9: +Venn-Abers Calibrated RMZ (N=74, Fixed Rs1k) | 126 | 55.6% [46-65] | +0.700 | +0.596 | +106,129 | 2.10 | 2.3% | 4.76 | 2.32 | 0.949 |
| Iter 10: +Grossman-Zhou 10% DD Compound (N=82) | 126 | 55.6% [46-65] | +0.700 | +0.596 | +128,037 | 2.01 | 2.9% | 4.33 | 2.15 | 0.904 |

## Untouched Holdout (2026-01-01 to 2026-10-01)
| Version | n | Win% (Block 95% CI) | Gross avgR | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |
|---|---|---|---|---|---|---|---|---|---|---|
| Iter 0: Baseline v6 (N=90) | 40 | 55.0% [38-71] | +0.710 | +0.481 | +19,325 | 2.60 | 1.1% | 8.23 | 2.22 | 0.390 |
| Iter 0b: Clean Math (N=4) | 47 | 46.8% [32-61] | +0.463 | +0.232 | +13,328 | 1.72 | 1.4% | 4.34 | 1.61 | 0.678 |
| Iter 1: Osler + cR<=0.28 (N=8) | 33 | 51.5% [42-60] | +0.558 | +0.409 | +12,826 | 1.79 | 1.4% | 4.36 | 1.76 | 0.538 |
| Iter 2: +Corwin-Schultz + StockRS (N=14) | 27 | 55.6% [47-65] | +0.682 | +0.533 | +13,687 | 2.06 | 1.4% | 4.64 | 2.09 | 0.519 |
| Iter 3: +Kaminski-Lo Adaptive RR (N=19) | 27 | 55.6% [47-65] | +0.673 | +0.523 | +13,456 | 2.03 | 1.4% | 4.55 | 2.07 | 0.444 |
| Iter 4: +Barroso Vol + DM Breadth (N=24) | 27 | 55.6% [47-65] | +0.673 | +0.523 | +16,982 | 2.43 | 0.9% | 8.40 | 2.53 | 0.555 |
| Iter 5: +Uniqueness Ensemble & Kelly (N=40) | 23 | 52.2% [37-67] | +0.584 | +0.442 | +11,001 | 1.80 | 1.2% | 4.67 | 2.06 | 0.216 |
| Iter 6: +Volume Conviction Tilt (N=46) | 23 | 52.2% [37-67] | +0.584 | +0.442 | +11,886 | 1.81 | 1.4% | 4.33 | 2.06 | 0.202 |
| Iter 7: +RMZ ResMom+52W+FIP+BNS (N=55) | 41 | 46.3% [37-55] | +0.431 | +0.318 | +13,388 | 1.78 | 1.6% | 4.13 | 1.61 | 0.191 |
| Iter 8: +India VIX VRP + ScaleOut (N=64) | 42 | 57.1% [46-65] | +0.504 | +0.392 | +18,762 | 2.38 | 1.0% | 8.74 | 2.03 | 0.349 |
| Iter 9: +Venn-Abers Calibrated RMZ (N=74, Fixed Rs1k) | 36 | 55.6% [41-64] | +0.512 | +0.393 | +19,625 | 2.21 | 1.1% | 8.69 | 2.10 | 0.267 |
| Iter 10: +Grossman-Zhou 10% DD Compound (N=82) | 36 | 55.6% [41-64] | +0.512 | +0.393 | +21,893 | 2.10 | 1.3% | 8.05 | 2.01 | 0.222 |

## Combined True OOS (2023–2026-10-01)
| Version | n | Win% (Block 95% CI) | Gross avgR | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |
|---|---|---|---|---|---|---|---|---|---|---|
| Iter 0: Baseline v6 (N=90) | 164 | 43.3% [34-52] | +0.406 | +0.183 | +32,935 | 0.92 | 3.9% | 0.74 | 1.39 | 0.234 |
| Iter 0b: Clean Math (N=4) | 193 | 37.8% [30-45] | +0.250 | +0.008 | +18,760 | 0.53 | 3.9% | 0.42 | 1.18 | 0.492 |
| Iter 1: Osler + cR<=0.28 (N=8) | 130 | 43.1% [36-51] | +0.424 | +0.283 | +34,358 | 1.03 | 3.3% | 0.90 | 1.47 | 0.723 |
| Iter 2: +Corwin-Schultz + StockRS (N=14) | 100 | 49.0% [40-59] | +0.593 | +0.452 | +41,887 | 1.40 | 2.1% | 1.73 | 1.80 | 0.873 |
| Iter 3: +Kaminski-Lo Adaptive RR (N=19) | 100 | 49.0% [40-59] | +0.616 | +0.474 | +44,032 | 1.44 | 2.1% | 1.81 | 1.84 | 0.861 |
| Iter 4: +Barroso Vol + DM Breadth (N=24) | 100 | 49.0% [40-59] | +0.616 | +0.474 | +51,724 | 1.53 | 2.5% | 1.75 | 2.03 | 0.895 |
| Iter 5: +Uniqueness Ensemble & Kelly (N=40) | 89 | 51.7% [42-62] | +0.727 | +0.592 | +52,522 | 1.57 | 1.9% | 2.32 | 2.31 | 0.881 |
| Iter 6: +Volume Conviction Tilt (N=46) | 89 | 51.7% [42-62] | +0.727 | +0.592 | +57,059 | 1.58 | 2.1% | 2.35 | 2.32 | 0.872 |
| Iter 7: +RMZ ResMom+52W+FIP+BNS (N=55) | 177 | 48.6% [41-56] | +0.573 | +0.468 | +94,018 | 1.88 | 2.1% | 3.56 | 1.92 | 0.958 |
| Iter 8: +India VIX VRP + ScaleOut (N=64) | 178 | 53.9% [46-61] | +0.585 | +0.480 | +102,478 | 1.95 | 2.2% | 3.71 | 2.06 | 0.970 |
| Iter 9: +Venn-Abers Calibrated RMZ (N=74, Fixed Rs1k) | 162 | 55.6% [48-63] | +0.658 | +0.551 | +125,755 | 2.08 | 2.3% | 4.37 | 2.28 | 0.983 |
| Iter 10: +Grossman-Zhou 10% DD Compound (N=82) | 162 | 55.6% [48-63] | +0.658 | +0.551 | +155,840 | 2.00 | 3.1% | 3.88 | 2.12 | 0.963 |

**Paired Monthly-Block 95% Diff CI (Iter 9/10 vs Iter 5, 2023–2026):** Win% `-2.0 to +9.1 pts` | Net avgR `-0.258 to +0.135`
**Paired Monthly-Block 95% Diff CI (Iter 9/10 vs Iter 0, 2023–2026):** Win% `+4.8 to +19.1 pts` | Net avgR `+0.148 to +0.583`

## Brand-New Unseen Live Window (2026-10-02 to 2026-12-11, Yahoo Finance Extended)
| Frozen Engine | n (taken/open) | Win% | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |
|---|---|---|---|---|---|---|---|---|---|
| Frozen Iter 5 (Fixed Rs1k) | 10 (0 open) | 10.0% | -0.932 | -6,570 | -4.85 | 2.8% | -7.73 | 0.22 | 0.000 |
| Frozen Iter 10 (Fixed Rs1k) | 13 (0 open) | 23.1% | -0.467 | -3,913 | -1.46 | 3.6% | -3.77 | 0.67 | 0.004 |
| Frozen Iter 10 (GZ-Compound Rs3L) | 13 (0 open) | 23.1% | -0.467 | -4,688 | -1.90 | 3.6% | -4.46 | 0.60 | 0.003 |

