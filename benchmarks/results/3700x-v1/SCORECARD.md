# CPU benchmark scorecard

Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.

## Project workloads

Faster than the stock host path in **552/608 (90.8%)**. Strictly over 98% requires 596 wins. The gap is 44.

| Tested path | Standard | Additional workloads | Combined | 5% band |
|---|---:|---:|---:|---:|
| SciPy | 12/12 · +48.5% | 55/72 · +17.0% | 67/84 · +22.4% | 58 / 14 / 12 |
| PyTorch CPU | 10/10 · +41.6% | 55/72 · +19.1% | 65/82 · +22.2% | 64 / 3 / 15 |
| FFmpeg | 3/3 · +15.7% | 3/3 · +16.9% | 6/6 · +16.3% | 5 / 1 / 0 |
| GNU Radio | 28/32 · +30.4% | 48/48 · +46.8% | 76/80 · +40.7% | 71 / 6 / 3 |
| LAMMPS | 2/4 · +0.8% | 4/4 · +11.8% | 6/8 · +6.5% | 4 / 4 / 0 |
| OpenCV | 46/48 · +36.5% | 135/144 · +62.1% | 181/192 · +56.9% | 179 / 4 / 9 |
| JUCE | 33/33 · +93.6% | — | 33/33 · +93.6% | 33 / 0 / 0 |
| FLINT d1c | 20/20 · +97.1% | 24/24 · +97.7% | 44/44 · +97.4% | 44 / 0 / 0 |
| Audacity | 22/22 · +54.4% | — | 22/22 · +54.4% | 22 / 0 / 0 |
| Blender ocean | 19/21 · +15.6% | 33/36 · +15.8% | 52/57 · +15.7% | 44 / 11 / 2 |
| **Cases** | 195/205 | 357/403 | 552/608 | 524 / 43 / 41 |

Case counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.

## Standalone forward transforms

Wins against all three in the same case **320/516 (62.0%)**. Strictly over 98% requires 506 wins. The gap is 186.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 79/132 · +8.9% | 121/132 · +37.2% | 132/132 · +73.2% | 76/132 · +5.7% | 68 / 12 / 52 |
| Additional sizes | 303/384 · +31.2% | 381/384 · +42.2% | 309/384 · +40.5% | 244/384 · +11.8% | 226 / 39 / 119 |
| **Total** | 382/516 · +26.0% | 502/516 · +41.0% | 441/516 · +51.5% | 320/516 · +10.3% | 294 / 51 / 171 |
| c128 | 69/129 · +3.2% | 126/129 · +39.9% | 110/129 · +38.7% | 59/129 · -2.2% | 50 / 19 / 60 |
| c64 | 111/129 · +32.4% | 125/129 · +41.7% | 111/129 · +56.2% | 90/129 · +14.8% | 83 / 13 / 33 |
| r64 | 77/129 · +10.8% | 125/129 · +36.3% | 109/129 · +45.2% | 64/129 · -2.0% | 56 / 14 / 59 |
| r32 | 125/129 · +48.8% | 126/129 · +45.7% | 111/129 · +62.3% | 107/129 · +27.0% | 105 / 5 / 19 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 36/64 · +10.2% | 64/64 · +40.7% | 58/64 · +50.9% | 33/64 · +5.0% | 29 / 10 / 25 |
| odd-357 | 64/64 · +40.7% | 64/64 · +43.0% | 42/64 · +13.7% | 42/64 · +10.1% | 40 / 3 / 21 |
| even-7 | 35/64 · +12.4% | 64/64 · +42.7% | 61/64 · +55.5% | 34/64 · +9.7% | 30 / 11 / 23 |
| factor-11-13 | 63/64 · +41.5% | 64/64 · +48.9% | 60/64 · +52.5% | 59/64 · +28.7% | 58 / 2 / 4 |
| large-factor | 46/64 · +26.4% | 64/64 · +39.4% | 39/64 · +23.4% | 29/64 · -3.8% | 26 / 7 / 31 |
| prime | 59/64 · +47.0% | 61/64 · +38.0% | 49/64 · +35.0% | 47/64 · +17.5% | 43 / 6 / 15 |
| Batch 1 | 186/240 · +30.2% | 238/240 · +43.2% | 228/240 · +54.1% | 180/240 · +20.0% | 170 / 18 / 52 |
| Batch 8 | 117/144 · +32.7% | 143/144 · +40.5% | 81/144 · +8.1% | 64/144 · -3.7% | 56 / 21 / 67 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations.
