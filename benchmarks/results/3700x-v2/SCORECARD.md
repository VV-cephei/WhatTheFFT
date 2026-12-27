# CPU benchmark scorecard

Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.

## Project workloads

Faster than the stock host path in **602/608 (99.0%)**. Strictly over 98% requires 596 wins. The gap is 0.

| Tested path | Standard | Additional workloads | Combined | 5% band |
|---|---:|---:|---:|---:|
| SciPy | 12/12 · +51.8% | 72/72 · +43.5% | 84/84 · +44.8% | 82 / 2 / 0 |
| PyTorch CPU | 10/10 · +44.5% | 72/72 · +47.3% | 82/82 · +46.9% | 82 / 0 / 0 |
| FFmpeg | 3/3 · +18.2% | 3/3 · +19.7% | 6/6 · +18.9% | 4 / 2 / 0 |
| GNU Radio | 30/32 · +33.5% | 48/48 · +53.0% | 78/80 · +46.0% | 75 / 5 / 0 |
| LAMMPS | 3/4 · +4.2% | 4/4 · +15.7% | 7/8 · +10.2% | 5 / 3 / 0 |
| OpenCV | 48/48 · +39.8% | 141/144 · +69.2% | 189/192 · +63.6% | 188 / 2 / 2 |
| JUCE | 33/33 · +93.9% | — | 33/33 · +93.9% | 33 / 0 / 0 |
| FLINT d1c | 20/20 · +97.3% | 24/24 · +98.4% | 44/44 · +97.9% | 44 / 0 / 0 |
| Audacity | 22/22 · +55.0% | — | 22/22 · +55.0% | 22 / 0 / 0 |
| Blender ocean | 21/21 · +16.8% | 36/36 · +35.5% | 57/57 · +29.1% | 52 / 5 / 0 |
| **Cases** | 202/205 | 400/403 | 602/608 | 587 / 19 / 2 |

Case counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.

## Standalone forward transforms

Wins against all three in the same case **467/516 (90.5%)**. Strictly over 98% requires 506 wins. The gap is 39.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 115/132 · +21.1% | 126/132 · +45.6% | 132/132 · +77.1% | 112/132 · +18.3% | 99 / 14 / 19 |
| Additional sizes | 372/384 · +46.3% | 384/384 · +55.0% | 366/384 · +53.5% | 355/384 · +31.1% | 339 / 25 / 20 |
| **Total** | 487/516 · +40.8% | 510/516 · +52.8% | 498/516 · +61.2% | 467/516 · +28.0% | 438 / 39 / 39 |
| c128 | 120/129 · +21.7% | 129/129 · +51.4% | 124/129 · +49.9% | 116/129 · +17.0% | 102 / 17 / 10 |
| c64 | 127/129 · +41.9% | 126/129 · +50.1% | 122/129 · +62.6% | 117/129 · +26.7% | 112 / 6 / 11 |
| r64 | 114/129 · +32.7% | 128/129 · +51.9% | 125/129 · +59.0% | 110/129 · +22.9% | 100 / 16 / 13 |
| r32 | 126/129 · +59.8% | 127/129 · +57.4% | 127/129 · +70.6% | 124/129 · +42.7% | 124 / 0 / 5 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 58/64 · +24.6% | 64/64 · +50.4% | 62/64 · +58.9% | 57/64 · +20.2% | 54 / 6 / 4 |
| odd-357 | 64/64 · +52.1% | 64/64 · +53.9% | 54/64 · +30.0% | 54/64 · +27.1% | 52 / 3 / 9 |
| even-7 | 60/64 · +27.1% | 64/64 · +52.5% | 64/64 · +63.1% | 60/64 · +24.8% | 58 / 3 / 3 |
| factor-11-13 | 63/64 · +43.5% | 64/64 · +50.8% | 64/64 · +54.2% | 63/64 · +31.4% | 58 / 6 / 0 |
| large-factor | 63/64 · +54.9% | 64/64 · +62.8% | 58/64 · +52.1% | 57/64 · +35.8% | 57 / 3 / 4 |
| prime | 64/64 · +64.4% | 64/64 · +58.4% | 64/64 · +56.4% | 64/64 · +44.4% | 60 / 4 / 0 |
| Batch 1 | 231/240 · +43.4% | 240/240 · +53.9% | 237/240 · +62.8% | 228/240 · +35.0% | 219 / 14 / 7 |
| Batch 8 | 141/144 · +50.9% | 144/144 · +56.8% | 129/144 · +32.5% | 127/144 · +24.1% | 120 / 11 / 13 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations.
