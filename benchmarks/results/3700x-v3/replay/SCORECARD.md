# CPU benchmark scorecard

Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.

## Project workloads

Faster than the stock host path in **605/608 (99.5%)**. Strictly over 98% requires 596 wins. The gap is 0.

| Tested path | Standard | Additional workloads | Combined | 5% band |
|---|---:|---:|---:|---:|
| SciPy | 12/12 · +53.9% | 72/72 · +47.6% | 84/84 · +48.6% | 83 / 1 / 0 |
| PyTorch CPU | 10/10 · +50.5% | 72/72 · +55.5% | 82/82 · +54.9% | 82 / 0 / 0 |
| FFmpeg | 3/3 · +17.7% | 3/3 · +19.2% | 6/6 · +18.5% | 4 / 2 / 0 |
| GNU Radio | 32/32 · +36.8% | 48/48 · +63.4% | 80/80 · +54.5% | 77 / 3 / 0 |
| LAMMPS | 3/4 · +0.8% | 4/4 · +18.0% | 7/8 · +9.8% | 4 / 4 / 0 |
| OpenCV | 48/48 · +45.3% | 144/144 · +78.3% | 192/192 · +72.7% | 192 / 0 / 0 |
| JUCE | 33/33 · +93.9% | — | 33/33 · +93.9% | 33 / 0 / 0 |
| FLINT d1c | 20/20 · +97.3% | 24/24 · +98.4% | 44/44 · +98.0% | 44 / 0 / 0 |
| Audacity | 22/22 · +54.9% | — | 22/22 · +54.9% | 22 / 0 / 0 |
| Blender ocean | 19/21 · +20.0% | 36/36 · +42.0% | 55/57 · +34.7% | 51 / 6 / 0 |
| **Cases** | 202/205 | 403/403 | 605/608 | 592 / 16 / 0 |

Case counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.

## Standalone forward transforms

Wins against all three in the same case **513/516 (99.4%)**. Strictly over 98% requires 506 wins. The gap is 0.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 129/132 · +31.5% | 132/132 · +52.4% | 132/132 · +79.7% | 129/132 · +28.9% | 125 / 6 / 1 |
| Additional sizes | 384/384 · +54.7% | 384/384 · +61.9% | 384/384 · +60.7% | 384/384 · +41.9% | 380 / 4 / 0 |
| **Total** | 513/516 · +49.6% | 516/516 · +59.7% | 516/516 · +66.8% | 513/516 · +38.8% | 505 / 10 / 1 |
| c128 | 128/129 · +29.0% | 129/129 · +55.6% | 129/129 · +54.4% | 128/129 · +24.9% | 123 / 6 / 0 |
| c64 | 127/129 · +49.0% | 129/129 · +56.1% | 129/129 · +67.5% | 127/129 · +35.9% | 125 / 3 / 1 |
| r64 | 129/129 · +45.7% | 129/129 · +61.0% | 129/129 · +66.8% | 129/129 · +37.9% | 128 / 1 / 0 |
| r32 | 129/129 · +67.3% | 129/129 · +65.2% | 129/129 · +75.3% | 129/129 · +53.2% | 129 / 0 / 0 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 64/64 · +32.4% | 64/64 · +54.9% | 64/64 · +62.7% | 64/64 · +28.1% | 63 / 1 / 0 |
| odd-357 | 64/64 · +64.7% | 64/64 · +66.1% | 64/64 · +48.8% | 64/64 · +46.6% | 64 / 0 / 0 |
| even-7 | 64/64 · +32.6% | 64/64 · +55.7% | 64/64 · +65.5% | 64/64 · +30.3% | 63 / 1 / 0 |
| factor-11-13 | 64/64 · +53.2% | 64/64 · +59.0% | 64/64 · +61.9% | 64/64 · +43.1% | 64 / 0 / 0 |
| large-factor | 64/64 · +67.4% | 64/64 · +73.1% | 64/64 · +65.7% | 64/64 · +53.8% | 63 / 1 / 0 |
| prime | 64/64 · +64.8% | 64/64 · +59.1% | 64/64 · +57.1% | 64/64 · +45.5% | 63 / 1 / 0 |
| Batch 1 | 240/240 · +51.9% | 240/240 · +60.8% | 240/240 · +68.3% | 240/240 · +45.0% | 237 / 3 / 0 |
| Batch 8 | 144/144 · +59.0% | 144/144 · +63.7% | 144/144 · +43.7% | 144/144 · +36.5% | 143 / 1 / 0 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

## Independent accuracy checks

| Format | Checks | Maximum relative L2 | Maximum absolute RMS |
|---|---:|---:|---:|
| c128 | 196 | 8.474e-16 | 4.729e-12 |
| c64 | 196 | 3.033e-07 | 0.001637 |
| r32 | 196 | 2.805e-07 | 0.00162 |
| r64 | 196 | 7.811e-16 | 4.288e-12 |

The direct DFT uses 80 decimal digits. Larger cases use extended precision. The inverse accuracy check uses normalized results. Timing comparisons use unnormalized results.

## Standalone ties and losses

| Grid | Format | Length | Batch | Fastest reference | Extra time | Blocks won against it |
|---|---|---:|---:|---|---:|---:|
| standard | c64 | 128 | 1 | FFTW | 14.06% | 6/72 |
| standard | c128 | 240 | 1 | FFTW | 1.80% | 17/72 |
| standard | c64 | 240 | 1 | FFTW | 0.88% | 26/72 |

The fastest reference has the largest paired median time ratio in that case. A tie counts as a missed win.

## Host ties and losses

| Project | Grid | Workload | Extra time |
|---|---|---|---:|
| LAMMPS | standard | ranks=1, grid=32, steps=20 | 1.71% |
| Blender ocean | standard | task=all-fields, n=512 | 2.95% |
| Blender ocean | standard | task=height, n=480 | 0.57% |

Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations.
