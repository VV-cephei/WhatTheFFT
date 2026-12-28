# CPU benchmark scorecard

Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.

## Project workloads

Faster than the stock host path in **600/608 (98.7%)**. Strictly over 98% requires 596 wins. The gap is 0.

| Tested path | Standard | Additional workloads | Combined | 5% band |
|---|---:|---:|---:|---:|
| SciPy | 12/12 · +53.7% | 66/72 · +46.6% | 78/84 · +47.7% | 78 / 1 / 5 |
| PyTorch CPU | 10/10 · +50.0% | 72/72 · +57.4% | 82/82 · +56.5% | 81 / 1 / 0 |
| FFmpeg | 3/3 · +18.5% | 3/3 · +19.9% | 6/6 · +19.2% | 4 / 2 / 0 |
| GNU Radio | 32/32 · +36.7% | 48/48 · +64.8% | 80/80 · +55.5% | 76 / 4 / 0 |
| LAMMPS | 3/4 · +2.3% | 4/4 · +18.6% | 7/8 · +10.8% | 5 / 3 / 0 |
| OpenCV | 48/48 · +45.9% | 143/144 · +76.4% | 191/192 · +71.0% | 190 / 1 / 1 |
| JUCE | 33/33 · +94.0% | — | 33/33 · +94.0% | 33 / 0 / 0 |
| FLINT d1c | 20/20 · +97.3% | 24/24 · +98.4% | 44/44 · +98.0% | 44 / 0 / 0 |
| Audacity | 22/22 · +55.4% | — | 22/22 · +55.4% | 22 / 0 / 0 |
| Blender ocean | 21/21 · +21.9% | 36/36 · +36.7% | 57/57 · +31.6% | 54 / 3 / 0 |
| **Cases** | 204/205 | 396/403 | 600/608 | 587 / 15 / 6 |

Case counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.

## Standalone forward transforms

Wins against all three in the same case **485/516 (94.0%)**. Strictly over 98% requires 506 wins. The gap is 21.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 127/132 · +26.5% | 132/132 · +52.5% | 132/132 · +79.9% | 127/132 · +24.7% | 119 / 10 / 3 |
| Additional sizes | 372/384 · +50.3% | 382/384 · +60.3% | 369/384 · +58.4% | 358/384 · +37.6% | 352 / 11 / 21 |
| **Total** | 499/516 · +45.0% | 514/516 · +58.4% | 501/516 · +65.5% | 485/516 · +34.5% | 471 / 21 / 24 |
| c128 | 116/129 · +24.5% | 127/129 · +53.3% | 124/129 · +52.4% | 112/129 · +19.8% | 105 / 12 / 12 |
| c64 | 128/129 · +44.1% | 129/129 · +55.7% | 126/129 · +66.1% | 125/129 · +33.4% | 120 / 5 / 4 |
| r64 | 126/129 · +42.7% | 129/129 · +59.1% | 125/129 · +65.2% | 122/129 · +33.9% | 120 / 4 / 5 |
| r32 | 129/129 · +62.3% | 129/129 · +64.7% | 126/129 · +74.7% | 126/129 · +47.9% | 126 / 0 / 3 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 58/64 · +24.1% | 64/64 · +53.9% | 64/64 · +56.8% | 58/64 · +20.4% | 56 / 4 / 4 |
| odd-357 | 64/64 · +63.1% | 64/64 · +66.5% | 64/64 · +51.4% | 64/64 · +48.6% | 64 / 0 / 0 |
| even-7 | 59/64 · +28.8% | 64/64 · +53.8% | 64/64 · +64.6% | 59/64 · +26.4% | 58 / 4 / 2 |
| factor-11-13 | 64/64 · +50.2% | 64/64 · +60.5% | 64/64 · +61.2% | 64/64 · +42.3% | 63 / 1 / 0 |
| large-factor | 64/64 · +59.0% | 62/64 · +63.0% | 50/64 · +54.5% | 50/64 · +34.8% | 49 / 1 / 14 |
| prime | 63/64 · +62.8% | 64/64 · +62.3% | 63/64 · +60.8% | 63/64 · +47.7% | 62 / 1 / 1 |
| Batch 1 | 231/240 · +46.9% | 239/240 · +58.5% | 234/240 · +66.5% | 226/240 · +40.9% | 221 / 8 / 11 |
| Batch 8 | 141/144 · +55.4% | 143/144 · +63.0% | 135/144 · +40.3% | 132/144 · +31.7% | 131 / 3 / 10 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

## Standalone inverse transforms

Wins against all three in the same case **485/516 (94.0%)**. Strictly over 98% requires 506 wins. The gap is 21.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 127/132 · +33.9% | 132/132 · +51.1% | 132/132 · +77.9% | 127/132 · +29.1% | 121 / 9 / 2 |
| Additional sizes | 372/384 · +51.0% | 381/384 · +60.5% | 369/384 · +55.7% | 358/384 · +37.1% | 352 / 10 / 22 |
| **Total** | 499/516 · +47.1% | 513/516 · +58.3% | 501/516 · +62.9% | 485/516 · +35.1% | 473 / 19 / 24 |
| ic128 | 115/129 · +25.0% | 126/129 · +53.4% | 124/129 · +53.5% | 111/129 · +20.0% | 105 / 11 / 13 |
| ic64 | 127/129 · +44.2% | 129/129 · +55.8% | 126/129 · +67.3% | 124/129 · +33.6% | 121 / 4 / 4 |
| ir64 | 128/129 · +47.8% | 129/129 · +58.8% | 125/129 · +60.2% | 124/129 · +36.9% | 121 / 4 / 4 |
| ir32 | 129/129 · +64.3% | 129/129 · +64.2% | 126/129 · +68.6% | 126/129 · +47.1% | 126 / 0 / 3 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 60/64 · +26.4% | 64/64 · +53.0% | 64/64 · +52.7% | 60/64 · +23.5% | 56 / 4 / 4 |
| odd-357 | 64/64 · +63.3% | 64/64 · +67.0% | 64/64 · +46.2% | 64/64 · +43.3% | 64 / 0 / 0 |
| even-7 | 59/64 · +31.0% | 64/64 · +53.4% | 64/64 · +61.0% | 59/64 · +29.1% | 59 / 2 / 3 |
| factor-11-13 | 64/64 · +52.3% | 64/64 · +61.5% | 64/64 · +58.9% | 64/64 · +42.5% | 62 / 2 / 0 |
| large-factor | 64/64 · +59.2% | 61/64 · +63.6% | 50/64 · +53.3% | 50/64 · +33.6% | 50 / 1 / 13 |
| prime | 61/64 · +62.0% | 64/64 · +62.4% | 63/64 · +60.1% | 61/64 · +47.0% | 61 / 1 / 2 |
| Batch 1 | 231/240 · +47.8% | 238/240 · +58.5% | 234/240 · +62.5% | 226/240 · +39.2% | 221 / 7 / 12 |
| Batch 8 | 141/144 · +56.0% | 143/144 · +63.5% | 135/144 · +41.4% | 132/144 · +33.4% | 131 / 3 / 10 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

## Independent accuracy checks

| Format | Checks | Maximum relative L2 | Maximum absolute RMS |
|---|---:|---:|---:|
| c128 | 196 | 8.868e-16 | 5.622e-12 |
| c64 | 196 | 3.237e-07 | 0.002193 |
| r32 | 196 | 3.306e-07 | 0.002232 |
| r64 | 196 | 8.773e-16 | 5.908e-12 |
| ic128 | 196 | 8.69e-16 | 2.055e-15 |
| ic64 | 196 | 3.124e-07 | 1.132e-06 |
| ir32 | 196 | 3.361e-07 | 7.689e-07 |
| ir64 | 196 | 8.529e-16 | 1.456e-15 |

The direct DFT uses 80 decimal digits. Larger cases use extended precision. The inverse accuracy check uses normalized results. Timing comparisons use unnormalized results.

## Standalone ties and losses

| Grid | Format | Length | Batch | Fastest reference | Extra time | Blocks won against it |
|---|---|---:|---:|---|---:|---:|
| standard | c128 | 2,048 | 1 | FFTW | 46.74% | 2/72 |
| standard | c64 | 240 | 1 | FFTW | 9.04% | 5/72 |
| standard | c128 | 64 | 1 | FFTW | 5.56% | 24/72 |
| standard | r64 | 1,000,000 | 1 | FFTW | 4.31% | 25/72 |
| standard | c128 | 240 | 1 | FFTW | 1.26% | 24/72 |
| validation | c128 | 782 | 8 | PocketFFT | 101.15% | 0/72 |
| validation | r64 | 782 | 8 | PocketFFT | 86.07% | 0/72 |
| validation | c64 | 782 | 8 | PocketFFT | 79.51% | 0/72 |
| validation | r32 | 782 | 8 | PocketFFT | 62.69% | 0/72 |
| validation | c128 | 782 | 1 | PocketFFT | 62.05% | 1/72 |
| validation | r64 | 1,978 | 1 | PocketFFT | 53.29% | 0/72 |
| validation | c128 | 1,978 | 1 | PocketFFT | 34.65% | 0/72 |
| validation | c128 | 2,250 | 1 | FFTW | 33.42% | 2/72 |
| validation | c64 | 1,978 | 8 | PocketFFT | 26.77% | 2/72 |
| validation | c128 | 1,978 | 8 | PocketFFT | 26.50% | 2/72 |
| validation | r32 | 1,659 | 8 | PocketFFT | 22.32% | 2/72 |
| validation | r64 | 1,978 | 8 | PocketFFT | 18.05% | 4/72 |
| validation | c128 | 66,150 | 1 | FFTW | 17.12% | 10/72 |
| validation | c128 | 54,371 | 1 | FFTW | 14.59% | 5/72 |
| validation | c128 | 7,350 | 1 | FFTW | 10.03% | 1/72 |
| validation | r32 | 1,978 | 8 | PocketFFT | 9.32% | 1/72 |
| validation | c128 | 200,000 | 1 | FFTW | 9.31% | 22/72 |
| validation | r64 | 782 | 1 | PocketFFT | 7.70% | 3/72 |
| validation | r64 | 8,100 | 1 | FFTW | 6.27% | 11/72 |
| validation | c128 | 2,250 | 8 | FFTW | 5.64% | 6/72 |
| validation | c64 | 782 | 1 | PocketFFT | 5.11% | 9/72 |
| validation | c128 | 7,350 | 8 | FFTW | 4.53% | 10/72 |
| validation | c128 | 686 | 1 | FFTW | 3.92% | 6/72 |
| validation | r64 | 972 | 1 | FFTW | 2.93% | 6/72 |
| validation | c128 | 686 | 8 | FFTW | 2.32% | 14/72 |
| validation | c128 | 138,240 | 1 | FFTW | 1.72% | 33/72 |
| standard | ir64 | 4,096 | 1 | FFTW | 16.03% | 3/72 |
| standard | ic64 | 128 | 1 | FFTW | 11.27% | 17/72 |
| standard | ic64 | 240 | 1 | FFTW | 4.68% | 10/72 |
| standard | ic128 | 240 | 1 | FFTW | 2.53% | 13/72 |
| standard | ic128 | 2,048 | 1 | FFTW | 1.85% | 14/72 |
| validation | ic128 | 782 | 8 | PocketFFT | 96.36% | 0/72 |
| validation | ir64 | 782 | 8 | PocketFFT | 96.36% | 0/72 |
| validation | ic64 | 782 | 8 | PocketFFT | 74.50% | 0/72 |
| validation | ir32 | 782 | 8 | PocketFFT | 64.46% | 0/72 |
| validation | ic128 | 782 | 1 | PocketFFT | 62.59% | 0/72 |
| validation | ic128 | 1,978 | 1 | PocketFFT | 62.49% | 0/72 |
| validation | ic128 | 2,250 | 1 | FFTW | 37.96% | 0/72 |
| validation | ic128 | 1,978 | 8 | PocketFFT | 24.86% | 1/72 |
| validation | ir64 | 782 | 1 | PocketFFT | 24.63% | 5/72 |
| validation | ir64 | 1,978 | 8 | PocketFFT | 21.26% | 1/72 |
| validation | ic128 | 54,371 | 1 | FFTW | 20.07% | 6/72 |
| validation | ir32 | 1,659 | 8 | PocketFFT | 19.25% | 3/72 |
| validation | ic64 | 1,978 | 8 | PocketFFT | 18.79% | 3/72 |
| validation | ic128 | 66,150 | 1 | FFTW | 16.62% | 5/72 |
| validation | ic128 | 7,350 | 1 | FFTW | 15.47% | 8/72 |
| validation | ic128 | 200,000 | 1 | FFTW | 12.01% | 16/72 |
| validation | ir32 | 1,978 | 8 | PocketFFT | 8.88% | 1/72 |
| validation | ic128 | 2,250 | 8 | FFTW | 6.67% | 8/72 |
| validation | ic64 | 782 | 1 | PocketFFT | 5.84% | 8/72 |
| validation | ic128 | 138,240 | 1 | FFTW | 5.79% | 26/72 |
| validation | ic128 | 686 | 1 | FFTW | 5.37% | 0/72 |
| validation | ic128 | 27,437 | 1 | FFTW | 5.17% | 23/72 |
| validation | ic128 | 121,039 | 1 | FFTW | 3.90% | 16/72 |
| validation | ic128 | 686 | 8 | FFTW | 3.00% | 7/72 |
| validation | ic128 | 7,350 | 8 | FFTW | 0.82% | 28/72 |
| validation | ir64 | 1,978 | 1 | PocketFFT | 0.23% | 31/72 |

The fastest reference has the largest paired median time ratio in that case. A tie counts as a missed win.

## Host ties and losses

| Project | Grid | Workload | Extra time |
|---|---|---|---:|
| LAMMPS | standard | ranks=1, grid=32, steps=20 | 1.04% |
| SciPy | validation | host=scipy, task=rfft, shape=32x782, dtype=float64 | 23.83% |
| SciPy | validation | host=scipy, task=circular-conv, shape=32x782, dtype=float64 | 15.28% |
| SciPy | validation | host=scipy, task=rfft, shape=32x782, dtype=float32 | 11.92% |
| SciPy | validation | host=scipy, task=welch, shape=32x782, dtype=float64 | 8.81% |
| SciPy | validation | host=scipy, task=circular-conv, shape=32x782, dtype=float32 | 7.33% |
| SciPy | validation | host=scipy, task=welch, shape=32x782, dtype=float32 | 4.79% |
| OpenCV | validation | precision=f64, format=complex, axes=rows, height=17, width=782 | 70.19% |

Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations.
