# CPU benchmark scorecard

Cells give faster cases / tested cases and the percentage of time saved. Negative values mean slower execution. The 5% band counts faster by over 5% / within 5% / slower by over 5%. This sensitivity check does not imply statistical significance.

## Project workloads

Faster than the stock host path in **600/608 (98.7%)**. Strictly over 98% requires 596 wins. The gap is 0.

| Tested path | Standard | Additional workloads | Combined | 5% band |
|---|---:|---:|---:|---:|
| SciPy | 11/12 · +49.7% | 69/72 · +44.9% | 80/84 · +45.6% | 80 / 0 / 4 |
| PyTorch CPU | 10/10 · +52.8% | 72/72 · +66.1% | 82/82 · +64.7% | 82 / 0 / 0 |
| FFmpeg | 3/3 · +18.4% | 3/3 · +20.7% | 6/6 · +19.5% | 5 / 1 / 0 |
| GNU Radio | 32/32 · +39.4% | 48/48 · +67.9% | 80/80 · +58.6% | 80 / 0 / 0 |
| LAMMPS | 3/4 · -0.5% | 4/4 · +18.3% | 7/8 · +9.4% | 4 / 3 / 1 |
| OpenCV | 47/48 · +44.9% | 144/144 · +76.8% | 191/192 · +71.2% | 190 / 1 / 1 |
| JUCE | 33/33 · +94.2% | — | 33/33 · +94.2% | 33 / 0 / 0 |
| FLINT d1c | 20/20 · +97.2% | 24/24 · +98.4% | 44/44 · +97.9% | 44 / 0 / 0 |
| Audacity | 22/22 · +56.5% | — | 22/22 · +56.5% | 22 / 0 / 0 |
| Blender ocean | 21/21 · +21.7% | 34/36 · +41.7% | 55/57 · +35.0% | 51 / 5 / 1 |
| **Cases** | 202/205 | 398/403 | 600/608 | 591 / 10 / 7 |

Case counts give more weight to hosts with more tested combinations. No overall project speedup is inferred. LAMMPS uses loop time. JUCE and Audacity require powers of two for these calls.

## Standalone forward transforms

Wins against all three in the same case **501/516 (97.1%)**. Strictly over 98% requires 506 wins. The gap is 5.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 129/132 · +27.9% | 132/132 · +53.6% | 132/132 · +80.4% | 129/132 · +26.2% | 124 / 7 / 1 |
| Additional sizes | 376/384 · +52.6% | 384/384 · +62.9% | 380/384 · +60.2% | 372/384 · +40.6% | 366 / 12 / 6 |
| **Total** | 505/516 · +47.3% | 516/516 · +60.7% | 512/516 · +66.7% | 501/516 · +37.2% | 490 / 19 / 7 |
| c128 | 122/129 · +25.1% | 129/129 · +54.7% | 128/129 · +54.0% | 121/129 · +21.3% | 114 / 12 / 3 |
| c64 | 126/129 · +45.8% | 129/129 · +58.4% | 128/129 · +68.3% | 125/129 · +36.4% | 125 / 3 / 1 |
| r64 | 128/129 · +45.5% | 129/129 · +60.4% | 128/129 · +65.4% | 127/129 · +36.1% | 124 / 3 / 2 |
| r32 | 129/129 · +65.0% | 129/129 · +68.1% | 128/129 · +75.8% | 128/129 · +51.4% | 127 / 1 / 1 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 62/64 · +27.1% | 64/64 · +55.7% | 64/64 · +62.5% | 62/64 · +24.9% | 59 / 3 / 2 |
| odd-357 | 64/64 · +62.4% | 64/64 · +68.2% | 64/64 · +51.7% | 64/64 · +48.5% | 63 / 1 / 0 |
| even-7 | 62/64 · +29.5% | 64/64 · +56.9% | 64/64 · +65.7% | 62/64 · +28.2% | 61 / 3 / 0 |
| factor-11-13 | 64/64 · +59.0% | 64/64 · +64.7% | 64/64 · +57.0% | 64/64 · +45.5% | 64 / 0 / 0 |
| large-factor | 63/64 · +60.8% | 64/64 · +69.2% | 61/64 · +61.4% | 60/64 · +46.0% | 59 / 2 / 3 |
| prime | 61/64 · +63.7% | 64/64 · +60.7% | 63/64 · +61.2% | 60/64 · +46.1% | 60 / 3 / 1 |
| Batch 1 | 233/240 · +49.7% | 240/240 · +61.8% | 240/240 · +67.7% | 233/240 · +44.6% | 229 / 7 / 4 |
| Batch 8 | 143/144 · +57.2% | 144/144 · +64.8% | 140/144 · +43.5% | 139/144 · +33.4% | 137 / 5 / 2 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

## Standalone inverse transforms

Wins against all three in the same case **504/516 (97.7%)**. Strictly over 98% requires 506 wins. The gap is 2.

| Cases | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| Standard | 130/132 · +35.5% | 132/132 · +52.3% | 132/132 · +78.2% | 130/132 · +30.7% | 126 / 4 / 2 |
| Additional sizes | 377/384 · +53.6% | 384/384 · +63.2% | 381/384 · +57.7% | 374/384 · +40.2% | 369 / 9 / 6 |
| **Total** | 507/516 · +49.5% | 516/516 · +60.7% | 513/516 · +64.3% | 504/516 · +37.9% | 495 / 13 / 8 |
| ic128 | 123/129 · +25.9% | 129/129 · +54.6% | 129/129 · +54.8% | 123/129 · +21.7% | 118 / 7 / 4 |
| ic64 | 127/129 · +46.5% | 129/129 · +58.8% | 128/129 · +69.6% | 126/129 · +37.1% | 124 / 3 / 2 |
| ir64 | 128/129 · +50.5% | 129/129 · +60.6% | 128/129 · +61.0% | 127/129 · +39.4% | 125 / 3 / 1 |
| ir32 | 129/129 · +66.8% | 129/129 · +67.6% | 128/129 · +69.8% | 128/129 · +50.2% | 128 / 0 / 1 |

| Additional sizes | FFTW | MKL | PocketFFT | All three | 5% band |
|---|---:|---:|---:|---:|---:|
| even-235 | 63/64 · +29.3% | 64/64 · +55.2% | 64/64 · +60.2% | 63/64 · +28.8% | 61 / 3 / 0 |
| odd-357 | 64/64 · +63.5% | 64/64 · +68.3% | 64/64 · +47.5% | 64/64 · +44.3% | 63 / 1 / 0 |
| even-7 | 62/64 · +31.1% | 64/64 · +56.2% | 64/64 · +62.3% | 62/64 · +30.8% | 62 / 2 / 0 |
| factor-11-13 | 64/64 · +60.5% | 64/64 · +66.3% | 64/64 · +53.4% | 64/64 · +44.1% | 64 / 0 / 0 |
| large-factor | 63/64 · +61.2% | 64/64 · +69.8% | 61/64 · +60.2% | 60/64 · +45.1% | 59 / 2 / 3 |
| prime | 61/64 · +63.2% | 64/64 · +60.9% | 64/64 · +61.0% | 61/64 · +45.9% | 60 / 1 / 3 |
| Batch 1 | 234/240 · +51.2% | 240/240 · +62.0% | 240/240 · +63.8% | 234/240 · +43.1% | 231 / 5 / 4 |
| Batch 8 | 143/144 · +57.2% | 144/144 · +65.2% | 141/144 · +45.4% | 140/144 · +35.1% | 138 / 4 / 2 |

Each all-three ratio is the largest of the three paired median time ratios. The batch rows regroup the same cases.

## Independent accuracy checks

| Format | Checks | Maximum relative L2 | Maximum absolute RMS |
|---|---:|---:|---:|
| c128 | 196 | 7.849e-16 | 5.666e-12 |
| c64 | 196 | 2.766e-07 | 0.001898 |
| r32 | 196 | 2.727e-07 | 0.001851 |
| r64 | 196 | 7.432e-16 | 5.032e-12 |
| ic128 | 196 | 7.694e-16 | 2.684e-15 |
| ic64 | 196 | 2.795e-07 | 1.044e-06 |
| ir32 | 196 | 2.777e-07 | 7.689e-07 |
| ir64 | 196 | 7.645e-16 | 1.955e-15 |

The direct DFT uses 80 decimal digits. Larger cases use extended precision. The inverse accuracy check uses normalized results. Timing comparisons use unnormalized results.

## Standalone ties and losses

| Grid | Format | Length | Batch | Fastest reference | Extra time | Blocks won against it |
|---|---|---:|---:|---|---:|---:|
| standard | c64 | 128 | 1 | FFTW | 13.54% | 8/72 |
| standard | c64 | 240 | 1 | FFTW | 2.10% | 14/72 |
| standard | c64 | 96 | 1 | FFTW | 0.06% | 34/72 |
| validation | r32 | 261 | 8 | PocketFFT | 147.06% | 0/72 |
| validation | r64 | 261 | 8 | PocketFFT | 47.25% | 0/72 |
| validation | c128 | 188,767 | 1 | FFTW | 45.78% | 0/72 |
| validation | c128 | 45,831 | 1 | FFTW | 29.71% | 1/72 |
| validation | r64 | 112,500 | 1 | FFTW | 6.74% | 31/72 |
| validation | c128 | 259,200 | 1 | FFTW | 5.23% | 27/72 |
| validation | c128 | 50,599 | 1 | FFTW | 3.04% | 29/72 |
| validation | c128 | 653 | 8 | PocketFFT | 2.63% | 12/72 |
| validation | c128 | 896 | 1 | FFTW | 2.43% | 13/72 |
| validation | c128 | 93,979 | 1 | FFTW | 1.94% | 26/72 |
| validation | c128 | 896 | 8 | FFTW | 0.59% | 34/72 |
| validation | c64 | 261 | 8 | PocketFFT | 0.46% | 28/72 |
| standard | ic64 | 128 | 1 | FFTW | 9.07% | 6/72 |
| standard | ic64 | 96 | 1 | FFTW | 8.46% | 9/72 |
| validation | ir32 | 261 | 8 | PocketFFT | 142.69% | 0/72 |
| validation | ic128 | 188,767 | 1 | FFTW | 74.07% | 0/72 |
| validation | ir64 | 261 | 8 | PocketFFT | 50.11% | 0/72 |
| validation | ic128 | 45,831 | 1 | FFTW | 34.97% | 3/72 |
| validation | ic128 | 50,599 | 1 | FFTW | 8.46% | 18/72 |
| validation | ic128 | 93,979 | 1 | FFTW | 7.51% | 26/72 |
| validation | ic128 | 896 | 8 | FFTW | 2.47% | 12/72 |
| validation | ic128 | 896 | 1 | FFTW | 1.26% | 13/72 |
| validation | ic64 | 261 | 8 | PocketFFT | 0.65% | 30/72 |
| validation | ir64 | 259,200 | 1 | FFTW | 0.44% | 34/72 |

The fastest reference has the largest paired median time ratio in that case. A tie counts as a missed win.

## Host ties and losses

| Project | Grid | Workload | Extra time |
|---|---|---|---:|
| SciPy | standard | host=scipy, task=stft-2048, shape=131072, dtype=float32 | 46.80% |
| LAMMPS | standard | ranks=2, grid=64, steps=20 | 10.42% |
| OpenCV | standard | precision=f64, format=real-ccs, axes=2d, height=1024, width=1024 | 7.44% |
| SciPy | validation | host=scipy, task=rfft, shape=32x261, dtype=float32 | 38.24% |
| SciPy | validation | host=scipy, task=circular-conv, shape=32x261, dtype=float32 | 34.88% |
| SciPy | validation | host=scipy, task=welch, shape=32x261, dtype=float32 | 11.89% |
| Blender ocean | validation | task=c2r, n=896 | 7.01% |
| Blender ocean | validation | task=height, n=576 | 2.23% |

Time saved is one minus the geometric mean of the paired ratios within each cell. Planning and allocation boundaries depend on the host. See the [measurement notes](README.md) for scope and limitations.
