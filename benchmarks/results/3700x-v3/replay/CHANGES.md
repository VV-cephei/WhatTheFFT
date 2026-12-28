# Same-case benchmark changes

Each cell gives wins / cases and geometric mean time saved against the named reference in that run. A new win crosses from a time ratio of at least one to below one. A lost win crosses in the other direction. The 5% band helps identify changes close to parity.

| Reference | Earlier | Later | New wins | Lost wins | Later 5% band |
|---|---:|---:|---:|---:|---:|
| FFTW | 487/516 · +40.8% | 513/516 · +49.6% | 27 | 1 | 506 / 9 / 1 |
| MKL | 510/516 · +52.8% | 516/516 · +59.7% | 6 | 0 | 516 / 0 / 0 |
| PocketFFT | 498/516 · +61.2% | 516/516 · +66.8% | 18 | 0 | 515 / 1 / 0 |
| All three | 467/516 · +28.0% | 513/516 · +38.8% | 47 | 1 | 505 / 10 / 1 |
| SciPy | 84/84 · +44.8% | 84/84 · +48.6% | 0 | 0 | 83 / 1 / 0 |
| PyTorch CPU | 82/82 · +46.9% | 82/82 · +54.9% | 0 | 0 | 82 / 0 / 0 |
| FFmpeg | 6/6 · +18.9% | 6/6 · +18.5% | 0 | 0 | 4 / 2 / 0 |
| GNU Radio | 78/80 · +46.0% | 80/80 · +54.5% | 2 | 0 | 77 / 3 / 0 |
| LAMMPS | 7/8 · +10.2% | 7/8 · +9.8% | 1 | 1 | 4 / 4 / 0 |
| OpenCV | 189/192 · +63.6% | 192/192 · +72.7% | 3 | 0 | 192 / 0 / 0 |
| JUCE | 33/33 · +93.9% | 33/33 · +93.9% | 0 | 0 | 33 / 0 / 0 |
| FLINT d1c | 44/44 · +97.9% | 44/44 · +98.0% | 0 | 0 | 44 / 0 / 0 |
| Audacity | 22/22 · +55.0% | 22/22 · +54.9% | 0 | 0 | 22 / 0 / 0 |
| Blender ocean | 57/57 · +29.1% | 55/57 · +34.7% | 0 | 2 | 51 / 6 / 0 |
| Host workloads | 602/608 · +65.5% | 605/608 · +70.5% | 6 | 3 | 592 / 16 / 0 |

The band lists counts more than 5% faster, within 5%, and more than 5% slower. “All three” uses the worst paired ratio in each standalone case. Host workloads count cases equally, so the aggregate depends on how many operations each project contributes. The results cover the specific CPU paths tested. Timing noise and FFTW plan selection can change a win to a loss or vice versa.

## Remaining standalone losses

| Format | Length | Batch | Best paired opponent | Extra time |
|---|---:|---:|---|---:|
| c64 | 128 | 1 | FFTW | 14.1% |
| c128 | 240 | 1 | FFTW | 1.8% |
| c64 | 240 | 1 | FFTW | 0.9% |

## Remaining host losses

| Project | Workload | Extra time |
|---|---|---:|
| Blender ocean | standard · task=all-fields, n=512 | 3.0% |
| LAMMPS | standard · ranks=1, grid=32, steps=20 | 1.7% |
| Blender ocean | standard · task=height, n=480 | 0.6% |
