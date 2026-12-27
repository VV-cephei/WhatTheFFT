# Same-case benchmark changes

Each cell gives wins / cases and geometric mean time saved against the named reference in that run. A new win crosses from a time ratio of at least one to below one. A lost win crosses in the other direction. The 5% band helps identify changes close to parity.

| Reference | Earlier | Later | New wins | Lost wins | Later 5% band |
|---|---:|---:|---:|---:|---:|
| FFTW | 382/516 · +26.0% | 487/516 · +40.8% | 107 | 2 | 462 / 31 / 23 |
| MKL | 502/516 · +41.0% | 510/516 · +52.8% | 8 | 0 | 510 / 0 / 6 |
| PocketFFT | 441/516 · +51.5% | 498/516 · +61.2% | 58 | 1 | 492 / 11 / 13 |
| All three | 320/516 · +10.3% | 467/516 · +28.0% | 149 | 2 | 438 / 39 / 39 |
| SciPy | 67/84 · +22.4% | 84/84 · +44.8% | 17 | 0 | 82 / 2 / 0 |
| PyTorch CPU | 65/82 · +22.2% | 82/82 · +46.9% | 17 | 0 | 82 / 0 / 0 |
| FFmpeg | 6/6 · +16.3% | 6/6 · +18.9% | 0 | 0 | 4 / 2 / 0 |
| GNU Radio | 76/80 · +40.7% | 78/80 · +46.0% | 2 | 0 | 75 / 5 / 0 |
| LAMMPS | 6/8 · +6.5% | 7/8 · +10.2% | 1 | 0 | 5 / 3 / 0 |
| OpenCV | 181/192 · +56.9% | 189/192 · +63.6% | 8 | 0 | 188 / 2 / 2 |
| JUCE | 33/33 · +93.6% | 33/33 · +93.9% | 0 | 0 | 33 / 0 / 0 |
| FLINT d1c | 44/44 · +97.4% | 44/44 · +97.9% | 0 | 0 | 44 / 0 / 0 |
| Audacity | 22/22 · +54.4% | 22/22 · +55.0% | 0 | 0 | 22 / 0 / 0 |
| Blender ocean | 52/57 · +15.7% | 57/57 · +29.1% | 5 | 0 | 52 / 5 / 0 |
| Host workloads | 552/608 · +57.9% | 602/608 · +65.5% | 50 | 0 | 587 / 19 / 2 |

The band lists counts more than 5% faster, within 5%, and more than 5% slower. “All three” uses the worst paired ratio in each standalone case. Host workloads count cases equally, so the aggregate depends on how many operations each project contributes. The results cover the specific CPU paths tested. Timing noise and FFTW plan selection can change a win to a loss or vice versa.

## Remaining standalone losses

| Format | Length | Batch | Best paired opponent | Extra time |
|---|---:|---:|---|---:|
| r32 | 9,125 | 8 | PocketFFT | 123.2% |
| r64 | 9,125 | 8 | PocketFFT | 59.6% |
| r32 | 4,194,304 | 1 | FFTW | 59.1% |
| c64 | 4,194,304 | 1 | MKL | 53.6% |
| r32 | 16 | 1 | MKL | 43.9% |
| c128 | 1,000,000 | 1 | FFTW | 43.1% |
| c64 | 2,097,152 | 1 | MKL | 41.8% |
| r64 | 42,291 | 1 | PocketFFT | 39.4% |
| r64 | 16 | 1 | FFTW | 35.7% |
| r64 | 10,752 | 1 | FFTW | 35.1% |
| c64 | 2,835 | 8 | PocketFFT | 32.4% |
| c64 | 1,215 | 8 | PocketFFT | 31.9% |
| c128 | 6,400 | 8 | FFTW | 27.5% |
| c64 | 240 | 1 | FFTW | 24.6% |
| r64 | 420 | 1 | FFTW | 22.3% |
| r64 | 4,194,304 | 1 | FFTW | 21.9% |
| r64 | 22,500 | 1 | FFTW | 21.8% |
| c128 | 1,215 | 8 | PocketFFT | 21.2% |
| r64 | 40,500 | 1 | FFTW | 20.6% |
| r64 | 1,000,000 | 1 | FFTW | 19.6% |
| c64 | 96 | 1 | FFTW | 19.5% |
| c128 | 16 | 1 | FFTW | 19.5% |
| c128 | 2,835 | 8 | PocketFFT | 18.5% |
| r32 | 42,291 | 1 | PocketFFT | 18.5% |
| c64 | 735 | 8 | PocketFFT | 17.0% |
| r64 | 1,620 | 1 | FFTW | 16.6% |
| c64 | 675 | 8 | PocketFFT | 14.0% |
| r64 | 44,100 | 1 | FFTW | 13.0% |
| r32 | 2,097,152 | 1 | FFTW | 11.9% |
| c128 | 240 | 1 | FFTW | 11.9% |
| c128 | 96 | 1 | FFTW | 11.0% |
| c128 | 64 | 1 | FFTW | 10.0% |
| c64 | 6,125 | 8 | PocketFFT | 9.1% |
| r64 | 1,048,576 | 1 | FFTW | 8.7% |
| c64 | 7,203 | 8 | PocketFFT | 7.4% |
| c64 | 1,048,576 | 1 | MKL | 6.6% |
| r64 | 420 | 8 | FFTW | 6.4% |
| c128 | 1,536 | 1 | FFTW | 5.9% |
| c128 | 735 | 8 | PocketFFT | 5.8% |
| r64 | 1,092 | 8 | FFTW | 3.4% |
| r64 | 61,740 | 1 | FFTW | 2.9% |
| r64 | 524,288 | 1 | FFTW | 2.8% |
| c64 | 978 | 8 | PocketFFT | 2.7% |
| c128 | 86,400 | 1 | FFTW | 2.3% |
| c128 | 675 | 8 | PocketFFT | 2.0% |
| c128 | 174,139 | 1 | FFTW | 1.9% |
| r64 | 1,620 | 8 | PocketFFT | 1.5% |
| r64 | 9,125 | 1 | PocketFFT | 0.4% |
| r64 | 324 | 1 | FFTW | 0.2% |

## Remaining host losses

| Project | Workload | Extra time |
|---|---|---:|
| OpenCV | validation · precision=f32, format=real-ccs, axes=rows, height=17, width=675 | 16.6% |
| OpenCV | validation · precision=f32, format=real-full, axes=rows, height=17, width=675 | 9.5% |
| GNU Radio | standard · kind=c64, n=2048, batch=1 | 2.3% |
| GNU Radio | standard · kind=c64, n=256, batch=1 | 1.6% |
| LAMMPS | standard · ranks=1, grid=96, steps=20 | 1.2% |
| OpenCV | validation · precision=f64, format=real-ccs, axes=rows, height=17, width=675 | 0.8% |
