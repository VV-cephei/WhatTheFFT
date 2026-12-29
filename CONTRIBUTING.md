# Contributing

This project accepts contributions under [0BSD](LICENSE). Keep the core independent of third-party FFT libraries. Link optional reference libraries only from tests or benchmarks.

## Reproduce the checks

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWTFFT_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python -m pip install ".[test]"
python -m pytest -q
python tests/check_abi.py build/libwhatthefft.so --max-power 22
```

The final command uses the Linux shared library path. Adjust the extension on other platforms. To test dispatch independently, repeat the native build in a different directory with `-DWTFFT_AVX2=OFF`. Add `-DWTFFT_SIMD128=OFF` to test the scalar fallback.

For an optimization, give the CPU, compiler, flags, thread count, precision, direction, shape, batch size and plan reuse policy. Report the entire sweep, including slowdowns. Add a numerical check against an independent implementation. An integration should exercise a real host workload and state unsupported cases and fallback behavior.

Use `--full` with `tests/check_abi.py` for the dense size, mixed-radix and layout checks. See the [host integration guide](integrations) and [benchmark protocol](benchmarks) for application testing. Document all results that affected the dispatch policy. Keep validation sizes disjoint from sizes used to select a new optimization.

The [0BSD license](LICENSE) covers contributions to WhatTheFFT. Source context in integration patches remains subject to the corresponding upstream terms.
