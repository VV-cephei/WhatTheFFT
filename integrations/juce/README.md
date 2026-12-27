# JUCE DSP

Read [JUCE's license](https://github.com/juce-framework/JUCE/blob/master/LICENSE.md) first. A commercial license may be necessary for proprietary use. The 0BSD license covers WhatTheFFT's own code.

Use host `juce` with a JUCE checkout in the [paired build](..). The [patch](opt-in.patch) adds a guarded include after the [FFT engine definitions](https://github.com/juce-framework/JUCE/blob/2c30378c68f3a28774cb91b27bd2321992767d96/modules/juce_dsp/frequency/juce_FFT.cpp). Configure the target that compiles the juce_dsp module as follows.

```cmake
find_package(whatthefft 0.1 CONFIG REQUIRED)
target_compile_definitions(your_target PRIVATE JUCE_DSP_USE_WHATTHEFFT=1)
target_link_libraries(your_target PRIVATE whatthefft::whatthefft)
```

Leave the macro unset to switch off the integration. The engine has priority zero, above FFTFallback and below the higher-priority platform engines. Unsupported orders or plan allocation failures allow JUCE to try its next engine. Construction prepares the four plans. Concurrent use of one instance serializes on a spin lock. Keep separate instances for independent audio workers.

The Linux probe uses the actual juce_dsp module with FFTW disabled on both sides. GCC uses native tuning, limited-range complex arithmetic and fast contraction for both module builds. Override `JUCE_FLAGS` for other compilers. The baseline is FFTFallback. Timings cover forward and normalized inverse in complex, real compact and real full-spectrum modes. JUCE addresses lengths by order, so only powers of two apply. No plugin host or hard real-time scheduling was measured.
