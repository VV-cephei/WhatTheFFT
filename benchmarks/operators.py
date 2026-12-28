"""Compare matched SciPy and PyTorch CPU calls with and without the adapter.

The operation, arguments, allocations and inputs are the same on both sides.
Keep plans warm and scope setup outside the timers. Verify native dispatch
before measuring, including signal routines that might bypass an FFT backend.
"""

import argparse
import csv
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import os
from random import Random
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np
import scipy
from scipy import fft, signal
import torch

from whatthefft import _core, scipy_backend
from whatthefft.torch_backend import WhatTheFFT

# Fixed before timing. Include short calls, reuse across frames, real audio
# windows, odd and prime axes, and cases that missed on the v3 test grid.
SHAPES = {
    1: [
        (1, 64),
        (16, 128),
        (32, 480),
        (8, 525),
        (1, 782),
        (8, 1201),
        (1, 4096),
        (1, 65536),
    ],
    2: [(1, 8, 8), (8, 16, 16), (1, 35, 45), (2, 48, 63), (1, 127, 193), (1, 256, 256)],
    3: [
        (1, 4, 4, 4),
        (4, 5, 7, 9),
        (1, 8, 16, 32),
        (1, 13, 15, 21),
        (1, 15, 23, 65),
        (1, 32, 32, 32),
    ],
}
TRIG_SHAPES = {
    1: [(1, 16), (1, 255), (8, 480), (1, 4096)],
    2: [(1, 8, 8), (16, 8, 8), (1, 35, 21), (1, 64, 64)],
}
FRAMES = [
    (1, 4096, 127, 127, 32),
    (4, 16000, 525, 400, 160),
    (1, 48000, 1024, 1024, 256),
    (2, 44100, 1201, 960, 400),
]


@dataclass(frozen=True)
class Grid:
    fourier: dict
    trig: dict
    frames: list
    hankel: list
    signals: list
    seed: int = None


STANDARD = Grid(
    SHAPES,
    TRIG_SHAPES,
    FRAMES,
    [(1, 64), (8, 257), (8, 1024), (1, 8192)],
    [(1, 512), (8, 4096), (1, 44100), (1, 65536)],
)


def sampled(seed):
    """An independent draw with the same operation counts and different shapes."""
    choose = Random(seed).choice
    # Prime axes, two large factors, odd and even mixed radices, powers
    # of two. Keep small batches as well as single-transform latencies.
    small = [5, 6, 7, 8, 10, 11, 12]
    odd = [5, 7, 9, 11, 13, 15]
    medium = [16, 18, 20, 24, 27, 28, 33, 35]
    primes = [17, 19, 23, 29, 31]
    large = [89, 97, 101, 103, 107, 109, 113]
    shapes = {
        1: [
            (1, choose([32, 48, 60, 72, 96])),
            (choose([4, 8, 12]), choose([80, 112, 160, 192, 224])),
            (choose([8, 16, 24]), choose([300, 360, 420, 504, 600])),
            (choose([3, 5, 9]), choose([315, 385, 495, 693, 735])),
            (1, choose(primes) * choose([37, 41, 43, 47])),
            (choose([2, 4, 6]), choose([769, 911, 997, 1009, 1237, 1451])),
            (1, choose([1024, 2048, 8192, 16384])),
            (1, choose([32768, 44100, 59049, 76800, 131072])),
        ],
        2: [
            (1, choose(odd), choose(small)),
            (choose([2, 4, 6]), choose(medium), choose(odd)),
            (1, choose(primes), choose(medium)),
            (choose([2, 3]), choose([36, 40, 42, 55]), choose([48, 54, 56, 60, 75])),
            (1, choose(large), choose([131, 151, 163, 181, 199])),
            (1, choose([128, 160, 192, 240, 320]), choose([128, 216, 256, 288])),
        ],
        3: [
            (1, choose([3, 5]), choose(small), choose(odd)),
            (choose([2, 3, 5]), choose(small), choose(odd), choose(odd)),
            (1, choose([4, 6, 10]), choose(medium), choose([16, 32, 48])),
            (1, choose(odd), choose([11, 13, 17]), choose([18, 20, 27])),
            (1, choose(primes), choose(medium), choose([27, 45, 49, 60])),
            (1, choose([24, 30, 35, 36]), choose(medium), choose([36, 40, 48])),
        ],
    }
    trig = {
        1: [
            (1, choose(odd)),
            (1, choose([143, 189, 225, 247, 301])),
            (choose([3, 5, 8]), choose([320, 384, 420, 504, 625])),
            (1, choose([1536, 2048, 3125, 5000, 8192])),
        ],
        2: [
            (1, choose(odd), choose(small)),
            (choose([4, 8, 12]), choose(small), choose(odd)),
            (1, choose(primes), choose(medium)),
            (1, choose([40, 54, 60, 72]), choose([45, 63, 81])),
        ],
    }
    frames = []
    for batch, samples, lengths, window in [
        (1, [3200, 5000, 8192], [97, 113, 128, 145], None),
        (3, [12000, 22050, 24000], [400, 441, 480, 512], 360),
        (1, [32000, 40000, 64000], [768, 945, 1000, 1536], None),
        (2, [36000, 48000, 88200], [997, 1155, 1237, 1440], 880),
    ]:
        n = choose(lengths)
        win = window or n
        frames.append((batch, choose(samples), n, win, win // choose([3, 4, 5])))
    hankel = [
        (1, choose([32, 48, 96])),
        (4, choose([197, 251, 307])),
        (6, choose([875, 1000, 1296])),
        (1, choose([4096, 6250, 12288])),
    ]
    signals = [
        (1, choose([384, 480, 625, 768])),
        (4, choose([2048, 3375, 4608, 5000])),
        (1, choose([22050, 32000, 48000])),
        (1, choose([59049, 72000, 96000])),
    ]
    return Grid(shapes, trig, frames, hankel, signals, seed)


COLUMNS = (
    "host",
    "family",
    "op",
    "precision",
    "batch",
    "shape",
    "parameter",
    "native_calls",
    "repetitions",
    "blocks",
    "stock_us",
    "adapter_us",
    "ratio",
    "faster_blocks",
    "relative_l2",
)


@dataclass
class Case:
    host: str
    family: str
    op: str
    precision: int
    shape: tuple
    parameter: str
    run: object


def as_input(a, host):
    return torch.from_numpy(a) if host == "torch" else a


def fourier(host, dtype, rng, grid):
    module = fft if host == "scipy" else torch.fft
    double = dtype is np.float64
    for rank, shapes in grid.fourier.items():
        suffix = {1: "", 2: "2", 3: "n"}[rank]
        for shape in shapes:
            x = rng.standard_normal(shape).astype(dtype)
            z = x + 1j * rng.standard_normal(shape).astype(dtype)
            compact = fft.rfftn(x, axes=tuple(range(1, rank + 1)), norm="ortho")
            for family, names, values in [
                ("Complex FFT", ("fft", "ifft"), (z, z)),
                ("Real FFT", ("rfft", "irfft"), (x, compact)),
                ("Hermitian FFT", ("hfft", "ihfft"), (compact, x)),
            ]:
                for base, a in zip(names, values):
                    op = base + suffix
                    size = shape[-1] if rank == 1 else shape[1:]
                    fn = getattr(module, op)
                    if grid.seed is None:
                        norm = "backward"
                        run = partial(fn, as_input(a, host), size)
                    else:
                        # Exercise named axes and normalization, using the
                        # same call on both sides of the paired measurement.
                        norm = "ortho" if rank != 2 else "forward"
                        keywords = dict(norm=norm)
                        keywords["n" if rank == 1 else "s"] = size
                        axes = (
                            "dim"
                            if host == "torch"
                            else ("axis" if rank == 1 else "axes")
                        )
                        keywords[axes] = -1 if rank == 1 else tuple(range(1, rank + 1))
                        run = partial(fn, as_input(a, host), **keywords)
                    yield Case(host, family, op, 64 if double else 32, shape, norm, run)


def special(dtype, rng, grid):
    precision = 8 * np.dtype(dtype).itemsize
    for rank, shapes in grid.trig.items():
        for shape in shapes:
            x = rng.standard_normal(shape).astype(dtype)
            for base in ("dct", "idct", "dst", "idst"):
                op = base + ("n" if rank == 2 else "")
                for kind in range(1, 5):
                    kwargs = {"axes": (-2, -1)} if rank == 2 else {}
                    run = partial(
                        getattr(fft, op), x, type=kind, norm="ortho", **kwargs
                    )
                    yield Case(
                        "scipy", base[-3:].upper(), op, precision, shape, str(kind), run
                    )
    for shape in grid.hankel:
        x = rng.standard_normal(shape).astype(dtype)
        dln = 8 / shape[-1]
        offset = fft.fhtoffset(dln, 0.5)
        for op in ("fht", "ifht"):
            run = partial(getattr(fft, op), x, dln, 0.5, offset=offset)
            yield Case("scipy", "Hankel", op, precision, shape, "mu=0.5", run)


def audio(host, dtype, rng, grid):
    precision = 8 * np.dtype(dtype).itemsize
    for batch, size, n, win, hop in grid.frames:
        x = as_input(rng.standard_normal((batch, size)).astype(dtype), host)
        label = f"nfft={n} win={win} hop={hop}"
        if host == "torch":
            kwargs = dict(
                n_fft=n,
                win_length=win,
                hop_length=hop,
                window=torch.hann_window(win, dtype=x.dtype),
            )
            forward = partial(torch.stft, x, return_complex=True, **kwargs)
            inverse = partial(torch.istft, forward(), length=size, **kwargs)
        else:
            kwargs = dict(nfft=n, nperseg=win, noverlap=win - hop)
            forward = partial(signal.stft, x, **kwargs)
            inverse = partial(signal.istft, forward()[-1], **kwargs)
            for op, run in [
                ("welch", partial(signal.welch, x, **kwargs)),
                ("csd", partial(signal.csd, x, x[..., ::-1], **kwargs)),
                ("spectrogram", partial(signal.spectrogram, x, **kwargs)),
                ("periodogram", partial(signal.periodogram, x, nfft=n)),
            ]:
                yield Case(
                    host,
                    "Spectral estimates",
                    op,
                    precision,
                    (batch, size),
                    label if op != "periodogram" else f"nfft={n}",
                    run,
                )
        yield Case(host, "STFT", "stft", precision, (batch, size), label, forward)
        yield Case(host, "STFT", "istft", precision, (batch, size), label, inverse)


def signals(dtype, rng, grid):
    for shape in grid.signals:
        x = rng.standard_normal(shape).astype(dtype)
        h = x[0, : min(241, shape[-1] // 4)].copy()
        for op, run in [
            (
                "fftconvolve",
                partial(signal.fftconvolve, x, h[None, :], mode="same", axes=-1),
            ),
            (
                "oaconvolve",
                partial(signal.oaconvolve, x, h[None, :], mode="same", axes=-1),
            ),
            (
                "correlate",
                partial(signal.correlate, x, h[None, :], mode="same", method="fft"),
            ),
            ("resample", partial(signal.resample, x, shape[-1] * 3 // 4, axis=-1)),
            ("hilbert", partial(signal.hilbert, x)),
        ]:
            yield Case(
                "scipy",
                "Signal processing",
                op,
                8 * np.dtype(dtype).itemsize,
                shape,
                "",
                run,
            )


def cases(seed=None):
    grid = STANDARD if seed is None else sampled(seed)
    for host in ("scipy", "torch"):
        rng = np.random.default_rng(16072 if seed is None else seed)
        for dtype in (np.float32, np.float64):
            yield from fourier(host, dtype, rng, grid)
            yield from audio(host, dtype, rng, grid)
        if host == "scipy":
            for dtype in (np.float32, np.float64):
                yield from special(dtype, rng, grid)
                yield from signals(dtype, rng, grid)


def values(result):
    if isinstance(result, tuple):
        return result
    if isinstance(result, torch.Tensor):
        return (result.resolve_conj().resolve_neg().numpy(),)
    return (result,)


def validate(case, scope):
    ref = values(case.run())
    calls = 0
    execute = _core.execute

    def count(*args):
        nonlocal calls
        calls += 1
        return execute(*args)

    # Newer builds can exchange CPU tensors directly using DLPack.
    # An unsupported layout may be rejected before any native execution.
    execute_tensor = getattr(_core, "execute_tensor", None)

    def count_tensor(*args):
        nonlocal calls
        result = execute_tensor(*args)
        if result is not NotImplemented:
            calls += 1
        return result

    try:
        _core.execute = count
        if execute_tensor is not None:
            _core.execute_tensor = count_tensor
        with scope():
            got = values(case.run())
    finally:
        _core.execute = execute
        if execute_tensor is not None:
            _core.execute_tensor = execute_tensor
    if not calls or len(ref) != len(got):
        raise ValueError(f"No native dispatch or mismatched results for {case}")
    worst = 0.0
    for x, y in zip(got, ref):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Output layout mismatch for {case}")
        norm = np.linalg.norm(y.astype(np.complex128))
        relative = np.linalg.norm(x.astype(np.complex128) - y) / max(norm, 1e-300)
        if not relative < (3e-5 if case.precision == 32 else 2e-11):
            raise ValueError(f"Relative error {relative} for {case}")
        worst = max(worst, relative)
    return calls, worst


def measure(case, blocks, block_ms, samples=None, case_number=0):
    scope = (
        partial(fft.set_backend, scipy_backend, only=True)
        if case.host == "scipy"
        else partial(WhatTheFFT, strict=True)
    )
    calls, error = validate(case, scope)
    times = [[], []]
    repeats = 1
    for block in range(-2, blocks):
        for side in (block % 2, 1 - block % 2):
            with scope() if side else nullcontext():
                start = perf_counter_ns()
                for _ in range(repeats):
                    case.run()
                t = (perf_counter_ns() - start) / repeats
            if block >= 0:
                times[side].append(t)
            elif block == -2 and side == 1:
                repeats = max(1, min(1000, round(block_ms * 1e6 / max(1, t))))
    if samples is not None:
        for i, (a, b) in enumerate(zip(*times)):
            samples.writerow((case_number, i, round(a * repeats), round(b * repeats)))
    ratios = [b / a for a, b in zip(*times)]
    return (
        case.host,
        case.family,
        case.op,
        case.precision,
        case.shape[0],
        "x".join(str(x) for x in case.shape[1:]),
        case.parameter,
        calls,
        repeats,
        blocks,
        *(f"{statistics.median(t) / 1e3:.5f}" for t in times),
        f"{statistics.median(ratios):.8f}",
        sum(r < 1 for r in ratios),
        f"{error:.6e}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        help="draw a second grid with alternate shapes, norms and keywords",
    )
    parser.add_argument(
        "--samples",
        type=argparse.FileType("w"),
        help="optional paired block totals in ns, keyed by zero-based CSV row",
    )
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--block-ms", type=float, default=2.0)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate dispatch and output without timing",
    )
    args = parser.parse_args()
    if args.blocks < 2 or args.blocks % 2 or args.block_ms <= 0:
        parser.error("use an even block count >= 2 and a positive duration")
    torch.set_num_threads(1)
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, torch {torch.__version__}",
        file=sys.stderr,
    )
    if hasattr(os, "sched_getaffinity"):
        print("CPU affinity", os.sched_getaffinity(0), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not args.check:
        writer.writerow(COLUMNS)
    samples = None
    if args.samples and not args.check:
        samples = csv.writer(args.samples, lineterminator="\n")
        samples.writerow(("case", "block", "stock_ns", "adapter_ns"))
    n = 0
    with torch.inference_mode():
        for case in cases(args.seed):
            if args.check:
                scope = (
                    partial(fft.set_backend, scipy_backend, only=True)
                    if case.host == "scipy"
                    else partial(WhatTheFFT, strict=True)
                )
                validate(case, scope)
            else:
                writer.writerow(measure(case, args.blocks, args.block_ms, samples, n))
            n += 1
            if n % 64 == 0:
                sys.stdout.flush()
    print(f"Verified {n} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
