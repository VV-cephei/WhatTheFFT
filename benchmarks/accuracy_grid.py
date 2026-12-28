"""Shared case order for the independent numerical checks and their audit."""


def cases(lengths, inverse=False, max_power=22):
    sizes = {1 << m for m in range(4, max_power + 1)}
    sizes.update(
        [
            97,
            143,
            243,
            315,
            480,
            625,
            960,
            1000,
            1200,
            1536,
            2048,
            3003,
            3072,
            4093,
            4800,
            11025,
            44100,
            48000,
            96000,
            1000000,
        ]
    )
    sizes.update(lengths)
    for kind in ["r32", "r64", "c64", "c128"]:
        if inverse:
            kind = "i" + kind
        for n in [5, 11, 16, 29, 32, 45, 64, 77, 97, 143]:
            for pattern in ("random", "cancellation"):
                yield n, kind, True, pattern
        for n in sorted(sizes):
            yield n, kind, False, "random"
            if n <= 65536:
                yield n, kind, False, "cancellation"
