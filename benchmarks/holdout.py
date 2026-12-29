"""Draw an independent set of FFT lengths using a precommitted sampling rule."""

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

# All sizes in the development microbenchmarks and first integration probes,
# including the prime-padding experiments. Deduplicate with a set.
DEVELOPMENT = {
    240,
    243,
    251,
    256,
    257,
    277,
    300,
    313,
    315,
    337,
    375,
    384,
    389,
    431,
    441,
    450,
    480,
    509,
    512,
    521,
    571,
    600,
    617,
    625,
    640,
    673,
    720,
    729,
    768,
    769,
    800,
    829,
    900,
    960,
    1000,
    1021,
    1023,
    1024,
    1031,
    1151,
    1200,
    1210,
    1277,
    1280,
    1331,
    1423,
    1440,
    1458,
    1500,
    1517,
    1536,
    1537,
    1600,
    1901,
    1920,
    2048,
    2053,
    2112,
    2197,
    2311,
    2400,
    2496,
    2551,
    3003,
    3067,
    3072,
    4093,
    4096,
    4097,
    4463,
    4800,
    5003,
    5005,
    5641,
    6143,
    7157,
    8191,
    8192,
    8209,
    9001,
    9009,
    9600,
    10007,
    10861,
    11025,
    12281,
    14293,
    16384,
    16411,
    18341,
    20443,
    21929,
    22050,
    24571,
    32768,
    32771,
    36857,
    40961,
    43261,
    44100,
    48000,
    49139,
    65536,
    65537,
    70687,
    96000,
    98041,
    131071,
    131072,
    131101,
    135168,
    159744,
    163841,
    196613,
    262144,
    1000000,
}
FAMILIES = ("even-235", "odd-357", "even-7", "factor-11-13", "large-factor", "prime")
BANDS = (256, 1024, 4096, 16384, 65536, 262144)


def family(n):
    """Classify non-power-of-two lengths into disjoint groups."""
    r = n
    for factor in (2, 3, 5, 7, 11, 13):
        while r % factor == 0:
            r //= factor
    if r > 1:
        if r == n and all(n % d for d in range(17, math.isqrt(n) + 1, 2)):
            return "prime"
        return "large-factor"
    if n % 11 == 0 or n % 13 == 0:
        return "factor-11-13"
    if n % 2:
        return "odd-357"
    return "even-7" if n % 7 == 0 else "even-235"


def draw(seed, excluded=(), previously_timed=()):
    """Keep the grid fixed. Only revisit timed sizes in exhausted buckets."""
    skip = DEVELOPMENT.union(excluded)
    seen = set(previously_timed)
    rng = random.Random(seed)
    result = []
    for low, high in zip(BANDS, BANDS[1:]):
        groups = defaultdict(list)
        for n in range(low, high):
            if n not in skip and n & (n - 1):
                groups[family(n)].append(n)
        for label in FAMILIES:
            if len(groups[label]) < 2:
                raise ValueError(
                    f"insufficient unseen {label} lengths in [{low}, {high})"
                )
            fresh = [n for n in groups[label] if n not in seen]
            selected = rng.sample(fresh, min(2, len(fresh)))
            if len(selected) < 2:
                pool = [n for n in groups[label] if n in seen]
                selected.extend(rng.sample(pool, 2 - len(selected)))
            for n in selected:
                result.append((n, label, low, high))
    rng.shuffle(result)
    return result


def lengths(paths):
    result = set()
    for path in paths:
        with path.open() as f:
            result.update(
                int(r["n"])
                for r in csv.DictReader(line for line in f if not line.startswith("#"))
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Exclude previous measurements in a CSV with an n column. Repeat for multiple files.",
    )
    p.add_argument(
        "--prefer-unseen",
        type=Path,
        action="append",
        default=[],
        help="Avoid these lengths unless a bucket runs out. --exclude always wins.",
    )
    args = p.parse_args()
    seen = lengths(args.prefer_unseen)
    sample = draw(args.seed, lengths(args.exclude), seen)
    reused = sorted(n for n, *_ in sample if n in seen)
    if seen:
        print(f"{len(reused)} revisited development lengths {reused}", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["n", "family", "min_inclusive", "max_exclusive", "seed"])
    for row in sample:
        writer.writerow([*row, args.seed])


if __name__ == "__main__":
    main()
