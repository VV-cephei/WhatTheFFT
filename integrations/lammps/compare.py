"""Compare forces, KSpace and whole integration timings of two LAMMPS builds."""

import argparse
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import numpy as np


def simulate(binary, backend, grid, ranks, steps, folder):
    cmd = ["mpiexec", "-n", str(ranks)] if ranks > 1 else []
    fixture = Path(__file__).resolve().with_name("in.pppm")
    output = folder / (backend + ".txt")
    cmd += [
        str(binary.resolve()),
        "-log",
        "none",
        "-in",
        str(fixture),
        "-var",
        "grid",
        str(grid),
        "-var",
        "steps",
        str(steps),
        "-var",
        "forces",
        output.name,
    ]
    proc = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    if proc.returncode or f"using double precision {backend}" not in proc.stdout:
        raise RuntimeError(proc.stdout + proc.stderr)
    mesh = re.search(r"grid = (\d+) (\d+) (\d+)", proc.stdout)
    if not mesh or tuple(map(int, mesh.groups())) != (grid,) * 3:
        raise RuntimeError(f"requested mesh {grid} was not used by {backend}")
    loop = float(re.search(r"Loop time of (\S+)", proc.stdout).group(1))
    kspace = float(re.search(r"Kspace\s*\|[^|]*\|\s*([\d.e+-]+)", proc.stdout).group(1))
    forces = np.loadtxt(output, skiprows=9)
    np.testing.assert_array_equal(forces[:, 0], np.arange(1, 1001))
    return np.array([loop, kspace]), forces[:, 1:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--grids", nargs="+", type=int, default=[32, 64, 96])
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()
    if min(args.pairs, args.ranks, args.steps, *args.grids) < 1:
        p.error("positive arguments required")
    bins = [args.stock, args.candidate]
    names = ["FFTW3", "WhatTheFFT"]
    print(
        "ranks,grid,steps,pairs,max_force_error,fftw_loop_s,wtfft_loop_s,fftw_kspace_s,wtfft_kspace_s,paired_loop_ratio"
    )
    with tempfile.TemporaryDirectory() as tmp:
        for grid in args.grids:
            times = [[], []]
            error = 0.0
            for j in range(args.pairs):
                forces = [None, None]
                for i in (0, 1) if j % 2 == 0 else (1, 0):
                    t, forces[i] = simulate(
                        bins[i], names[i], grid, args.ranks, args.steps, Path(tmp)
                    )
                    times[i].append(t)
                np.testing.assert_allclose(forces[0], forces[1], rtol=1e-10, atol=1e-10)
                error = max(error, float(np.max(abs(forces[0] - forces[1]))))
            ratio = statistics.median(b[0] / a[0] for a, b in zip(*times))
            med = np.median(times, axis=1)
            print(
                args.ranks,
                grid,
                args.steps,
                args.pairs,
                format(error, ".4g"),
                *med.T.flatten(),
                round(ratio, 5),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    main()
