"""Validate and time installed hosts sequentially, including opt-in held-out sizes."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HOSTS = [
    "scipy",
    "torch",
    "ffmpeg",
    "gnuradio",
    "lammps",
    "opencv",
    "juce",
    "flint",
    "audacity",
    "blender",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--paths",
        type=Path,
        help="JSON paths relative to the manifest, ordered stock then candidate",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=HOSTS, default=HOSTS)
    p.add_argument(
        "--holdout",
        type=Path,
        help="Also run the independently sampled sizes below 1024",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Use fewer paired samples, for checking the setup only",
    )
    args = p.parse_args()
    programs = {}
    if args.paths:
        for key, files in json.loads(args.paths.read_text()).items():
            programs[key] = [
                str((args.paths.resolve().parent / f).resolve()) for f in files
            ]
    selected = set(args.only)
    if len(args.only) != len(selected):
        p.error("duplicate host name")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("choose a new or empty output directory to avoid stale results")
    required = selected - {"scipy", "torch"}
    if "ffmpeg" in selected:
        required.add("avutil")
    for host in required:
        if len(programs.get(host, [])) != (1 if host == "flint" else 2):
            p.error(f"missing paths for {host} (see paths.example.json)")
        for filename in programs[host]:
            if not Path(filename).is_file():
                p.error(f"file not found: {filename}")
    manifest = []
    if args.holdout:
        with args.holdout.open() as f:
            manifest = [
                int(row["n"]) for row in csv.DictReader(f) if int(row["n"]) < 1024
            ]
        if not manifest or min(manifest) < 2 or len(set(manifest)) != len(manifest):
            p.error("expected unique validation lengths between 2 and 1023 inclusive")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("WTFFT_LENGTHS", None)
    env.pop("WTFFT_DUMP", None)
    failures = []

    def run(label, cmd, extra_lengths=()):
        folder = out / label
        print(f"Running {folder}", flush=True)
        current = env.copy()
        if extra_lengths:
            current["WTFFT_LENGTHS"] = ",".join(map(str, extra_lengths))
        proc = subprocess.run([str(v) for v in cmd], capture_output=True, env=current)
        if proc.stderr:
            print(proc.stderr.decode(errors="replace").strip(), file=sys.stderr)
            folder.with_suffix(".log").write_bytes(proc.stderr)
        if proc.returncode or not proc.stdout.strip():
            failures.append(str(folder))
            print(f"Failed with status {proc.returncode}", file=sys.stderr)
            return
        folder.write_bytes(proc.stdout)

    for validation in [False, True] if manifest else [False]:
        out = args.output / ("validation" if validation else "standard")
        out.mkdir(parents=True, exist_ok=True)
        lengths = manifest if validation else []
        heldout = ["--holdout", args.holdout] if validation else []
        py = sys.executable
        for host in args.only:
            if host in ("scipy", "torch"):
                run(
                    host + ".csv",
                    [
                        py,
                        HERE.parent / "benchmarks/python_workloads.py",
                        "--host",
                        host,
                        "--blocks",
                        2 if args.smoke else 24,
                        *heldout,
                    ],
                )
            elif host == "ffmpeg":
                if not validation:
                    for side, lib in zip(("stock", "candidate"), programs["avutil"]):
                        run(
                            f"avtx-{side}.txt",
                            [
                                py,
                                HERE / "ffmpeg/check_tx.py",
                                lib,
                                *(["--holdout", args.holdout] if args.holdout else []),
                                *(["--report-unsupported"] if side == "stock" else []),
                            ],
                        )
                run(
                    "ffmpeg.csv",
                    [
                        py,
                        HERE / "ffmpeg/compare.py",
                        *programs[host],
                        "--pairs",
                        2 if args.smoke else 12,
                        "--seconds",
                        2 if args.smoke else 60,
                        *(["--rate", 44100, "--impulse", 7919] if validation else []),
                    ],
                )
            elif host == "lammps":
                grids = [45, 60, 75] if validation else [32, 64, 96]
                for ranks in (1, 2):
                    run(
                        f"lammps-{ranks}.csv",
                        [
                            py,
                            HERE / "lammps/compare.py",
                            *programs[host],
                            "--grids",
                            *(grids if ranks == 1 else [grids[1]]),
                            "--ranks",
                            ranks,
                            "--pairs",
                            2 if args.smoke else 6,
                            "--steps",
                            2 if args.smoke else 20,
                        ],
                    )
            elif host == "flint":
                run("flint.csv", [*programs[host], *lengths])
            elif validation and host in ("juce", "audacity"):
                # These host APIs address power-of-two transforms only.
                continue
            else:
                run(
                    host + ".csv",
                    [
                        py,
                        HERE / "compare_probes.py",
                        *programs[host],
                        "--pairs",
                        1 if args.smoke else 4,
                    ],
                    extra_lengths=lengths,
                )
    if failures:
        raise SystemExit("Failed comparisons: " + ", ".join(failures))


if __name__ == "__main__":
    main()
