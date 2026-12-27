"""Inspect, check, apply or reverse a local opt-in patch. No network operations."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TARGETS = json.loads((HERE / "targets.json").read_text())


def git(root, *args, check=True):
    return subprocess.run(
        ["git", "-C", root, *args], check=check, capture_output=True, text=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host", choices=TARGETS, nargs="?")
    p.add_argument("checkout", type=Path, nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="modify working files only")
    mode.add_argument(
        "--reverse",
        action="store_true",
        help="reverse the opt-in patch in the working tree",
    )
    mode.add_argument("--check", action="store_true", help="dry run, the default")
    p.add_argument(
        "--pinned", action="store_true", help="also require the exact tested commit"
    )
    args = p.parse_args()
    if not args.host:
        for name, target in TARGETS.items():
            print(
                f"{name:10} {target['upstream']:22} {target['branch']:8} {target['commit']}  {target['option']}"
            )
        return
    if not args.checkout:
        p.error("provide a local checkout root")
    root = args.checkout.resolve()
    if Path(git(root, "rev-parse", "--show-toplevel").stdout.strip()).resolve() != root:
        p.error("expected the root of the target checkout")
    info = TARGETS[args.host]
    revision = git(root, "rev-parse", "HEAD").stdout.strip()
    if revision != info["commit"]:
        msg = f"Tested on {info['commit']}, found {revision}."
        if args.pinned:
            p.error(msg)
        print(msg, file=sys.stderr)
    patch = HERE / args.host / "opt-in.patch"
    if not patch.is_file():
        print(
            f"No patch required. See integrations/{args.host}/README.md for {info['option']}."
        )
        return
    head = ["apply", "--whitespace=nowarn"]
    direction = ["--reverse"] if args.reverse else []
    test = git(root, *head, *direction, "--check", patch, check=False)
    if test.returncode:
        if (
            not args.reverse
            and git(root, *head, "--reverse", "--check", patch, check=False).returncode
            == 0
        ):
            print(f"{args.host} patch is already present.")
            return
        raise SystemExit(test.stderr)
    if args.apply or args.reverse:
        git(root, *head, *direction, patch)
    action = "Reversed" if args.reverse else "Applied" if args.apply else "Can apply"
    print(f"{action} {args.host} patch in {root}.")
    if not args.reverse:
        print(f"Opt-in setting {info['option']}")


if __name__ == "__main__":
    main()
