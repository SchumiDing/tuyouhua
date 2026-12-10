"""Reclaim acknowledged snapshots from an existing e053 paired run."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def checkpoints(root, through_step):
    paths = []
    for path in (root / "checkpoints").glob("step-*"):
        suffix = path.name.removeprefix("step-")
        if (suffix.isdecimal() and int(suffix) <= through_step
                and path.is_dir() and not path.is_symlink() and (path / "step.json").is_file()):
            paths.append((int(suffix), path))
    return [p for _, p in sorted(paths)]


def prune_validated(root, through_step, keep=0, legacy_keep=0):
    validated = checkpoints(root, through_step)
    expired = validated[:max(0, len(validated) - keep)]
    if legacy_keep:
        # Work on the newest acknowledged paths, disjoint from the active
        # validator's oldest-first retention window.
        expired = expired[-max(1, legacy_keep - 2):]
    for path in reversed(expired):
        renamed = path.with_name(f".pruning-{path.name}")
        try:
            path.rename(renamed)
        except FileNotFoundError:
            continue
        bytes_reclaimed = sum(f.stat().st_size for f in renamed.iterdir() if f.is_file())
        shutil.rmtree(renamed)
        print(f"removed {path.name} after ack {through_step}, {bytes_reclaimed} bytes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--legacy-keep", type=int, default=10,
                   help="old validator retention still active in this run")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    if not (root / "trainer.json").is_file():
        p.error("paired training receipt missing")
    with (root / "checkpoint-cleanup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            feedback = read_json(root / "feedback.json")
            if feedback:
                prune_validated(root, feedback["step"], legacy_keep=args.legacy_keep)
            if (args.once or (root / "train.done.json").exists()
                    or (root / "train.failed").exists() or (root / "validate.failed").exists()):
                return
            time.sleep(.5)


if __name__ == "__main__":
    main()
