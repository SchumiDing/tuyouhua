"""Launch the e053 course recipe on one, two, or four Hopper GPUs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_DATA = Path(
    "/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B"
)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4))
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--run-dir", type=Path)
    paths.add_argument("--verify", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--benchmark", action="store_true",
                        help="run 25 training steps, without full validation or checkpoints")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--baseline", action="store_true",
                         help="use the upstream paths adapted to the selected rank count")
    backend.add_argument("--optimized", action="store_true",
                         help="enable the data and optimizer paths tuned on a single H200")
    parser.add_argument("--overlap", choices=("none", "muon", "split", "backward", "full", "graph-split", "graph", "graph-muon",
                                                  "banks", "streams", "streams-deferred", "banks-streams",
                                                  "interleave", "banks-interleave"),
                        default="none",
                        help="overlap NorMuon updates, backward reductions, or both")
    parser.add_argument("--data-pipeline", choices=("default", "prefetch", "routed", "routed-gradients", "routed-async"),
                        default="default", help="prefetch tokens or preplan four-rank trigram exchanges")
    parser.add_argument("--engram-update", choices=("default", "fused", "fused-overlap"), default="default",
                        help="fuse owner gradient reduction and RowRMS, optionally overlapping dense updates")
    parser.add_argument("--engram-client", action="store_true",
                        help="fuse client expansion and use precomputed groups for its backward")
    parser.add_argument("--async-metrics", action="store_true",
                        help="stage loss transfers while preparing the next training step")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--profile-step", type=int,
                        help="collect a CUDA profiler trace for one training step")
    options = parser.parse_args()
    if options.steps is not None and options.steps < 1:
        parser.error("--steps must be positive")
    if options.benchmark and options.steps not in (None, 25):
        parser.error("--benchmark uses 25 steps")
    if options.profile_step is not None and not 1 <= options.profile_step <= (options.steps or 25):
        parser.error("--profile-step is outside the profiling range")

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.update(MAIN_STEPS="2520", E051_FA="3", COMPILE=str(int(not options.no_compile)))
    ranks = options.gpus or int(env.get("NPROC_PER_NODE", "4"))
    if options.overlap != "none" and ranks != 4:
        parser.error("--overlap requires four ranks")
    if options.data_pipeline in ("routed", "routed-gradients", "routed-async") and ranks != 4:
        parser.error("routed data pipelines require four ranks")
    env["E053_OVERLAP"] = options.overlap
    env["E053_DATA_PIPELINE"] = options.data_pipeline
    if options.engram_update != "default" and options.data_pipeline not in ("routed-gradients", "routed-async"):
        parser.error("fused Engram updates require routed-gradients or routed-async")
    if options.engram_client and options.data_pipeline not in ("routed", "routed-gradients", "routed-async"):
        parser.error("--engram-client requires a routed data pipeline")
    env["E053_ENGRAM_CLIENT"] = str(int(options.engram_client))
    env["E053_ENGRAM_UPDATE"] = options.engram_update
    env["E053_ASYNC_METRICS"] = str(int(options.async_metrics))
    baseline = options.baseline or (ranks > 1 and not options.optimized)
    env["E053_BASELINE"] = str(int(baseline))
    default_data = DEFAULT_DATA
    if options.verify:
        if options.steps or options.benchmark or options.profile_step:
            parser.error("--verify is only for full checkpoint replay")
        run = options.verify.resolve()
        meta = json.loads((run / "manifest.json").read_text())
        if options.gpus and options.gpus != meta["gpus"]:
            parser.error("verification requires the checkpoint's rank count")
        ranks = meta["gpus"]
        default_data = meta["data"]
        env.update(MAIN_STEPS=str(meta["main_steps"]), COMPILE=str(int(meta["compiled"])),
                   E053_BASELINE=str(int(meta.get("baseline", True))))
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        run = (options.run_dir or root / "runs" / "e053" / stamp).resolve()

    if ranks not in (1, 2, 4):
        parser.error("e053 supports one, two, or four GPUs")
    data = Path(options.data or env.get("FINEWEB_DIR") or default_data).resolve()
    if not options.benchmark and not (data / "fineweb_val_000000.bin").is_file():
        parser.error(f"course validation shard missing in {data}")
    if not options.verify and not any(data.glob("fineweb_train_*.bin")):
        parser.error(f"no training shards in {data}")
    env["DATA_PATH"] = str(data)

    if not options.verify:
        run.mkdir(parents=True, exist_ok=False)
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={ranks}", "-m", "recipes.e053.train", str(run),
        "--checks", "2400,2460,2500,2520,2560",
    ]
    if options.verify:
        cmd.append("--verify")
    if options.benchmark:
        cmd.append("--benchmark")
    elif options.steps:
        cmd.extend(("--steps", str(options.steps)))
    if options.profile_step:
        cmd.extend(("--profile-step", str(options.profile_step)))
    log_path = run / ("verify.log" if options.verify else "training.txt")
    print(f"Log: {log_path}", flush=True)
    with log_path.open("a") as out:
        result = subprocess.run(cmd, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        with log_path.open("rb") as out:
            out.seek(max(0, log_path.stat().st_size - 5000))
            print(out.read().decode(errors="replace"), file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
