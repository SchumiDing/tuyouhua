"""Launch the e053 course recipe on one, two, or four Hopper GPUs."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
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
    parser.add_argument("--engram-timing", action="store_true",
                        help="record per-rank CUDA events without the profiler")
    parser.add_argument("--engram-early-exchange", action="store_true",
                        help="enqueue the Engram gradient exchange inside compiled backward")
    parser.add_argument("--engram-int32", action="store_true",
                        help="transfer packed CuTe routing indices as int32")
    parser.add_argument("--async-metrics", action="store_true",
                        help="stage loss transfers while preparing the next training step")
    pairing = parser.add_mutually_exclusive_group()
    pairing.add_argument("--async-validation", type=Path, metavar="PAIR_DIR")
    pairing.add_argument("--validator", type=Path, metavar="PAIR_DIR")
    parser.add_argument("--train-master-addr")
    parser.add_argument("--target-loss", type=float, default=3.28)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--pending-checkpoints", type=int, default=2)
    parser.add_argument("--keep-checkpoints", type=int, default=0)
    parser.add_argument("--validation-timeout", type=float, default=7200)
    parser.add_argument("--validation-tokens", type=int, help="optional validation prefix for smoke tests")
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

    pair = options.async_validation or options.validator
    trainer = None
    if pair:
        if options.verify or options.benchmark or options.profile_step:
            parser.error("paired training and validation use their own run directories and logs")
        if min(options.checkpoint_every, options.pending_checkpoints) < 1 or options.keep_checkpoints < 0:
            parser.error("checkpoint interval and pending count must be positive, retention can be zero")
        if not math.isfinite(options.target_loss) or not 0 < options.validation_timeout < math.inf:
            parser.error("the target loss and validation timeout must be finite")
        pair = pair.resolve()
        pair.mkdir(parents=True, exist_ok=True)
    if options.validator:
        trainer = json.loads((pair / "trainer.json").read_text())
        if options.train_master_addr != trainer["master_addr"]:
            parser.error("the supplied training master address does not match this pair")
        if options.steps is not None:
            parser.error("--steps belongs to the training task")
        if options.validation_tokens is not None and options.validation_tokens != trainer["validation_tokens"]:
            parser.error("validation prefix must match the trainer's configuration")
    elif options.train_master_addr or (options.validation_tokens is not None and not options.async_validation):
        parser.error("training master address or validation prefix requires a paired job")
    if options.validation_tokens is not None and not (
            0 < options.validation_tokens <= 10420224 and options.validation_tokens % 65536 == 0):
        parser.error("validation prefix must be a positive multiple of 65536, up to 10420224")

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
    if options.engram_early_exchange and not (
            options.overlap == "banks" and options.engram_client and options.engram_update == "fused"):
        parser.error("early Engram exchange requires banks, client fusion and main-stream owner fusion")
    if options.engram_int32 and not (options.engram_client and options.engram_update != "default"):
        parser.error("int32 routing requires both client and owner fusion")
    if options.engram_timing and options.data_pipeline not in ("routed", "routed-gradients", "routed-async"):
        parser.error("Engram timing requires a routed data pipeline")
    env["E053_ENGRAM_TIMING"] = str(int(options.engram_timing))
    env["E053_ENGRAM_EARLY"] = str(int(options.engram_early_exchange))
    env["E053_ENGRAM_INT32"] = str(int(options.engram_int32))
    env["E053_ENGRAM_CLIENT"] = str(int(options.engram_client))
    env["E053_ENGRAM_UPDATE"] = options.engram_update
    env["E053_ASYNC_METRICS"] = str(int(options.async_metrics))
    baseline = options.baseline or (ranks > 1 and not options.optimized)
    env["E053_BASELINE"] = str(int(baseline))
    default_data = Path(trainer["data"]) if trainer else DEFAULT_DATA
    if trainer:
        env.update(MAIN_STEPS=str(trainer["main_steps"]))
    rendezvous = ["--standalone"]
    if pair:
        env["E053_ASYNC_TIMEOUT"] = str(options.validation_timeout)
    if options.async_validation:
        addr = socket.gethostbyname(socket.gethostname())
        rendezvous = ["--rdzv-backend=c10d", f"--rdzv-endpoint={addr}:0",
                      f"--local-addr={addr}", "--rdzv-id=e053-train"]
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
    if trainer and data != Path(trainer["data"]):
        parser.error("the validator must use the trainer's dataset")
    if not options.verify and not options.validator and not any(data.glob("fineweb_train_*.bin")):
        parser.error(f"no training shards in {data}")
    env["DATA_PATH"] = str(data)

    if not options.verify:
        run.mkdir(parents=True, exist_ok=False)
    cmd = [
        sys.executable, "-m", "torch.distributed.run", *rendezvous,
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
    if pair:
        cmd.extend(("--pair", str(pair), "--validation-timeout", str(options.validation_timeout),
                    "--keep-checkpoints", str(options.keep_checkpoints)))
        if options.validator:
            cmd.extend(("--validator", "--validation-tokens", str(trainer["validation_tokens"])))
        else:
            cmd.extend(("--target-loss", str(options.target_loss), "--checkpoint-every", str(options.checkpoint_every),
                        "--pending-checkpoints", str(options.pending_checkpoints)))
            if options.validation_tokens is not None:
                cmd.extend(("--validation-tokens", str(options.validation_tokens)))
    log_path = run / ("verify.log" if options.verify else "validation.txt" if options.validator else "training.txt")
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
