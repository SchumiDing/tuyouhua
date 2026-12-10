"""Submit the training task, then submit validation when its address is published."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

QZ_ROOT = "/inspire/hdd/global_user/260108540212/qzcli"
WORKSPACE = "ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6"
PROJECT = "project-0d19763a-9ba3-4e4d-91c0-0ae7266b2e3a"
TRAIN_GROUP = "lcg-79b2ad0e-a375-43f3-a0b1-b4ce79710fd7"
VAL_GROUP = "lcg-5db9d11b-52f2-4737-9267-108f1ac4596d"
IMAGE = ("docker.sii.shaipower.online/inspire-studio/"
         "qwen-pretrain-qwen35-mhc-fp8-cu128:torch291-fa3-fla061-fp8-v2-20261209")


def submit(api, pair, role, group, gpus, command):
    receipt = pair / f"{role}-job.json"
    if receipt.exists():
        return json.loads(receipt.read_text())["job_id"]
    spec = next(s for s in api.list_specs(group, WORKSPACE) if s["gpu_count"] == gpus)
    price = dict(cpu_type="", cpu_count=spec["cpu_count"], gpu_type=spec["gpu_type"],
                 gpu_count=gpus, memory_size_gib=spec["memory_size_gib"],
                 logic_compute_group_id=group, quota_id=spec["id"])
    resource = dict(cpu=spec["cpu_count"], gpu_count=gpus, mem_gi=spec["memory_size_gib"],
                    resource_spec_price=price, image=IMAGE, image_type="SOURCE_PRIVATE",
                    instance_count=1, shm_gi=64)
    reply = api.create_job(dict(name=f"e053-{role}-{pair.name}", logic_compute_group_id=group,
                                project_id=PROJECT, workspace_id=WORKSPACE, framework="pytorch",
                                command=command, task_priority=4, auto_fault_tolerance=False,
                                framework_config=[resource]))
    temp = receipt.with_suffix(".part")
    temp.write_text(json.dumps(reply, indent=2) + "\n")
    temp.replace(receipt)
    job = reply["job_id"]
    print(f"{role} {job}", flush=True)
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--target-loss", default=3.28, type=float)
    parser.add_argument("--checkpoint-every", default=1, type=int)
    parser.add_argument("--pending-checkpoints", default=2, type=int)
    parser.add_argument("--keep-checkpoints", default=0, type=int)
    parser.add_argument("--validation-timeout", default=7200, type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--validation-tokens", type=int)
    parser.add_argument("--engram-bench", action="store_true")
    parser.add_argument("--val-group", default=VAL_GROUP)
    args = parser.parse_args()
    pair = args.pair.resolve()
    pair.mkdir(parents=True, exist_ok=True)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(name, None)
    os.environ.update(NO_PROXY="*", no_proxy="*")
    sys.path.insert(0, QZ_ROOT)
    from qzcli.api import QzAPI

    api = QzAPI()
    api.ensure_authenticated()
    prefix = f"cd {shlex.quote(str(args.source.resolve()))} && export PYTHONDONTWRITEBYTECODE=1"
    train = ["bash", "recipes/e053/train_async.sh", str(pair), "--target-loss", str(args.target_loss),
             "--checkpoint-every", str(args.checkpoint_every), "--pending-checkpoints", str(args.pending_checkpoints),
             "--validation-timeout", str(args.validation_timeout)]
    if args.steps is not None:
        train.extend(("--steps", str(args.steps)))
    if args.validation_tokens is not None:
        train.extend(("--validation-tokens", str(args.validation_tokens)))
    bench = ""
    if args.engram_bench:
        command = shlex.join(["bash", "playground/dingruiyi/benchmarks/e053/engram_next.sh",
                              str(pair / "engram-benchmark")])
        bench = f" && {{ {command} || touch {shlex.quote(str(pair / 'engram-benchmark.failed'))}; }}"
    train_id = submit(api, pair, "train", TRAIN_GROUP, 4, prefix + bench + " && " + shlex.join(train))

    ready = pair / "trainer.json"
    cutoff = time.monotonic() + args.validation_timeout
    while not ready.is_file():
        failure = pair / "train.failed"
        if failure.exists():
            raise RuntimeError(failure.read_text().strip())
        detail = api.get_job_detail(train_id)
        state = str(detail.get("status", detail.get("job_status", ""))).lower()
        if state in {"failed", "stopped", "job_failed", "job_stopped", "job_fail"}:
            raise RuntimeError(f"Training job {train_id} ended with {state} before publishing its address")
        if time.monotonic() >= cutoff:
            raise TimeoutError(f"Training address not available for {train_id}")
        time.sleep(15)
    master = json.loads(ready.read_text())["master_addr"]
    validator = ["bash", "recipes/e053/validate_async.sh", str(pair), master,
                 "--keep-checkpoints", str(args.keep_checkpoints), "--validation-timeout", str(args.validation_timeout)]
    submit(api, pair, "validate", args.val_group, 1, prefix + " && " + shlex.join(validator))


if __name__ == "__main__":
    main()
