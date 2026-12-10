"""Bounded, ordered checkpoint handoff between two independent torchrun jobs."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from .checkpoint_cleanup import prune_validated


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value) + "\n")
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def step_dir(root, step):
    return root / "checkpoints" / f"step-{step:08d}"


def wait_for(root, role, check, timeout):
    expires = time.monotonic() + timeout
    while True:
        failure = root / f"{role}.failed"
        if failure.exists():
            raise RuntimeError(failure.read_text().strip())
        value = check()
        if value is not None:
            return value
        if time.monotonic() >= expires:
            raise TimeoutError(f"Timed out waiting for {role} in {root}")
        time.sleep(0.1)


def _save(path, tensor):
    temp = path.with_suffix(".part")
    torch.save(tensor, temp)
    temp.replace(path)


class AsyncCheckpoints:
    def __init__(self, root, device, interval, pending, timeout):
        self.root = root
        self.device = device
        self.rank = dist.get_rank()
        self.interval = interval
        self.pending = pending
        self.timeout = timeout
        self.stream = torch.cuda.Stream(device=device)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.writes = []
        self.last_step = 0
        self.outstanding = []
        self.signal = torch.empty((), device=device, dtype=torch.int32)

    def _feedback(self):
        return read_json(self.root / "feedback.json") or {"step": 0, "stop": False}

    def before_step(self, step):
        while self.writes and self.writes[0].done():
            self.writes.pop(0).result()
        stop = False
        if self.rank == 0:
            def admission():
                feedback = self._feedback()
                self.outstanding = [s for s in self.outstanding if s > feedback["step"]]
                if feedback["stop"] or len(self.outstanding) < self.pending:
                    return feedback
                return None

            feedback = wait_for(self.root, "validate", admission, self.timeout)
            stop = feedback["stop"]
            if stop:
                print(f'async validation stop at train step {step - 1}, '
                      f'checkpoint {feedback["step"]}, loss {feedback["val_loss"]:.9f}', flush=True)
        self.signal.fill_(int(stop))
        dist.broadcast(self.signal, src=0)
        return bool(self.signal.item())

    def save(self, step, tokens, model, shard, averaged, *, final=False):
        if step % self.interval and not final:
            return
        while len(self.writes) >= self.pending:
            self.writes.pop(0).result()
        path = step_dir(self.root, step)
        path.mkdir(parents=True, exist_ok=True)
        # Snapshot on the training stream before transferring on a side stream.
        # The next optimizer step is free to mutate the live weights.
        weights = {"rows-%d.pt" % self.rank: shard.weight.detach().clone()}
        if self.rank == 0:
            if averaged:
                named = dict(model.named_parameters())
                original = {name: named[name].data for name in averaged}
                try:
                    for name, tensor in averaged.items():
                        named[name].data = tensor.to(named[name].dtype)
                    weights["model.pt"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                finally:
                    for name, tensor in original.items():
                        named[name].data = tensor
            else:
                weights["model.pt"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.stream.wait_stream(torch.cuda.current_stream(self.device))

        def to_cpu(tensor):
            tensor.record_stream(self.stream)
            buffer = torch.empty_like(tensor, device="cpu", pin_memory=True)
            return buffer.copy_(tensor, non_blocking=True)

        with torch.cuda.stream(self.stream):
            copies = {}
            for name, value in weights.items():
                copies[name] = ({k: to_cpu(v) for k, v in value.items()}
                                if isinstance(value, dict) else to_cpu(value))
            ready = self.stream.record_event()

        def persist():
            ready.synchronize()
            for name, value in copies.items():
                _save(path / name, value)
            if self.rank == 0:
                write_json(path / "step.json", dict(step=step, train_tokens=tokens))

        self.writes.append(self.pool.submit(persist))
        self.last_step = step
        if self.rank == 0:
            self.outstanding.append(step)

    def finish(self):
        self.pool.shutdown(wait=True)
        for work in self.writes:
            work.result()
        dist.barrier()
        if self.rank == 0:
            write_json(self.root / "producer.json", {"last_step": self.last_step})
            result = wait_for(self.root, "validate", lambda: (
                reply if (reply := self._feedback())["stop"] or reply["step"] >= self.last_step else None
            ), self.timeout)
            write_json(self.root / "train.done.json", result)
        dist.barrier()


def _checkpoint(root, previous, world):
    for path in sorted((root / "checkpoints").glob("step-*")):
        meta = read_json(path / "step.json")
        if meta is None or meta["step"] <= previous:
            continue
        if (path / "model.pt").is_file() and all(
                (path / f"rows-{r}.pt").is_file() for r in range(world)):
            return path, meta
        # Never skip a partially published older checkpoint.
        return None
    done = read_json(root / "producer.json")
    return False if done and previous >= done["last_step"] else None


def _load_rows(table, path, train_world, rank):
    first = rank * table.size(0)
    end = first + table.size(0)
    per_source = table.size(0) * dist.get_world_size() // train_world
    for source in range(train_world):
        offset = source * per_source
        lo, hi = max(first, offset), min(end, offset + per_source)
        if lo < hi:
            part = torch.load(path / f"rows-{source}.pt", mmap=True, weights_only=True, map_location="cpu")
            table[lo-first:hi-first].copy_(part[lo-offset:hi-offset])


@torch.no_grad()
def validate_loop(root, trainer, model, shard, manager, schedule, evaluate, args):
    rank = dist.get_rank()
    reply = read_json(root / "feedback.json") or {"step": 0, "stop": False}
    if reply["stop"]:
        return
    previous = reply["step"]
    while True:
        payload = [wait_for(root, "train",
                            lambda: _checkpoint(root, previous, trainer["gpus"]),
                            args.validation_timeout) if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        found = payload[0]
        if found is False:
            return
        path, meta = found
        step = meta["step"]
        weights = torch.load(path / "model.pt", mmap=True, weights_only=True, map_location="cpu")
        model.load_state_dict(weights)
        _load_rows(shard.weight, path, trainer["gpus"], rank)
        for i in sorted({a for a, _ in schedule.boundaries if a < step} | {step - 1}):
            manager.advance_schedule(i)
        if step == schedule.total_steps:
            manager.advance_schedule(step)
            manager.apply_final_ws_ext()
        started = time.perf_counter()
        result = evaluate(model, shard, manager)
        if not math.isfinite(result):
            raise FloatingPointError(f"Nonfinite validation loss for checkpoint {step}: {result}")
        stop = result < trainer["target_loss"]
        if rank == 0:
            record = dict(meta, val_loss=result, stop=stop, target_loss=trainer["target_loss"],
                          val_file=trainer["val_file"], validation_tokens=trainer["validation_tokens"],
                          validation_seconds=time.perf_counter()-started, checkpoint=path.name)
            write_json(root / "feedback.json", record)
            with (root / "validations.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
            print(f"checkpoint {step} val_loss {result:.9f} target {trainer['target_loss']} stop={stop}", flush=True)
            prune_validated(root, step, keep=args.keep_checkpoints)
        if stop:
            return
        previous = step
