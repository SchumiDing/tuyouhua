"""Record per-rank stage timings without synchronizing the measured steps."""

import json
import time

import torch


class Timing:
    def __init__(self):
        self.steps = []
        self.anchor_host_ns = time.monotonic_ns()
        self.anchor = torch.cuda.Event(enable_timing=True)
        self.anchor.record()

    def start(self, step):
        self.stages = {}
        self.steps.append((step, self.stages))
        self.mark("step_enter")

    def mark(self, label):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.stages[label] = (time.monotonic_ns(), event)

    def save(self, path):
        torch.cuda.synchronize()
        rows = [{ "step": step, "marks": {
            label: {"host_ns": host_ns, "gpu_ms": self.anchor.elapsed_time(event)}
            for label, (host_ns, event) in stages.items()
        }} for step, stages in self.steps]
        path.write_text(json.dumps({"anchor_host_ns": self.anchor_host_ns, "steps": rows}, indent=2))
