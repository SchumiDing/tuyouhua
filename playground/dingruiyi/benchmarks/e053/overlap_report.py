"""Summarize same-node scaling and communication overlap from e053 traces."""
import argparse
import json
from pathlib import Path
from statistics import median


def span(event):
    return event["ts"], event["ts"] + event["dur"]


def duration(windows):
    total = 0.
    end = float("-inf")
    for first, last in sorted(windows):
        if last > end:
            total += last - max(first, end)
            end = last
    return total / 1000


def concurrent(first, second):
    return round(max(0., duration(first) + duration(second) - duration(first + second)), 6)


def analyze_trace(path):
    trace = json.loads(path.read_text())["traceEvents"]
    backward = [e for e in trace if e.get("cat") == "cpu_op" and e["name"] == "CompiledFunctionBackward"]
    kernels = [e for e in trace if e.get("cat") == "kernel"]
    runtime = [e for e in trace if e.get("cat") in ("cuda_runtime", "cuda_driver")
               and "correlation" in e.get("args", {})]

    def compute_events(scopes):
        launches = {
            e["args"]["correlation"] for e in runtime
            if any(p["tid"] == e["tid"] and p["ts"] <= e["ts"] < p["ts"] + p["dur"] for p in scopes)
        }
        return [e for e in kernels if "nccl" not in e["name"].lower()
                and e.get("args", {}).get("correlation") in launches]

    def optimizer_events(name):
        return compute_events([e for e in trace if e.get("name") == name and "dur" in e])

    scatters = [span(e) for e in kernels if "ncclDevKernel_ReduceScatter" in e["name"]]
    gathers = [span(e) for e in kernels if "ncclDevKernel_AllGather" in e["name"]]
    backward_gpu = [span(e) for e in compute_events(backward)]
    adam_events = optimizer_events("e053::adam")
    muon_events = optimizer_events("e053::normuon")
    row_events = optimizer_events("engram.row_update")
    owner_bwd = optimizer_events("_PlannedEmbeddingBackward") + optimizer_events("_OwnerRowsBackward")
    client_bwd = (optimizer_events("IndexCopyBackward0") + optimizer_events("IndexBackward0")
                  + [event for event in kernels if "kernel_cutlass__reduce_tensor" in event["name"]]
                  if row_events else [])
    adam_gpu, muon_gpu = [span(e) for e in adam_events], [span(e) for e in muon_events]
    polar = [span(e) for e in kernels if e["name"].split("(")[0] in ("XXT_kernel", "ba_plus_cAA_kernel")]
    row_exchanges = [span(e) for e in kernels if "ncclDevKernel_SendRecv" in e["name"]]
    spans = [span(e) for e in kernels]
    kernel_span_ms = (max(last for _, last in spans) - min(first for first, _ in spans)) / 1000 if spans else 0
    return {
        "row_exchange_kernel_count": len(row_exchanges),
        "engram_client_backward_ms": duration([span(e) for e in client_bwd]),
        "engram_owner_backward_ms": duration([span(e) for e in owner_bwd]),
        "engram_row_update_ms": duration([span(e) for e in row_events]),
        "engram_row_update_kernels": len(row_events),
        "engram_update_with_dense_ms": concurrent([span(e) for e in row_events], adam_gpu + muon_gpu),
        "row_exchange_ms": duration(row_exchanges),
        "engram_reverse_exchange_with_backward_ms": concurrent(sorted(row_exchanges)[-1:], backward_gpu)
        if len(row_exchanges) == 2 else 0.,
        "kernel_span_ms": kernel_span_ms,
        "kernel_idle_ms": max(0., kernel_span_ms - duration(spans)),
        "reduce_scatter_ms": duration(scatters),
        "all_gather_ms": duration(gathers),
        "scatter_with_backward_ms": concurrent(scatters, backward_gpu),
        "scatter_with_polar_kernels_ms": concurrent(scatters, polar),
        "gather_with_polar_kernels_ms": concurrent(gathers, polar),
        "compiled_backward_regions": len(backward),
        "adam_muon_compute_overlap_ms": concurrent(adam_gpu, muon_gpu),
        "gather_with_muon_updates_ms": concurrent(gathers, muon_gpu),
        "scatter_with_muon_updates_ms": concurrent(scatters, muon_gpu),
        "adam_streams": sorted({e.get("args", {}).get("stream", -1) for e in adam_events}),
        "muon_streams": sorted({e.get("args", {}).get("stream", -1) for e in muon_events}),
    }


def routing_marks(directory):
    ranks = [json.loads(p.read_text())["steps"] for p in
             sorted(directory.glob("engram-timing-rank-*.json"))]
    if not ranks:
        return None
    rows = [[step["marks"] for step in window] for window in zip(*ranks, strict=True)
            if window[0]["step"] >= 6]
    result = {}
    for label in ("step_enter", "inputs_ready", "fwd_alltoall_enter",
                  "bwd_alltoall_launch", "bwd_alltoall_return", "step_end"):
        spreads = []
        for row in rows:
            values = [rank[label]["host_ns"] for rank in row if label in rank]
            if len(values) == len(ranks):
                spreads.append((max(values) - min(values)) / 1e6)
        if spreads:
            result[f"host_{label}_spread_median_ms"] = median(spreads)
            result[f"host_{label}_spread_max_ms"] = max(spreads)
    for first, last in (
        ("fwd_alltoall_enter", "fwd_alltoall_exit"),
        ("bwd_alltoall_launch", "bwd_return"),
        ("bwd_alltoall_wait", "bwd_alltoall_waited"),
    ):
        elapsed = [rank[last]["gpu_ms"] - rank[first]["gpu_ms"]
                   for row in rows for rank in row if first in rank and last in rank]
        if elapsed:
            result[f"gpu_{first}_to_{last}_median_ms"] = median(elapsed)
    return result


def median_step(run, parity=None):
    steps = [t["seconds"] for t in run["timings"][5:]
             if t["step"] not in (12, 13) and (parity is None or t["step"] % 2 == parity)]
    return 1000 * median(steps)


def gather(root, reference_ms=None):
    result = {}
    for path in sorted(root.glob("*/benchmark.json")):
        run = json.loads(path.read_text())
        median_ms = median_step(run)
        adam_ms, muon_ms = median_step(run, parity=0), median_step(run, parity=1)
        row = dict(gpu=run["gpu"], gpus=run["gpus"], steps=run["steps"], tokens=run["train_tokens"],
                   median_ms=median_ms, adam_step_median_ms=adam_ms,
                   muon_only_step_median_ms=muon_ms, parity_balanced_ms=(adam_ms + muon_ms) / 2,
                   train_loss=run["timings"][-1]["loss"])
        traces = sorted(path.parent.glob("trace-step-12-rank-*.json"))
        row["traces"] = [analyze_trace(trace) for trace in traces]
        marks = routing_marks(path.parent)
        if marks is not None:
            row["engram_timing"] = marks
        result[path.parent.name] = row
    if "single" in result:
        reference_ms = result["single"]["median_ms"]
    if reference_ms is not None:
        for item in result.values():
            item["speedup_vs_single"] = reference_ms / item["median_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--single-run", type=Path, help="same hardware single-rank benchmark.json")
    options = parser.parse_args()
    reference_ms = median_step(json.loads(options.single_run.read_text())) if options.single_run else None
    result = gather(options.root, reference_ms)
    (options.root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, metrics in result.items():
        speedup = metrics.get("speedup_vs_single")
        scaling = f"{speedup:.3f}x" if speedup is not None else ""
        print(name, f'{metrics["median_ms"]:.3f} ms', scaling, f'loss {metrics["train_loss"]:.6f}')
        if metrics["traces"]:
            print("rank 0", metrics["traces"][0])


if __name__ == "__main__":
    main()
