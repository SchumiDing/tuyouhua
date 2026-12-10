"""Summarize paired training timings and attribute GPU trace events by launch."""
import argparse
import bisect
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics


def trace_summary(path):
    events = json.loads(path.read_text())['traceEvents']
    intervals = defaultdict(list)
    for event in events:
        name = event.get('name', '')
        if event.get('cat') == 'user_annotation' and name.startswith('profile.') and event.get('dur', 0):
            intervals[(event['tid'], name)].append((event['ts'], event['ts'] + event['dur']))
    annotations = defaultdict(list)
    for (tid, name), bounds in intervals.items():
        bounds.sort()
        annotations[tid].append((name, bounds, [start for start, _ in bounds]))

    def scopes(event):
        result = set()
        ts = event['ts']
        for name, bounds, starts in annotations[event['tid']]:
            index = bisect.bisect_right(starts, ts) - 1
            if index >= 0 and ts < bounds[index][1]:
                result.add(name)
        return result

    cpu_ops, correlation = {}, {}
    for event in events:
        cat = event.get('cat')
        if cat not in ('cuda_runtime', 'cuda_driver', 'cpu_op', 'user_annotation'):
            continue
        args = event.get('args', {})
        if cat in ('cpu_op', 'user_annotation') and 'External id' in args:
            cpu_ops[args['External id']] = (event['name'], scopes(event))
        if cat in ('cuda_runtime', 'cuda_driver') and 'correlation' in args:
            correlation[args['correlation']] = scopes(event)

    regions, categories, kernel_names = Counter(), Counter(), Counter()
    total, correlated = 0., 0.
    for event in events:
        if event.get('cat') not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        args = event.get('args', {})
        op, outer = cpu_ops.get(args.get('External id'), ('', set()))
        active = correlation.get(args.get('correlation'), set()) | outer
        ms = event['dur'] / 1000
        total += ms
        if active:
            correlated += ms
        for scope in active:
            regions[scope] += ms
        name = event['name']
        kernel_names[name] += ms
        grouped = classify(active, op.lower(), name.lower())
        categories[grouped] += ms
    return {'gpu_activity_sum_ms': total, 'gpu_activity_with_scope_ms': correlated,
            'inclusive_regions_ms': dict(regions.most_common()),
            'exclusive_categories_ms': dict(categories.most_common()),
            'top_kernel_ms': dict(kernel_names.most_common(25))}


def classify(scopes, op, kernel):
    def contains(fragment):
        return any(fragment in scope for scope in scopes)

    in_head = contains('profile.fp8.head.') or contains('profile.output_head.chunk')
    phase = 'head' if in_head else 'body'
    if 'profile.data_loading_and_transfer' in scopes:
        return 'data_transfer'
    if contains('profile.optimizer.'):
        return 'optimizers'
    if 'profile.output_head.liger' in scopes:
        return 'bf16_fused_output_head'
    if 'profile.fp8.quantize' in scopes or '_quantize_vector' in kernel or '_quantize_' in kernel:
        if not in_head and not contains('profile.fp8.body.') and not contains('profile.model_body.'):
            return 'quantize_weights_outside_linear'
        if phase == 'body' and contains('profile.fp8.body.forward'):
            phase = 'body_forward' if 'profile.model_body.forward' in scopes else 'body_recompute'
        return 'quantize_' + phase
    if contains('profile.fp8.mm.'):
        direction = next(name.rsplit('.', 1)[-1] for name in scopes if name.startswith('profile.fp8.mm.'))
        return f'fp8_{phase}_gemm_{direction}'
    if any(term in op or term in kernel for term in ('softmax', 'nll_loss')):
        return 'softmax_and_cross_entropy'
    if any(term in kernel for term in ('flash', 'fmha')):
        return 'flash_attention'
    if in_head:
        return 'head_other'
    if 'profile.model_body.forward' in scopes:
        return 'body_other_forward'
    return 'other'


def run_summary(directory, step_count=5, warmup_steps=1):
    metadata = json.loads((directory / 'profile-metadata.json').read_text())
    pattern = re.compile(r'^step=(\d+) loss=(\S+).*?step_time=(\S+)s.*?gpu_peak_gib=(\S+)')
    steps = []
    for line in (directory / 'train.log').read_text().splitlines():
        if match := pattern.match(line):
            step, loss, elapsed, peak = match.groups()
            steps.append({'step': int(step), 'loss': float(loss),
                          'seconds': float(elapsed), 'peak_reserved_gib': float(peak)})
    assert [row['step'] for row in steps] == list(range(1, step_count + 1)), steps
    steady = [row['seconds'] for row in steps
              if row['step'] > warmup_steps and row['step'] != metadata['profile_step']]
    median = statistics.median(steady)
    operators = json.loads((directory / 'operators.json').read_text())
    aten = sorted((r for r in operators if r['name'].startswith('aten::') and r['cpu_total_us'] > 0),
                  key=lambda r: r['device_self_us'], reverse=True)
    operator_ms = {r['name']: r['device_self_us'] / 1000 for r in aten[:20]}
    return {'steps': steps, 'steady_step_seconds': steady, 'median_seconds': median,
            'tokens_per_second': 512 * 1024 / median, 'profile_step': metadata['profile_step'],
            'top_aten_self_ms': operator_ms, 'trace': trace_summary(directory / 'trace.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--baseline', choices=('bf16_native', 'bf16_fused_backbone'), default='bf16_native')
    parser.add_argument('--baseline-root', type=Path)
    parser.add_argument('--target-speedup', type=float, default=1.5)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--warmup-steps', type=int, default=1)
    args = parser.parse_args()
    root = args.root
    runs = ['fp8_native']
    baseline_root = args.baseline_root or root
    runs.extend(run for run in ('bf16_native', 'bf16_fused_backbone')
                if run == args.baseline or (baseline_root / run / 'profile-metadata.json').is_file())
    result = {run: run_summary((root if run == 'fp8_native' else baseline_root) / run, args.steps, args.warmup_steps)
              for run in runs}
    baseline_seconds = result[args.baseline]['median_seconds']
    result['baseline'] = args.baseline
    result['baseline_root'] = str(baseline_root)
    result['speedup'] = baseline_seconds / result['fp8_native']['median_seconds']
    result['target_speedup'] = args.target_speedup
    result['target_seconds'] = baseline_seconds / args.target_speedup
    result['target_met'] = result['fp8_native']['median_seconds'] <= result['target_seconds']
    (root / 'e2e-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"FP8 speedup: {result['speedup']:.4f}x, target {result['target_seconds']:.4f}s/step, "
          f"met={result['target_met']}")
    for run in runs:
        data = result[run]
        print(f"{run}: {data['median_seconds']:.4f}s/step, {data['tokens_per_second']:.0f} tokens/s")
        for cat, ms in data['trace']['exclusive_categories_ms'].items():
            print(f'  {cat}: {ms:.2f} ms')
