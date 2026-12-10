"""Attribute CUDA kernel durations to annotated FP8 scopes by launch correlation."""
import bisect
import collections
import json
import sys
from pathlib import Path

trace_path = Path(sys.argv[1])
events = json.loads(trace_path.read_text())['traceEvents']
names = ('profile.fp8.quantize', 'profile.fp8.mm.forward', 'profile.fp8.mm.grad_input',
         'profile.fp8.mm.grad_weight', 'profile.fp8.mm.other', 'profile.output_head.chunk')
scopes = collections.defaultdict(list)
for event in events:
    if event.get('cat') == 'user_annotation' and event.get('name') in names and event.get('dur', 0) > 0:
        scopes[(event['tid'], event['name'])].append((event['ts'], event['ts'] + event['dur']))
starts = {}
for key, intervals in scopes.items():
    intervals.sort()
    starts[key] = [item[0] for item in intervals]

external_to_scopes = collections.defaultdict(set)
external_to_name = {}
for event in events:
    if event.get('cat') != 'cpu_op':
        continue
    external = event.get('args', {}).get('External id')
    if external is None:
        continue
    external_to_name[external] = event['name']
    for name in names:
        key = (event['tid'], name)
        if key not in scopes:
            continue
        index = bisect.bisect_right(starts[key], event['ts']) - 1
        if index >= 0 and event['ts'] < scopes[key][index][1]:
            external_to_scopes[external].add(name)

totals = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
for event in events:
    if event.get('cat') not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
        continue
    external = event.get('args', {}).get('External id')
    op = external_to_name.get(external, '<unmatched>')
    for name in external_to_scopes.get(external, ()):
        key = (op, event.get('name', ''))
        totals[name][key][0] += 1
        totals[name][key][1] += event.get('dur', 0)

result = {}
for name in names:
    rows = [{'cpu_operator': op, 'kernel': kernel, 'count': count, 'duration_ms': duration / 1000}
            for (op, kernel), (count, duration) in totals[name].items()]
    rows.sort(key=lambda row: row['duration_ms'], reverse=True)
    result[name] = {'kernel_sum_ms': sum(row['duration_ms'] for row in rows), 'kernels': rows}
    print(name, 'kernel_sum_ms=', round(result[name]['kernel_sum_ms'], 2))
    for row in rows[:12]:
        print(' ', round(row['duration_ms'], 2), 'ms', row['count'], row['cpu_operator'], row['kernel'][:100])
print('Scopes can nest and GPU kernels can overlap; sums are not additive wall-clock time.')
(trace_path.parent / 'attribution.json').write_text(json.dumps(result, indent=2) + '\n')
