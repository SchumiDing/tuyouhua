"""Summarize profile regions and unprofiled training-step times."""
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
result = {}
for name in ('fp8_native', 'bf16_native'):
    directory = root / name
    if not (directory / 'operators.json').exists():
        continue
    metadata = json.loads((directory / 'profile-metadata.json').read_text())
    steps = []
    for line in (directory / 'train.log').read_text().splitlines():
        m = re.search(r'^step=(\d+) loss=([0-9.]+).*?step_time=([0-9.]+)s', line)
        if m:
            steps.append((int(m[1]), float(m[2]), float(m[3])))
    steady = [t for step, _, t in steps if step > 1 and step != metadata['profile_step']]
    operators = json.loads((directory / 'operators.json').read_text())
    # Kineto emits both a CPU annotation and a synthetic GPU annotation with
    # the same name. The latter is a timeline span, not the summed kernel time.
    regions = {r['name']: {'count': r['count'], 'cpu_inclusive_ms': r['cpu_total_us'] / 1000,
                          'gpu_inclusive_ms': r['device_total_us'] / 1000}
               for r in operators if r['name'].startswith('profile.') and r['cpu_total_us'] > 0}
    kernels = sorted((r for r in operators if r['device_self_us'] > 0 and not r['name'].startswith('profile.')),
                     key=lambda r: r['device_self_us'], reverse=True)[:50]
    result[name] = {'steps': len(steps), 'final_loss': steps[-1][1] if steps else None,
                    'steady_median_seconds': statistics.median(steady) if steady else None,
                    'regions': regions, 'top_device_operators': kernels}
(root / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
for name, run in result.items():
    print(name, 'steps=', run['steps'], 'median_s=', run['steady_median_seconds'],
          'loss=', run['final_loss'])
    for region, values in run['regions'].items():
        print(' ', region, 'cpu_inclusive_ms=', round(values['cpu_inclusive_ms'], 2),
              'gpu_inclusive_ms=', round(values['gpu_inclusive_ms'], 2), 'count=', values['count'])
print('Nested region totals overlap; GPU kernel duration sums may also overlap.')
