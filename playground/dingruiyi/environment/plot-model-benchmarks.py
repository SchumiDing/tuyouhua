import csv
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


root = Path(sys.argv[1])
target_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 25
pattern = re.compile(r'step=(\d+) loss=([\d.eE+-]+) elapsed=([\d.]+)s\s+step_time=([\d.]+)s.*gpu_peak_gib=([\d.]+)')
rows, summary = [], []
for run in sorted(path for path in root.iterdir() if path.is_dir()):
    log = run / 'train.log'
    if not log.exists():
        continue
    all_steps = []
    for match in pattern.finditer(log.read_text(errors='replace')):
        step, loss, elapsed, step_time, memory = match.groups()
        row = dict(run=run.name, step=int(step), loss=float(loss), elapsed_s=float(elapsed),
                   step_time_s=float(step_time), gpu_peak_gib=float(memory))
        all_steps.append(row)
    steps = [row for row in all_steps if row['step'] <= target_steps]
    rows.extend(steps)
    exit_file = run / 'exit_code.txt'
    code = int(exit_file.read_text().strip()) if exit_file.exists() else None
    steady = [item['step_time_s'] for item in steps if item['step'] > 5]
    stopped = (run / 'user-stopped-after-target.txt').exists()
    status = ('target_reached_stopped' if stopped and len(steps) == target_steps else
              'success' if code == 0 and len(steps) == target_steps else
              'running' if code is None and not stopped else 'failed')
    allocator = run / 'allocator.txt'
    summary.append(dict(run=run.name, status=status, exit_code=code, steps=len(steps),
                        recorded_steps=len(all_steps),
                        allocator=allocator.read_text().strip() if allocator.exists() else 'default',
                        final_loss=steps[-1]['loss'] if steps else None,
                        median_step_time_s=statistics.median(steady) if steady else None,
                        peak_gib=max((item['gpu_peak_gib'] for item in steps), default=None)))

with (root / 'metrics.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=['run', 'step', 'loss', 'elapsed_s', 'step_time_s', 'gpu_peak_gib'],
                            lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

colors = {'qwen3': '#1f77b4', 'qwen35': '#ff7f0e', 'qwen3_mhc': '#2ca02c', 'qwen35_mhc': '#d62728'}
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True)
for item in summary:
    run = item['run']
    points = [row for row in rows if row['run'] == run]
    if not points:
        continue
    model, precision = run.rsplit('_', 1)
    style = '-' if precision == 'bf16' else '--'
    for ax, key, plot_points in ((axes[0], 'loss', points), (axes[1], 'step_time_s', points),
                                 (axes[2], 'step_time_s', [p for p in points if p['step'] > 5])):
        ax.plot([p['step'] for p in plot_points], [p[key] for p in plot_points], linestyle=style,
                color=colors.get(model), linewidth=1.4, label=f'{model} {precision}')
axes[0].set(xlabel='Step', ylabel='Training loss', title='FineWeb next-token loss')
axes[1].set(xlabel='Step', ylabel='Seconds per step', title='All step times (includes warmup)')
axes[2].set(xlabel='Step', ylabel='Seconds per step', title='Step times after first 5 steps')
for ax in axes:
    ax.grid(alpha=0.25)
axes[0].legend(fontsize=8)
fig.suptitle('1×H200 · batch 512 · sequence 1024 · no gradient accumulation')
fig.savefig(root / 'loss-and-step-time.png', dpi=180)
fig.savefig(root / 'loss-and-step-time.pdf')
plt.close(fig)
