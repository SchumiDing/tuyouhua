import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lr_scheduler.cosine import cosine_lr_factor

config = json.loads((Path(__file__).resolve().parents[1] / 'lr_scheduler' / 'cosine.json').read_text())
assert config['type'] == 'cosine'
cycle, minimum = config['cycle_steps'], config['min_lr_ratio']
param = torch.nn.Parameter(torch.ones(()))
optimizer = torch.optim.SGD([param], lr=1.0)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_lr_factor(step, cycle, minimum))
rates = []
for _ in range(2 * cycle + 1):
    rates.append(optimizer.param_groups[0]['lr'])
    optimizer.step()
    scheduler.step()
for step, expected in [(1, 1.0), (cycle, minimum), (cycle + 1, 1.0),
                       (2 * cycle, minimum), (2 * cycle + 1, 1.0)]:
    assert abs(rates[step - 1] - expected) < 1e-12, (step, rates[step - 1])
print(f'cosine_cycle_preflight=pass cycle_steps={cycle} min_ratio={minimum}', flush=True)
