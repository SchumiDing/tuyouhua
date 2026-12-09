import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from pretrain.base_train import cosine_lr_factor

param = torch.nn.Parameter(torch.ones(()))
optimizer = torch.optim.SGD([param], lr=1.0)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_lr_factor(step, 600))
rates = []
for _ in range(1201):
    rates.append(optimizer.param_groups[0]['lr'])
    optimizer.step()
    scheduler.step()
for step, expected in [(1, 1.0), (600, 0.1), (601, 1.0), (1200, 0.1), (1201, 1.0)]:
    assert abs(rates[step - 1] - expected) < 1e-12, (step, rates[step - 1])
print('cosine_cycle_preflight=pass cycle_steps=600 min_ratio=0.1', flush=True)
