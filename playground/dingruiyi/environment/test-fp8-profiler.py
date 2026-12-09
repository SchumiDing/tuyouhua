"""Validate profiling hooks, actual FP8 GEMMs and the common loss on idle H200."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('profile_fp8_train', ROOT / 'playground/dingruiyi/environment/profile-fp8-train.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
from fp8 import enable_fp8


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(128, 128)
        self.linear = nn.Linear(128, 128, bias=False)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.linear(self.embed_tokens(input_ids)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.model = Body()
        self.lm_head = nn.Linear(128, 128, bias=False)


torch.manual_seed(42)
ids = torch.randint(0, 128, (4, 8), device='cuda')
labels = torch.randint(0, 128, (4, 8), device='cuda')
model = Model().cuda()
args = SimpleNamespace(profile_common_loss=True, fp8=False, fp8_loss_chunk_size=16)
profile.prepare_profile_model(model, args)
with torch.autocast('cuda', dtype=torch.bfloat16):
    common_loss = model(input_ids=ids, labels=labels)
    expected = F.cross_entropy(model.lm_head(model.model(ids).last_hidden_state).float().reshape(-1, 128),
                               labels.reshape(-1))
torch.testing.assert_close(common_loss, expected, rtol=1e-4, atol=1e-4)
common_loss.backward()
assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()

model = enable_fp8(Model().cuda(), loss_chunk_size=16)
args = SimpleNamespace(profile_output=sys.argv[1], profile_step=1, profile_common_loss=False, fp8=True)
profiler, cleanup = profile.start_profile(SimpleNamespace(module=model), args)
with torch.autocast('cuda', dtype=torch.bfloat16):
    loss = model(input_ids=ids, labels=labels)
loss.backward()
profile.finish_profile(profiler, cleanup, args)
assert torch.isfinite(loss) and all(p.dtype == torch.float32 for p in model.parameters())
rows = json.loads((Path(sys.argv[1]) / 'operators.json').read_text())
by_name = {row['name']: row for row in rows}
for name in ('profile.fp8.quantize', 'profile.fp8.mm.forward', 'profile.fp8.mm.grad_input',
             'profile.fp8.mm.grad_weight', 'profile.output_head.chunk', 'aten::_scaled_mm'):
    assert name in by_name and by_name[name]['count'] > 0, name
print('profiler_smoke=pass actual_fp8_scaled_mm_and_all_three_gemms=pass common_loss=pass', flush=True)
