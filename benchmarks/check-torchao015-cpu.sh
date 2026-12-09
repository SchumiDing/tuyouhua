#!/usr/bin/env bash
set -euo pipefail
source /opt/qwen-pretrain/activate.sh
export PYTHONPATH=/inspire/hdd/global_user/260108540212/pretrain/runtime/torchao015-cu128:/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python - <<'PY'
import inspect, torch, torchao
from torchao.float8 import Float8LinearConfig, convert_to_float8_training
from torchao.float8.float8_linear import matmul_with_hp_or_float8_args
libs=[p for p in torch.ops.loaded_libraries if 'torchao' in p and '_C' in p]
print('torchao',torchao.__version__,'skip_so',torchao.skip_loading_so_files,'loaded_libraries',libs,flush=True)
assert torchao.__version__.startswith('0.15.0') and not torchao.skip_loading_so_files and libs
assert 'pad_inner_dim' in inspect.signature(Float8LinearConfig).parameters
assert len(inspect.signature(matmul_with_hp_or_float8_args.forward).parameters)==5
print('torchao015_cpp_extension_and_training_api=pass',flush=True)
PY
