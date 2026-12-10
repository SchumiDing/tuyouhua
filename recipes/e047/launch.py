"""Launch the e047 recipe from zhouyk123/tuyouhua (fecb0c3) on two or four local GPUs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = ('model/e047/config.yaml', 'lr_scheduler/e047.yaml', 'recipes/e047/config.yaml')
SOURCE_PATTERNS = (
    'model/__init__.py', 'model/e047/*.py', 'model/kernel/__init__.py', 'model/kernel/e047/*.py',
    'model/kernel/fp8_block128_deepgemm.py',
    'lr_scheduler/__init__.py', 'lr_scheduler/e047.py', 'recipes/__init__.py', 'recipes/e047/*.py',
    *CONFIG_FILES,
)


def load_config():
    config = {}
    for name in CONFIG_FILES:
        fields = yaml.safe_load((ROOT / name).read_text())
        duplicates = config.keys() & fields.keys()
        if duplicates:
            raise ValueError(f'Duplicate e047 configuration keys in {name}: {sorted(duplicates)}')
        config.update(fields)
    return config


def snapshot_source(source):
    for pattern in SOURCE_PATTERNS:
        for original in ROOT.glob(pattern):
            destination = source / original.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, choices=(2, 4), default=2, help='Local training processes')
    parser.add_argument('--data', type=Path, help='Directory containing the course FineWeb shards')
    parser.add_argument('--run-dir', type=Path, required=True, help='A new output directory')
    parser.add_argument('--smoke', action='store_true', help='Two training steps and one validation batch')
    parser.add_argument('--fp8-head-backend', choices=('tensorwise', 'block128'), help='Override the FP8 output head')
    args = parser.parse_args()
    cfg = load_config()
    if args.fp8_head_backend:
        cfg['fp8_head_backend'] = args.fp8_head_backend

    for key in ('micro_batch', 'validation_micro_batch'):
        global_sequences = cfg[key] * cfg['world_size']
        if global_sequences % args.gpus:
            parser.error(f'{key} cannot be split evenly over {args.gpus} GPUs')
        cfg[key] = global_sequences // args.gpus
    cfg['world_size'] = args.gpus
    data = (args.data or Path(os.environ.get('FINEWEB_DIR', ROOT / cfg['data']))).resolve()
    for name in ('fineweb_train_000001.bin', 'fineweb_val_000000.bin'):
        if not (data / name).is_file():
            parser.error(f'Missing shard: {data / name}')
    cfg['data'] = str(data)
    if args.smoke:
        cfg.update(steps=2, timing_skip=0, save_final_checkpoint=False,
                   validation_tokens=cfg['world_size'] * cfg['validation_micro_batch'] * cfg['validation_length'])

    run = args.run_dir.resolve()
    try:
        run.mkdir(parents=True)
    except FileExistsError:
        parser.error(f'Output directory already exists: {run}')
    source = run / 'source'
    snapshot_source(source)
    (run / 'checkpoints').mkdir()
    (run / 'config.resolved.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = [
        sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc-per-node={args.gpus}',
        '--module', 'recipes.e047.train', str(run),
    ]
    manifest = dict(command=command, cwd=str(source), python=sys.version, seed=cfg['seed'], smoke=args.smoke)
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    env = dict(os.environ, PYTHONUNBUFFERED='1')
    env.setdefault('OMP_NUM_THREADS', '2')
    env.setdefault('NCCL_DEBUG', 'WARN')
    if cfg.get('fp8_head_backend') == 'block128':
        env.setdefault('DG_JIT_CACHE_DIR', '/tmp/pretrain-deepgemm128')
    print(f'Run directory: {run}\nTraining log: {run / "training.txt"}', flush=True)
    with (run / 'preflight.txt').open('w') as log:
        check = [sys.executable, '-m', 'recipes.e047.check_auxiliary_head']
        if cfg.get('fp8_head_backend') == 'block128':
            check.append('--block128')
        subprocess.run(check, cwd=source, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (run / 'training.txt').open('w') as log:
        subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print((run / 'summary.json').read_text())


if __name__ == '__main__':
    main()
