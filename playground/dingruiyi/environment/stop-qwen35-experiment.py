"""Stop only our current Qwen3.5 mHC FP8 run and its automatic retry supervisor."""
import datetime
import json
import os
import signal
from pathlib import Path

root = Path('/inspire/hdd/project/convex-and-nonlinear-optimization/260108540212/pretrain')
bench = Path((root / 'benchmarks/latest-model-benchmark.txt').read_text().strip())
processes = {}
for item in Path('/proc').iterdir():
    if not item.name.isdigit():
        continue
    try:
        argv = [v.decode() for v in (item / 'cmdline').read_bytes().split(b'\0') if v]
        status = (item / 'status').read_text().splitlines()
        parent = int(next(line.split()[1] for line in status if line.startswith('PPid:')))
        processes[int(item.name)] = (parent, argv)
    except (OSError, UnicodeError, StopIteration):
        pass

def one(pids, label):
    assert len(pids) == 1, (label, pids)
    return pids[0]

supervisor = one([pid for pid, (_, argv) in processes.items() if argv == [
    'bash', str(root / 'environment/resume-model-benchmarks.sh')]], 'supervisor')
runner = one([pid for pid, (parent, argv) in processes.items() if parent == supervisor and argv == [
    'bash', str(root / 'environment/run-model-benchmarks.sh')]], 'runner')
torchrun = one([pid for pid, (parent, argv) in processes.items() if parent == runner and
                any(x.endswith('/torchrun') for x in argv) and
                str(root / 'model/qwen35_mhc.json') in argv and '--fp8' in argv and
                str(bench / 'qwen35_mhc_fp8/checkpoints') in argv], 'torchrun')
worker = one([pid for pid, (parent, argv) in processes.items() if parent == torchrun and
              str(root / 'train.py') in argv and '--fp8' in argv], 'training worker')
assert os.getpgid(worker) == worker, 'Unexpected worker process group'
assert Path(os.readlink(f'/proc/{supervisor}/fd/9')) == bench / 'supervisor.lock'
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
run = bench / 'qwen35_mhc_fp8'
(run / 'user-stopped.txt').write_text(f'User requested skipping Qwen3.5 experiments at {now}; partial log retained.\n')
status = {'stage': 'incomplete', 'reason': 'user_skipped_qwen35_mhc_fp8', 'updated_utc': now}
tmp = bench / 'supervisor-status.json.tmp'
tmp.write_text(json.dumps(status, indent=2) + '\n')
tmp.replace(bench / 'supervisor-status.json')
with (bench / 'benchmark.log').open('a') as log:
    log.write('qwen35_mhc_fp8 stopped at user request; automatic retries cancelled\n')
for pid in (supervisor, runner, torchrun):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
try:
    os.killpg(worker, signal.SIGTERM)
except ProcessLookupError:
    pass
print('stopped supervisor, runner, Qwen3.5 mHC FP8 torchrun and its worker group:',
      supervisor, runner, torchrun, worker, flush=True)
