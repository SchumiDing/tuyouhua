import os, signal, time
from pathlib import Path
root=Path('/inspire/hdd/project/convex-and-nonlinear-optimization/260108540212/pretrain')
output=Path((root/'benchmarks/latest-model-benchmark.txt').read_text().strip())
script=str(root/'environment/run-model-benchmarks.sh')
def processes():
 for entry in Path('/proc').iterdir():
  if not entry.name.isdigit(): continue
  try: args=[x.decode(errors='replace') for x in (entry/'cmdline').read_bytes().split(b'\0') if x]
  except (OSError,PermissionError): continue
  if args: yield int(entry.name),args
runners=[pid for pid,args in processes() if len(args)==2 and args[0].endswith('bash') and args[1]==script]
assert len(runners)==1, runners
os.kill(runners[0],signal.SIGTERM)
launchers=[]
for _ in range(3):
 for pid,args in processes():
  if any(x.endswith('/torchrun') for x in args[:2]) and '--output-dir' in args:
   out=args[args.index('--output-dir')+1]
   if out.startswith(str(output)+'/') and pid not in launchers:
    os.kill(pid,signal.SIGTERM); launchers.append(pid)
 time.sleep(1)
for _ in range(50):
 active=[pid for pid,args in processes() if str(root/'train.py') in args and '--output-dir' in args and args[args.index('--output-dir')+1].startswith(str(output)+'/')]
 if not active:
  print('stopped runner',runners,'launchers',launchers,flush=True);break
 time.sleep(1)
else: raise RuntimeError(f'benchmark worker processes still alive: {active}')
