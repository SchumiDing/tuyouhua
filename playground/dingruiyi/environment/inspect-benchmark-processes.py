"""List process ancestry for the current benchmark on the H200."""
import os
from pathlib import Path

needles = ('resume-model-benchmarks.sh', 'run-model-benchmarks.sh', 'qwen35_mhc.json',
           'run-fp8-profiling.sh', 'run-engram-test.sh', 'run-engram-benchmark.sh')
for item in Path('/proc').iterdir():
    if not item.name.isdigit() or int(item.name) == os.getpid():
        continue
    try:
        args = [x.decode() for x in (item / 'cmdline').read_bytes().split(b'\0') if x]
        if not any(needle in ' '.join(args) for needle in needles):
            continue
        status = (item / 'status').read_text().splitlines()
        ppid = next(x.split()[1] for x in status if x.startswith('PPid:'))
        pgid = os.getpgid(int(item.name))
        print('pid=', item.name, 'ppid=', ppid, 'pgid=', pgid, 'argv=', repr(args), flush=True)
    except (OSError, UnicodeError, StopIteration, ProcessLookupError):
        pass
