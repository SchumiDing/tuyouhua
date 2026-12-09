import fcntl
import os
import re
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
checkpoints = root / 'checkpoints'
pid = int(sys.argv[1])
stat = Path(f'/proc/{pid}/stat')
start_time = stat.read_text().split()[21]
with (root / 'environment/retention.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        files = sorted((p for p in checkpoints.glob('step_*.pt')
                        if re.fullmatch(r'step_\d+\.pt', p.name)),
                       key=lambda p: int(p.stem[5:]))
        for p in files[:-10]:
            try:
                p.unlink()
                print(f'deleted {p.name}', flush=True)
            except FileNotFoundError:
                pass
        try:
            if stat.read_text().split()[21] != start_time:
                break
        except (FileNotFoundError, ProcessLookupError):
            break
        time.sleep(2)
