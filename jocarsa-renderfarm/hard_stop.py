"""Force-stop only processes belonging to this launcher data directory (Linux)."""
import os
import signal
import sys
import time
from pathlib import Path

data = os.fsencode(sys.argv[1])
base = Path(__file__).resolve().parent
uid = os.getuid()

def info(pid):
    p = Path('/proc') / str(pid)
    try:
        if p.stat().st_uid != uid:
            return None
        fields = (p / 'stat').read_text().rsplit(') ', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        return int(fields[1]), fields[19], (p / 'environ').read_bytes().split(b'\0'), (p / 'cmdline').read_bytes().split(b'\0')
    except (OSError, ValueError, IndexError):
        return None

excluded = {os.getpid()}
pid = os.getppid()
while pid > 1 and pid not in excluded:
    excluded.add(pid)
    item = info(pid)
    if not item:
        break
    pid = item[0]

def targets():
    found = {}
    for p in Path('/proc').iterdir():
        if p.name.isdigit() and int(p.name) not in excluded:
            item = info(int(p.name))
            if item:
                found[int(p.name)] = item
    roots = {pid for pid, (_, _, env, cmd) in found.items()
             if b'RENDERFARM_DATA=' + data in env and
             (b'RENDERFARM_MANAGED=1' in env or any(os.fsencode(base / name) in cmd for name in ('supervise.py','render_queue.py','app.py','record_web.py')))}
    while True:
        more = {pid for pid, item in found.items() if item[0] in roots} - roots
        if not more:
            break
        roots.update(more)
    return {pid: found[pid][1] for pid in roots}

def send(pid, stamp, sig):
    item = info(pid)
    if item and item[1] == stamp:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass

# Freeze supervisors and children before killing, preventing automatic respawns.
for _ in range(10):
    selected = targets()
    if not selected:
        print('All managed processes stopped.')
        sys.exit(0)
    for pid, stamp in selected.items():
        send(pid, stamp, signal.SIGSTOP)
    selected.update(targets())
    for pid, stamp in selected.items():
        send(pid, stamp, signal.SIGKILL)
    time.sleep(.3)
raise SystemExit('Managed processes remain alive; refusing to restart or clean.')
