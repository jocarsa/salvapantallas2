"""Restart a failed service; stop forwarding on intentional shutdown."""
import os, signal, subprocess, sys, time
stopping=False
child=None
def stop(sig, frame):
    global stopping
    stopping=True
    if child and child.poll() is None:
        child.terminate()
for sig in (signal.SIGTERM,signal.SIGINT):
    signal.signal(sig,stop)
while not stopping:
    child=subprocess.Popen([sys.executable,'-u',*sys.argv[1:]])
    if stopping:
        child.terminate()
    while child.poll() is None:
        time.sleep(.5)
    if not stopping:
        print(f'Service exited ({child.returncode}); restarting in 5 seconds',flush=True)
        for _ in range(10):
            if stopping: break
            time.sleep(.5)
