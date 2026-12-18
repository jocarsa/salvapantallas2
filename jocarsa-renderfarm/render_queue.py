#!/usr/bin/env python3
"""Persistent FIFO queue and single Linux rendering worker."""
import argparse
import contextlib
import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from record_web import add_render_args, validate

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('RENDERFARM_DATA', str(BASE / 'data'))).expanduser().resolve()
DATABASE = DATA / 'render_queue.sqlite'
VIDEOS = DATA / 'videos'
LOGS = DATA / 'logs'
RENDERER = BASE / 'record_web.py'
POLL = 1.0
STATUSES = ('pending', 'rendering', 'completed', 'failed', 'cancelled')


@contextlib.contextmanager
def connect():
    connection = sqlite3.connect(DATABASE, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA busy_timeout=15000')
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize():
    for directory in (DATA, VIDEOS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript('''
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                duration REAL NOT NULL, fps INTEGER NOT NULL, mode TEXT NOT NULL,
                encoder TEXT NOT NULL, quality INTEGER NOT NULL, options TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', created_at REAL NOT NULL,
                queued_at REAL NOT NULL, started_at REAL, finished_at REAL,
                attempts INTEGER NOT NULL DEFAULT 0, progress REAL NOT NULL DEFAULT 0,
                frames INTEGER NOT NULL DEFAULT 0, total_frames INTEGER NOT NULL,
                capture_fps REAL NOT NULL DEFAULT 0, speed REAL NOT NULL DEFAULT 0,
                eta REAL, bytes INTEGER NOT NULL DEFAULT 0, elapsed REAL NOT NULL DEFAULT 0,
                stage TEXT NOT NULL DEFAULT 'pending', actual_encoder TEXT,
                output_file TEXT, log_file TEXT, error TEXT
            );
            CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, queued_at, id);
            CREATE TABLE IF NOT EXISTS worker (
                id INTEGER PRIMARY KEY CHECK(id=1), pid INTEGER, heartbeat REAL,
                state TEXT, job_id INTEGER
            );
        ''')


def get_job(job_id):
    with connect() as db:
        row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        return dict(row) if row else None


def add_job(args):
    url, _ = validate(args)
    # Store canonical file URIs so worker cwd changes cannot break local files.
    source = url
    options = {key: getattr(args, key) for key in ('jpeg_quality','threads','buffer','settle','chromium','no_sandbox')}
    if options['chromium']:
        options['chromium'] = str(Path(options['chromium']).expanduser().resolve())
    now = time.time()
    with connect() as db:
        cursor = db.execute('''INSERT INTO jobs(source,width,height,duration,fps,mode,encoder,quality,options,
               status,created_at,queued_at,total_frames) VALUES(?,?,?,?,?,?,?,?,?,'pending',?,?,?)''',
               (source,args.width,args.height,args.duration,args.fps,args.mode,args.encoder,args.quality,
                json.dumps(options),now,now,max(1,round(args.duration*args.fps))))
        job_id = cursor.lastrowid
    print(f'Added job #{job_id}: {source} | {args.width}x{args.height} | {args.duration:g}s at {args.fps} FPS')
    return job_id


def claim():
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT id FROM jobs WHERE status='pending' ORDER BY queued_at,id LIMIT 1").fetchone()
        if row is None:
            return None
        job_id = row['id']
        db.execute('''UPDATE jobs SET status='rendering', stage='initializing', started_at=?, finished_at=NULL,
                      attempts=attempts+1, progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,
                      actual_encoder=NULL,output_file=NULL,log_file=NULL,error=NULL WHERE id=?''', (time.time(),job_id))
        return dict(db.execute('SELECT * FROM jobs WHERE id=?',(job_id,)).fetchone())


def heartbeat(state, job_id=None):
    with connect() as db:
        db.execute('''INSERT INTO worker(id,pid,heartbeat,state,job_id) VALUES(1,?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET pid=excluded.pid,heartbeat=excluded.heartbeat,
                      state=excluded.state,job_id=excluded.job_id''', (os.getpid(),time.time(),state,job_id))


def recover():
    with connect() as db:
        return db.execute('''UPDATE jobs SET status='pending',stage='pending',started_at=NULL,finished_at=NULL,
                  progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,actual_encoder=NULL,output_file=NULL,
                  error='Recovered after worker restart' WHERE status='rendering' ''').rowcount


def sync_progress(job_id, path):
    try:
        p = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    keys = ('progress','frames','total_frames','capture_fps','speed','eta','bytes','elapsed','stage')
    if not all(k in p for k in keys):
        return None
    with connect() as db:
        db.execute('''UPDATE jobs SET progress=?,frames=?,total_frames=?,capture_fps=?,speed=?,eta=?,bytes=?,
                      elapsed=?,stage=?,actual_encoder=? WHERE id=? AND status='rendering' ''',
                   (*[p[k] for k in keys],p.get('encoder'),job_id))
    return p


def finish(job_id, status, error=None, output=None):
    with connect() as db:
        if status == 'completed':
            db.execute('''UPDATE jobs SET status='completed',stage='completed',progress=100,frames=total_frames,
                 eta=0,finished_at=?,output_file=?,bytes=?,error=NULL WHERE id=?''',
                       (time.time(),str(output),output.stat().st_size,job_id))
        elif status == 'pending':
            db.execute('''UPDATE jobs SET status='pending',stage='pending',started_at=NULL,finished_at=NULL,
                 progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,actual_encoder=NULL,
                 output_file=NULL,error=? WHERE id=?''',(error,job_id))
        else:
            db.execute('UPDATE jobs SET status=?,stage=?,finished_at=?,error=?,eta=NULL WHERE id=?',
                       (status,status,time.time(),error,job_id))


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        pass


def execute(job, lock, stopping):
    job_id = job['id']
    folder = VIDEOS / f'job_{job_id:06}' / f'attempt_{job["attempts"]:03}'
    log_path = LOGS / f'job_{job_id:06}_attempt_{job["attempts"]:03}.log'
    progress_path = folder / 'progress.json'
    process = None
    try:
        folder.mkdir(parents=True, exist_ok=False)
        with connect() as db:
            db.execute('UPDATE jobs SET log_file=? WHERE id=?',(str(log_path),job_id))
        command = [sys.executable,'-u',str(RENDERER),job['source'],str(job['width']),str(job['height']),str(job['duration']),
                   '--fps',str(job['fps']),'--mode',job['mode'],'--encoder',job['encoder'],'--quality',str(job['quality']),
                   '--output-dir',str(folder),'--progress-file',str(progress_path)]
        for key,value in json.loads(job['options']).items():
            if key == 'no_sandbox':
                if value:
                    command.append('--no-sandbox')
            elif value is not None:
                command.extend(['--'+key.replace('_','-'),str(value)])
        print(f'\nRendering #{job_id}: {job["source"]}',flush=True)
        heartbeat('rendering',job_id)
        with log_path.open('w',encoding='utf-8') as log:
            # Inherit the lock: even if the worker is killed abruptly, another worker
            # cannot claim the queue until the active renderer has terminated.
            process = subprocess.Popen(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(lock.fileno(),))
            last_summary = None
            while process.poll() is None:
                if stopping():
                    stop_process(process)
                    finish(job_id,'pending','Interrupted by worker shutdown; will rerender')
                    return
                p = sync_progress(job_id,progress_path)
                heartbeat('rendering',job_id)
                if p:
                    summary = (p['stage'],int(p['progress']))
                    if summary != last_summary:
                        print(f'\r#{job_id}: {p["stage"]} {p["progress"]:6.2f}% | {p["capture_fps"]:.1f} fps | {p["speed"]:.2f}x',end='',flush=True)
                        last_summary = summary
                time.sleep(POLL)
            result = sync_progress(job_id,progress_path)
        if process.returncode != 0:
            raise RuntimeError((result or {}).get('error') or f'Renderer exited with code {process.returncode}; see log')
        if not result or result.get('stage') != 'completed' or not result.get('output_file'):
            raise RuntimeError('Renderer did not report successful completion')
        output = Path(result['output_file']).resolve()
        if output.parent != folder.resolve() or output.suffix != '.mp4' or not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError('Completed MP4 missing or invalid path')
        finish(job_id,'completed',output=output)
        print(f'\nCompleted #{job_id}: {output}',flush=True)
    except Exception as exc:
        stop_process(process)
        finish(job_id,'failed',str(exc))
        print(f'\nFailed #{job_id}: {exc}',flush=True)


def worker(args):
    if not RENDERER.is_file():
        raise RuntimeError(f'Renderer missing: {RENDERER}')
    with (DATA/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another worker (or its renderer) is already active')
        stop = False
        def shutdown(signum,frame):
            nonlocal stop
            stop = True
        original = {sig: signal.signal(sig,shutdown) for sig in (signal.SIGTERM,signal.SIGINT)}
        try:
            n = recover()
            if n: print(f'Recovered {n} interrupted job(s)',flush=True)
            print(f'Render worker {os.getpid()} | data: {DATA}',flush=True)
            idle = False
            while not stop:
                job = claim()
                if job:
                    idle = False
                    execute(job,lock,lambda: stop)
                else:
                    heartbeat('idle')
                    if args.once:
                        break
                    if not idle:
                        print('Queue empty. Waiting for jobs...',flush=True)
                        idle = True
                    time.sleep(POLL)
        finally:
            heartbeat('offline')
            for sig,handler in original.items(): signal.signal(sig,handler)
            print('\nWorker stopped.',flush=True)


def list_jobs(args):
    with connect() as db:
        rows = db.execute('SELECT * FROM jobs WHERE (?=\'all\' OR status=?) ORDER BY queued_at,id',(args.status,args.status)).fetchall()
    print(f'{"ID":>5}  {"STATUS":<10}  {"SIZE":<11}  {"TIME":>7}  {"DONE":>7}  SOURCE')
    for j in rows:
        print(f'{j["id"]:>5}  {j["status"]:<10}  {j["width"]}x{j["height"]:<6}  {j["duration"]:>6g}s  {j["progress"]:>6.1f}%  {j["source"]}')
    print(f'{len(rows)} job(s)')


def show(args):
    j = get_job(args.id)
    if not j: raise ValueError('Job not found')
    j['options'] = json.loads(j['options'])
    print(json.dumps(j,indent=2,ensure_ascii=False))


def cancel(args):
    with connect() as db:
        n = db.execute("UPDATE jobs SET status='cancelled',stage='cancelled',finished_at=? WHERE id=? AND status='pending'",(time.time(),args.id)).rowcount
    if not n: raise ValueError('Only pending jobs can be cancelled')
    print(f'Cancelled #{args.id}')


def retry(args):
    with connect() as db:
        n = db.execute('''UPDATE jobs SET status='pending',stage='pending',queued_at=?,started_at=NULL,finished_at=NULL,
               progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,actual_encoder=NULL,output_file=NULL,
               log_file=NULL,error=NULL WHERE id=? AND status IN ('failed','cancelled')''',(time.time(),args.id)).rowcount
    if not n: raise ValueError('Only failed or cancelled jobs can be retried')
    print(f'Queued #{args.id} at the end of the queue')


def stats(args):
    with connect() as db:
        rows = {r['status']:r for r in db.execute('SELECT status,COUNT(*) n,SUM(duration) duration FROM jobs GROUP BY status')}
    for status in STATUSES:
        row = rows.get(status)
        print(f'{status:<12} {row["n"] if row else 0:>5} jobs | {row["duration"] if row else 0:.1f}s')


def show_log(args):
    j = get_job(args.id)
    if not j or not j['log_file'] or not Path(j['log_file']).is_file():
        raise ValueError('Log not available')
    if args.follow:
        try: subprocess.run(['tail','-n','60','-f',j['log_file']],check=False)
        except KeyboardInterrupt: pass
    else:
        print(Path(j['log_file']).read_text(encoding='utf-8',errors='replace'),end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    p = commands.add_parser('add',help='Submit a new rendering job'); add_render_args(p); p.set_defaults(func=add_job)
    p = commands.add_parser('worker',help='Run the permanent worker'); p.add_argument('--once',action='store_true',help='Drain queue and exit when empty'); p.set_defaults(func=worker)
    p = commands.add_parser('list'); p.add_argument('--status',choices=('all',*STATUSES),default='all'); p.set_defaults(func=list_jobs)
    for name,func in [('show',show),('cancel',cancel),('retry',retry),('log',show_log)]:
        p = commands.add_parser(name); p.add_argument('id',type=int); p.set_defaults(func=func)
        if name=='log': p.add_argument('--follow',action='store_true')
    commands.add_parser('stats').set_defaults(func=stats)
    args = parser.parse_args()
    try:
        initialize()
        args.func(args)
        return 0
    except (ValueError,RuntimeError,OSError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
