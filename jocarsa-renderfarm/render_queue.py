#!/usr/bin/env python3
"""Persistent FIFO queue and adaptive parallel Linux rendering scheduler."""
import argparse
import contextlib
import concurrent.futures
import math
import statistics
import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from record_web import add_render_args, validate, cpu_threads
from checkpoints import closed_segments, join_segments, probe
from resources import Sampler, launch_reason
from throughput import ThroughputController

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('RENDERFARM_DATA', str(BASE / 'data'))).expanduser().resolve()
DATABASE = DATA / 'render_queue.sqlite'
VIDEOS = DATA / 'videos'
LOGS = DATA / 'logs'
RENDERER = BASE / 'record_web.py'
POLL = 1.0
MIN_PARALLEL = 1
MAX_PARALLEL = 32
DEFAULT_PARALLEL = 4
STATUSES = ('pending', 'rendering', 'completed', 'failed', 'cancelled')


@contextlib.contextmanager
def connect():
    connection = sqlite3.connect(DATABASE, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA busy_timeout=15000')
    connection.execute('PRAGMA synchronous=FULL')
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
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY,value TEXT NOT NULL);
            INSERT OR IGNORE INTO settings(key,value) VALUES ('paused','0'),('parallel_enabled','1');
            CREATE TABLE IF NOT EXISTS telemetry (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL, payload TEXT NOT NULL);
        ''')
        # Upgrade existing databases in place. Serialize migrations.
        db.execute('BEGIN IMMEDIATE')
        existing={row['name'] for row in db.execute('PRAGMA table_info(jobs)')}
        for name,definition in {
            'delete_requested':'INTEGER NOT NULL DEFAULT 0',
            'pause_requested':'INTEGER NOT NULL DEFAULT 0',
            'checkpoint_frames':'INTEGER NOT NULL DEFAULT 0',
            'recovered_file':'TEXT',
            'recovered_seconds':'REAL NOT NULL DEFAULT 0',
        }.items():
            if name not in existing:
                db.execute(f'ALTER TABLE jobs ADD COLUMN {name} {definition}')


def get_job(job_id):
    with connect() as db:
        row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        return dict(row) if row else None


def add_job(args):
    url, _ = validate(args)
    # Store canonical file URIs so worker cwd changes cannot break local files.
    source = url
    options = {key: getattr(args, key) for key in ('jpeg_quality','threads','buffer','settle','chromium','no_sandbox','checkpoint_seconds','preview_interval','capture')}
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


def claim(active_count=0):
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute("SELECT value FROM settings WHERE key='paused'").fetchone()['value']=='1':
            return None
        settings = parallel_settings(db)
        running = db.execute("SELECT COUNT(*) FROM jobs WHERE status='rendering'").fetchone()[0]
        if max(running, active_count) >= settings['effective_max_parallel']:
            return None
        row = db.execute("SELECT id FROM jobs WHERE status='pending' AND delete_requested=0 AND pause_requested=0 ORDER BY queued_at,id LIMIT 1").fetchone()
        if row is None:
            return None
        job_id = row['id']
        db.execute('''UPDATE jobs SET status='rendering', stage='initializing', started_at=?, finished_at=NULL,
                      attempts=attempts+1, progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,
                      actual_encoder=NULL,output_file=NULL,log_file=NULL,error=NULL,checkpoint_frames=0 WHERE id=?''', (time.time(),job_id))
        return dict(db.execute('SELECT * FROM jobs WHERE id=?',(job_id,)).fetchone())


def heartbeat(state, job_id=None):
    with connect() as db:
        db.execute('''INSERT INTO worker(id,pid,heartbeat,state,job_id) VALUES(1,?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET pid=excluded.pid,heartbeat=excluded.heartbeat,
                      state=excluded.state,job_id=excluded.job_id''', (os.getpid(),time.time(),state,job_id))


def attempt_folder(job_id, attempt):
    return VIDEOS / f'job_{job_id:06}' / f'attempt_{attempt:03}'


def paused():
    with connect() as db:
        return db.execute("SELECT value FROM settings WHERE key='paused'").fetchone()['value']=='1'


def set_paused(value):
    with connect() as db:
        db.execute("UPDATE settings SET value=? WHERE key='paused'",('1' if value else '0',))


def parallel_enabled():
    with connect() as db:
        return db.execute("SELECT value FROM settings WHERE key='parallel_enabled'").fetchone()[0]=='1'


def set_parallel(value):
    with connect() as db:
        db.execute("UPDATE settings SET value=? WHERE key='parallel_enabled'",('1' if value else '0',))


def validate_parallel_limit(value):
    if type(value) is not int or not MIN_PARALLEL <= value <= MAX_PARALLEL:
        raise ValueError(f'Parallel limit must be an integer from {MIN_PARALLEL} to {MAX_PARALLEL}')
    return value


def parallel_settings(db=None):
    if db is None:
        with connect() as connection:
            return parallel_settings(connection)
    rows = dict(db.execute("SELECT key,value FROM settings WHERE key IN ('parallel_enabled','max_parallel')"))
    limit = validate_parallel_limit(int(rows.get('max_parallel', DEFAULT_PARALLEL)))
    enabled = rows.get('parallel_enabled', '1') == '1'
    return dict(parallel_enabled=enabled, max_parallel=limit,
                effective_max_parallel=limit if enabled else 1)


def seed_parallel_limit(value):
    """Startup flag supplies initial value only; live settings survive restarts."""
    validate_parallel_limit(value)
    with connect() as db:
        db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES ('max_parallel',?)", (str(value),))


def set_parallel_limit(value):
    """Apply the new limit and enable parallel mode in one transaction."""
    validate_parallel_limit(value)
    with connect() as db:
        db.execute("INSERT INTO settings(key,value) VALUES ('max_parallel',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(value),))
        db.execute("UPDATE settings SET value='1' WHERE key='parallel_enabled'")


def set_job_paused(job_id,value):
    """Hold a pending job or request a cooperative pause at a live frame boundary."""
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT status,stage,delete_requested FROM jobs WHERE id=?',(job_id,)).fetchone()
        if not row:
            raise KeyError('Job not found')
        if row['status'] not in ('pending','rendering') or row['delete_requested']:
            raise ValueError('Only pending or active jobs can be paused/resumed')
        if value and row['stage'] in ('finalizing','assembling','completed','failed'):
            raise ValueError('Job is already finishing')
        db.execute('UPDATE jobs SET pause_requested=? WHERE id=?',(int(value),job_id))


def delete_job(job_id):
    """Delete the queue record, not the on-disk files. Running jobs are stopped first."""
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT status FROM jobs WHERE id=?',(job_id,)).fetchone()
        if not row:
            raise ValueError('Job not found')
        if row['status']=='rendering':
            db.execute("UPDATE jobs SET delete_requested=1,stage='deleting' WHERE id=?",(job_id,))
            return 'stopping'
        db.execute('DELETE FROM jobs WHERE id=?',(job_id,))
        return 'deleted'


def recover_attempt(job, attempt=None):
    """Recover a finalized prefix as a separate movie, never mix different attempts."""
    attempt=job['attempts'] if attempt is None else attempt
    if attempt<1:
        return None
    folder=attempt_folder(job['id'],attempt)
    if not folder.is_dir():
        return None
    target=folder/'recovered.mp4'
    with (folder/'recovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if target.is_file():
            _,duration=probe(target)
        else:
            candidates=sorted(folder.glob('*.checkpoints'))
            chunks=next((p for p in candidates if p.is_dir() and closed_segments(p)),None)
            if chunks is None:
                return None
            _,duration=join_segments(chunks,target)
        with connect() as db:
            db.execute("""UPDATE jobs SET recovered_file=?,recovered_seconds=?
                         WHERE id=? AND recovered_seconds<=?""",(str(target),duration,job['id'],duration))
    return target


def recover_safely(job):
    try:
        path=recover_attempt(job)
        if path:
            print(f'Recovered video from #{job["id"]}: {path}',flush=True)
    except Exception as exc:
        print(f'Checkpoint recovery #{job["id"]} failed: {exc}',flush=True)


def completed_output(job, result):
    if not result or result.get('stage')!='completed' or not result.get('output_file'):
        return None
    path=Path(result['output_file']).resolve()
    folder=attempt_folder(job['id'],job['attempts']).resolve()
    return path if path.parent==folder and path.suffix=='.mp4' and path.is_file() and path.stat().st_size>0 else None


def recover():
    with connect() as db:
        jobs=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status='rendering'")]
    for job in jobs:
        if job['delete_requested']:
            finish(job['id'],'cancelled')
            continue
        result=sync_progress(job['id'],attempt_folder(job['id'],job['attempts'])/'progress.json')
        output=completed_output(job,result)
        if output:
            finish(job['id'],'completed',output=output)
        else:
            recover_safely(job)
            finish(job['id'],'pending','Recovered after worker restart; rendering again from the beginning')
    return len(jobs)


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
                      elapsed=?,stage=CASE WHEN delete_requested=1 THEN 'deleting' ELSE ? END,actual_encoder=?,checkpoint_frames=? WHERE id=? AND status='rendering' ''',
                   (*[p[k] for k in keys],p.get('encoder'),p.get('checkpoint_frames',0),job_id))
    return p


def finish(job_id, status, error=None, output=None):
    with connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT delete_requested FROM jobs WHERE id=?',(job_id,)).fetchone()
        if not row:
            return
        if row['delete_requested']:
            db.execute('DELETE FROM jobs WHERE id=?',(job_id,))
            return
        if status == 'completed':
            db.execute('''UPDATE jobs SET status='completed',stage='completed',progress=100,frames=total_frames,
                 eta=0,finished_at=?,output_file=?,bytes=?,error=NULL,checkpoint_frames=total_frames,pause_requested=0 WHERE id=?''',
                       (time.time(),str(output),output.stat().st_size,job_id))
        elif status == 'pending':
            db.execute('''UPDATE jobs SET status='pending',stage='pending',started_at=NULL,finished_at=NULL,
                 progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,actual_encoder=NULL,checkpoint_frames=0,
                 output_file=NULL,error=? WHERE id=?''',(error,job_id))
        else:
            db.execute('UPDATE jobs SET status=?,stage=?,finished_at=?,error=?,eta=NULL,pause_requested=0 WHERE id=?',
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
        process.wait(timeout=10)
    except ProcessLookupError:
        pass


def execute(job, lock, stopping, config):
    job_id=job['id']
    folder=attempt_folder(job_id,job['attempts'])
    log_path=LOGS/f'job_{job_id:06}_attempt_{job["attempts"]:03}.log'
    progress_path=folder/'progress.json'
    pause_path=folder/'pause.request'
    process=None
    try:
        folder.mkdir(parents=True,exist_ok=False)
        with connect() as db:
            db.execute('UPDATE jobs SET log_file=? WHERE id=?',(str(log_path),job_id))
        command=[sys.executable,'-u',str(RENDERER),job['source'],str(job['width']),str(job['height']),str(job['duration']),
                 '--fps',str(job['fps']),'--mode',job['mode'],'--encoder',job['encoder'],'--quality',str(job['quality']),
                 '--output-dir',str(folder),'--progress-file',str(progress_path),'--preview-file',str(folder/'preview.jpg'),
                 '--pause-file',str(pause_path),'--supervisor-pid',str(os.getpid())]
        options=json.loads(job['options'])
        if not options.get('threads'):
            options['threads']=max(1,cpu_threads()//max(1,config['max_parallel']))
        for key,value in options.items():
            if key=='no_sandbox':
                if value:
                    command.append('--no-sandbox')
            elif value is not None:
                command.extend(['--'+key.replace('_','-'),str(value)])
        print(f'Rendering #{job_id}: {job["source"]}',flush=True)
        with log_path.open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=folder,stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True,pass_fds=(lock.fileno(),))
            last_summary=None
            last_activity=time.monotonic()
            last_signature=None
            while process.poll() is None:
                row=get_job(job_id)
                deleting=not row or row['delete_requested']
                if stopping() or deleting:
                    stop_process(process)
                    if not deleting:
                        recover_safely(job)
                    finish(job_id,'pending','Interrupted by worker shutdown; rendering again from beginning')
                    return
                if row['pause_requested']:
                    if not pause_path.exists():
                        pause_path.touch()
                else:
                    pause_path.unlink(missing_ok=True)
                p=sync_progress(job_id,progress_path)
                if p:
                    signature=tuple(p.get(k) for k in ('stage','frames','checkpoint_frames','bytes'))
                    if signature!=last_signature or (p['stage']=='paused' and row['pause_requested']):
                        last_activity=time.monotonic()
                        last_signature=signature
                    summary=(p['stage'],int(p['progress']))
                    if summary!=last_summary:
                        print(f'#{job_id}: {p["stage"]} {p["progress"]:6.2f}% | {p["capture_fps"]:.1f} fps',flush=True)
                        last_summary=summary
                limit=config.get('assembly_timeout',1800) if p and p['stage']=='assembling' else config.get('stall_timeout',300)
                if time.monotonic()-last_activity>limit:
                    raise RuntimeError(f'Renderer stalled: no progress for {limit:g} seconds')
                time.sleep(POLL)
            result=sync_progress(job_id,progress_path)
        if process.returncode!=0:
            raise RuntimeError((result or {}).get('error') or f'Renderer exited with code {process.returncode}; see log')
        output=completed_output(job,result)
        if not output:
            raise RuntimeError('Renderer did not commit a valid MP4')
        finish(job_id,'completed',output=output)
        print(f'Completed #{job_id}: {output}',flush=True)
    except Exception as exc:
        stop_process(process)
        row=get_job(job_id)
        if row and not row['delete_requested']:
            recover_safely(job)
        finish(job_id,'failed',str(exc))
        print(f'Failed #{job_id}: {exc}',flush=True)


DEFAULT_CONFIG=dict(max_parallel=DEFAULT_PARALLEL,cpu_target=92,min_ram_mb=1500,ram_target=88,
                    gpu_target=95,nvenc_target=90,vram_target=90,cooldown=8,sample_interval=2,stall_timeout=300,assembly_timeout=1800)


def worker_config(args):
    cfg={key:getattr(args,key,value) for key,value in DEFAULT_CONFIG.items()}
    validate_parallel_limit(cfg['max_parallel'])
    if not 1<=cfg['min_ram_mb']<=1000000:
        raise ValueError('Invalid parallel limit or RAM reserve')
    for key in ('cpu_target','ram_target','gpu_target','nvenc_target','vram_target'):
        if not math.isfinite(cfg[key]) or not 1<=cfg[key]<=100:
            raise ValueError(f'Invalid {key}')
    if not math.isfinite(cfg['cooldown']) or not 0<=cfg['cooldown']<=600 or not .1<=cfg['sample_interval']<=60:
        raise ValueError('Invalid cooldown or sampling interval')
    if any(not math.isfinite(cfg[k]) or cfg[k]<=0 for k in ('stall_timeout','assembly_timeout')):
        raise ValueError('Invalid watchdog timeout')
    return cfg


def save_telemetry(sample,config,active_count,reason):
    payload=dict(sample,active=active_count,reason=reason,config=config)
    with connect() as db:
        db.execute('INSERT INTO telemetry(timestamp,payload) VALUES(?,?)',(sample['timestamp'],json.dumps(payload)))
        db.execute('DELETE FROM telemetry WHERE id <= (SELECT MAX(id)-600 FROM telemetry)')


def worker(args):
    if not RENDERER.is_file():
        raise RuntimeError(f'Renderer missing: {RENDERER}')
    config=worker_config(args)
    with (DATA/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another scheduler (or its renderer) is already active')
        stop=False
        def shutdown(signum,frame):
            nonlocal stop
            stop=True
        original={sig:signal.signal(sig,shutdown) for sig in (signal.SIGTERM,signal.SIGINT)}
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL)
        active={}
        try:
            seed_parallel_limit(config['max_parallel'])
            config['max_parallel']=parallel_settings()['max_parallel']
            n=recover()
            if n:
                print(f'Recovered {n} interrupted job(s)',flush=True)
            print(f'Adaptive scheduler {os.getpid()} | target CPU {config["cpu_target"]}% | max {config["max_parallel"]} jobs',flush=True)
            sampler=Sampler()
            optimizer=ThroughputController()
            last_launch=-float('inf')
            next_sample=0
            last_reason=None
            while not stop:
                for job_id,future in list(active.items()):
                    if future.done():
                        try:
                            future.result()
                        except Exception as exc:
                            print(f'Unexpected supervisor error #{job_id}: {exc}',flush=True)
                        row=get_job(job_id)
                        if row and row['status']=='rendering':
                            finish(job_id,'failed','Supervisor exited without recording a result')
                        del active[job_id]
                now=time.monotonic()
                try:
                    is_paused=paused()
                    effective_config=dict(config,max_parallel=parallel_settings()['effective_max_parallel'])
                    with connect() as db:
                        pending_count=db.execute("SELECT COUNT(*) FROM jobs WHERE status='pending'").fetchone()[0]
                        ready_count=db.execute("SELECT COUNT(*) FROM jobs WHERE status='pending' AND pause_requested=0").fetchone()[0]
                    heartbeat('paused' if is_paused else ('rendering' if active else 'idle'),next(iter(active),None))
                except sqlite3.Error as exc:
                    print(f'Database temporarily unavailable: {exc}',flush=True)
                    time.sleep(POLL)
                    continue
                if args.once and not active and (not ready_count or is_paused):
                    break
                if now>=next_sample:
                    try:
                        sample=sampler.sample()
                    except Exception as exc:
                        print(f'Hardware sampling failed: {exc}',flush=True)
                        next_sample=now+config['sample_interval']
                        time.sleep(POLL)
                        continue
                    now=time.monotonic()
                    next_sample=now+config['sample_interval']
                    configured_limit=effective_config['max_parallel']
                    if not getattr(args,'no_throughput_tuning',False):
                        try:
                            with connect() as db:
                                live_rows=[dict(row) for row in db.execute("SELECT id,stage,frames,width,height,pause_requested,delete_requested FROM jobs WHERE status='rendering'")]
                            rate=optimizer.observe(now,live_rows,len(active),configured_limit,bool(ready_count) and not is_paused)
                            sample['measured_1080p_fps']=round(rate,2) if rate is not None else None
                            effective_config['max_parallel']=optimizer.admission_limit(configured_limit)
                            sample['tuned_limit']=effective_config['max_parallel']
                        except sqlite3.Error as exc:
                            print(f'Throughput sampling unavailable: {exc}',flush=True)
                            optimizer=ThroughputController()
                    reason=launch_reason(sample,len(active),effective_config,is_paused,max(0,last_launch+config['cooldown']-now))
                    if not reason and optimizer.waiting_for_trial():
                        reason='Measuring aggregate rendering throughput'
                    if reason=='Parallel job limit reached' and effective_config['max_parallel']<configured_limit:
                        reason=f'Throughput tuning: holding at {effective_config["max_parallel"]} jobs'
                    if not reason and ready_count:
                        try:
                            job=claim(len(active))
                        except sqlite3.Error as exc:
                            print(f'Claim failed: {exc}',flush=True)
                            job=None
                        if job:
                            active[job['id']]=pool.submit(execute,job,lock,lambda:stop,effective_config)
                            last_launch=now
                            if not getattr(args,'no_throughput_tuning',False):
                                optimizer.launched(now)
                            reason='Started job #'+str(job['id'])
                    if pending_count and not ready_count and not is_paused:
                        reason='All pending jobs are held'
                    elif not pending_count and not is_paused:
                        reason='No pending jobs' if active else 'Queue empty'
                    reason=reason or 'Ready for next job'
                    if reason!=last_reason:
                        print(f'Scheduler: {reason}',flush=True)
                        last_reason=reason
                    try:
                        save_telemetry(sample,effective_config,len(active),reason)
                    except sqlite3.Error as exc:
                        print(f'Telemetry unavailable: {exc}',flush=True)
                time.sleep(min(POLL,config['sample_interval']))
        finally:
            stop=True
            pool.shutdown(wait=True)
            try:
                heartbeat('offline')
            except sqlite3.Error:
                pass
            for sig,handler in original.items():
                signal.signal(sig,handler)
            print('Scheduler stopped.',flush=True)


def estimate_queue(active, pending, history, online, is_paused):
    """Resolution/FPS-weighted rough wall-time estimate; not a promise."""
    if not active and not pending:
        return dict(seconds=0,basis='Queue empty')
    if not online:
        return dict(seconds=None,basis='Scheduler offline')
    if any(j.get('pause_requested') or j.get('stage') in ('pausing','paused') for j in active+pending):
        return dict(seconds=None,basis='One or more jobs are paused')
    if pending and is_paused:
        return dict(seconds=None,basis='Scheduling paused')
    def weight(j):
        return max(.01,j['width']*j['height']/(1920*1080))
    outstanding=sum(max(0,j['total_frames']-j['frames'])*weight(j) for j in active+pending)
    if outstanding<=0 and active:
        return dict(seconds=None,basis='Finalizing active videos')
    rates=[j['capture_fps']*weight(j) for j in active if j['capture_fps']>0 and j['stage']=='rendering']
    if rates:
        aggregate=sum(rates)
        bound=max((j['eta'] or 0 for j in active),default=0)
        return dict(seconds=round(max(outstanding/aggregate,bound)),basis='Current aggregate capture rate')
    historical=[j['capture_fps']*weight(j) for j in history if j['capture_fps']>0]
    if historical:
        return dict(seconds=round(outstanding/statistics.median(historical)),basis='Historical single-job rate')
    return dict(seconds=None,basis='Waiting for render measurements')


def list_jobs(args):
    with connect() as db:
        rows = db.execute('SELECT * FROM jobs WHERE (?=\'all\' OR status=?) ORDER BY queued_at,id',(args.status,args.status)).fetchall()
    print(f'{"ID":>5}  {"STATUS":<10}  {"SIZE":<11}  {"TIME":>7}  {"DONE":>7}  SOURCE')
    for j in rows:
        status=('held' if j['status']=='pending' else 'paused' if j['stage']=='paused' else 'pausing') if j['pause_requested'] else j['status']
        print(f'{j["id"]:>5}  {status:<10}  {j["width"]}x{j["height"]:<6}  {j["duration"]:>6g}s  {j["progress"]:>6.1f}%  {j["source"]}')
    print(f'{len(rows)} job(s)')


def show(args):
    j = get_job(args.id)
    if not j: raise ValueError('Job not found')
    j['options'] = json.loads(j['options'])
    print(json.dumps(j,indent=2,ensure_ascii=False))


def cancel(args):
    with connect() as db:
        n = db.execute("UPDATE jobs SET status='cancelled',stage='cancelled',pause_requested=0,finished_at=? WHERE id=? AND status='pending'",(time.time(),args.id)).rowcount
    if not n: raise ValueError('Only pending jobs can be cancelled')
    print(f'Cancelled #{args.id}')


def retry(args):
    with connect() as db:
        n = db.execute('''UPDATE jobs SET status='pending',stage='pending',queued_at=?,started_at=NULL,finished_at=NULL,
               progress=0,frames=0,capture_fps=0,speed=0,eta=NULL,bytes=0,elapsed=0,actual_encoder=NULL,output_file=NULL,
               log_file=NULL,error=NULL,checkpoint_frames=0,pause_requested=0 WHERE id=? AND status IN ('failed','cancelled')''',(time.time(),args.id)).rowcount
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


def manual_recover(args):
    job=get_job(args.id)
    if not job:
        raise ValueError('Job not found')
    if job['status']=='rendering' and (args.attempt is None or args.attempt==job['attempts']):
        raise ValueError('Cannot recover the currently rendering attempt')
    if args.attempt is not None and not 1<=args.attempt<=job['attempts']:
        raise ValueError('Invalid attempt')
    path=recover_attempt(job,args.attempt)
    if not path:
        raise ValueError('No finalized checkpoints in this attempt (completed videos are already assembled)')
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    p = commands.add_parser('add',help='Submit a new rendering job'); add_render_args(p); p.set_defaults(func=add_job)
    p = commands.add_parser('worker',help='Run the adaptive scheduler'); p.add_argument('--once',action='store_true',help='Drain queue and exit when empty')
    for key,value in DEFAULT_CONFIG.items():
        p.add_argument('--'+key.replace('_','-'),type=int if key in ('max_parallel','min_ram_mb') else float,default=value)
    p.add_argument('--no-throughput-tuning',action='store_true',help='Use hardware thresholds only (disable throughput trials)')
    p.set_defaults(func=worker)
    p = commands.add_parser('list'); p.add_argument('--status',choices=('all',*STATUSES),default='all'); p.set_defaults(func=list_jobs)
    for name,func in [('show',show),('cancel',cancel),('retry',retry),('log',show_log)]:
        p = commands.add_parser(name); p.add_argument('id',type=int); p.set_defaults(func=func)
        if name=='log': p.add_argument('--follow',action='store_true')
    commands.add_parser('stats').set_defaults(func=stats)
    for command,value in [('pause',True),('resume',False)]:
        p=commands.add_parser(command,help='Pause/resume an individual job, or scheduling if no ID')
        p.add_argument('id',type=int,nargs='?')
        def change(a,value=value):
            if a.id is None:
                set_paused(value)
                print('Scheduling paused; active jobs continue' if value else 'Scheduling resumed')
            else:
                set_job_paused(a.id,value)
                print(f'Job #{a.id}: '+('pause requested' if value else 'resumed'))
        p.set_defaults(func=change)
    p=commands.add_parser('parallel',help='View or change parallel scheduling mode')
    p.add_argument('mode',metavar='on|off|status|N',nargs='?',default='status',help='N = live limit (1–32); enables parallel processing')
    def parallel(a):
        if a.mode in ('on','off'):
            set_parallel(a.mode=='on')
        elif a.mode!='status':
            try:
                limit=int(a.mode)
            except ValueError:
                raise ValueError('Use parallel on, off, status or an integer from 1 to 32')
            set_parallel_limit(limit)
        settings=parallel_settings()
        print('Parallel scheduling: '+('on' if settings['parallel_enabled'] else 'off (sequential)'))
        print(f"Configured limit: {settings['max_parallel']} | Effective limit: {settings['effective_max_parallel']}")
    p.set_defaults(func=parallel)
    p=commands.add_parser('delete');p.add_argument('id',type=int);p.set_defaults(func=lambda a: print(delete_job(a.id)))
    p=commands.add_parser('recover',help='Assemble a recoverable MP4 from finalized segments')
    p.add_argument('id',type=int);p.add_argument('--attempt',type=int);p.set_defaults(func=manual_recover)
    args = parser.parse_args()
    try:
        initialize()
        args.func(args)
        return 0
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
