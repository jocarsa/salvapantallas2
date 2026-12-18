#!/usr/bin/env python3
"""Read-only Flask monitor. Submit and manage jobs through render_queue.py."""
import argparse
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

import render_queue as rq


def contained_file(value, root):
    if not value:
        return None
    path = Path(value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return None
    return path


def public_job(job):
    data = dict(job)
    data.pop('options', None)
    data['has_video'] = data['status'] == 'completed' and bool(contained_file(data.get('output_file'), rq.VIDEOS))
    data['has_log'] = bool(contained_file(data.get('log_file'),rq.LOGS))
    data['filename'] = Path(data['output_file']).name if data['output_file'] else None
    data.pop('output_file',None)
    data.pop('log_file',None)
    return data


def create_app():
    rq.initialize()
    app = Flask(__name__)
    app.json.sort_keys = False

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'no-referrer'
        if request.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/')
    def index():
        return render_template('index.html')

    @app.get('/api/jobs')
    def jobs():
        with rq.connect() as db:
            summary = {s:0 for s in rq.STATUSES}
            summary.update({row['status']:row['n'] for row in db.execute('SELECT status,COUNT(*) n FROM jobs GROUP BY status')})
            queued = db.execute("SELECT COALESCE(SUM(duration),0) s FROM jobs WHERE status='pending'").fetchone()['s']
            worker = db.execute('SELECT * FROM worker WHERE id=1').fetchone()
            rows = db.execute('''SELECT * FROM jobs ORDER BY CASE status WHEN 'rendering' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END,
                CASE WHEN status IN ('rendering','pending') THEN queued_at ELSE -COALESCE(finished_at,created_at) END, id LIMIT 1000''').fetchall()
        worker_info = dict(worker) if worker else {'state':'offline','pid':None,'heartbeat':None,'job_id':None}
        worker_info['online'] = worker_info['state'] != 'offline' and worker_info['heartbeat'] is not None and time.time()-worker_info['heartbeat'] < 8
        if not worker_info['online']: worker_info['state']='offline'
        return jsonify(jobs=[public_job(r) for r in rows],counts=summary,worker=worker_info,queued_seconds=queued,
                       total=sum(summary.values()),server_time=time.time())

    @app.get('/api/jobs/<int:job_id>')
    def job(job_id):
        row = rq.get_job(job_id)
        if not row: abort(404)
        return jsonify(public_job(row))

    @app.get('/api/jobs/<int:job_id>/log')
    def log(job_id):
        row = rq.get_job(job_id)
        if not row: abort(404)
        path = contained_file(row['log_file'],rq.LOGS)
        if not path: return jsonify(text='',available=False)
        # Bounded reads even for multi-day jobs.
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-24000))
            content=f.read(24000).decode('utf-8',errors='replace')
        return jsonify(text=content,available=True)

    @app.get('/video/<int:job_id>')
    def video(job_id):
        row = rq.get_job(job_id)
        if not row or row['status'] != 'completed': abort(404)
        path = contained_file(row['output_file'],rq.VIDEOS)
        if not path: abort(404)
        return send_file(path,mimetype='video/mp4',conditional=True,as_attachment=request.args.get('download')=='1',download_name=path.name)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=5000)
    args = parser.parse_args()
    if args.host not in ('127.0.0.1','localhost','::1'):
        print('WARNING: Dashboard has no authentication. Only expose on a trusted network or behind an authenticated reverse proxy.')
    create_app().run(host=args.host,port=args.port,debug=False,threaded=True,use_reloader=False)


if __name__ == '__main__':
    main()
