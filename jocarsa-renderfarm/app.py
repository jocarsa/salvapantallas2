#!/usr/bin/env python3
"""Flask render farm monitor and scheduler controls. Submit jobs through the CLI."""
import argparse
import hmac
import ipaddress
import json
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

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
    preview=contained_file(rq.attempt_folder(data['id'],data['attempts'])/'preview.jpg',rq.VIDEOS)
    data['preview_version']=str(preview.stat().st_mtime_ns) if preview else None
    data['has_recovered']=bool(contained_file(data.get('recovered_file'),rq.VIDEOS))
    data.pop('recovered_file',None)
    data['has_video'] = data['status'] == 'completed' and bool(contained_file(data.get('output_file'), rq.VIDEOS))
    data['has_log'] = bool(contained_file(data.get('log_file'),rq.LOGS))
    data['filename'] = Path(data['output_file']).name if data['output_file'] else None
    data.pop('output_file',None)
    data.pop('log_file',None)
    return data


def create_app(allow_remote_control=False):
    rq.initialize()
    app = Flask(__name__)
    app.json.sort_keys = False
    token=secrets.token_urlsafe(32)

    def control_allowed():
        if allow_remote_control:
            return True
        try:
            local=ipaddress.ip_address(request.remote_addr or '').is_loopback
        except ValueError:
            local=False
        host=urlsplit('//'+request.host).hostname
        return local and host in ('localhost','127.0.0.1','::1')

    @app.before_request
    def guard_mutations():
        if request.method in ('POST','DELETE','PATCH','PUT'):
            if not control_allowed():
                abort(403)

            # No CORS; same-origin dashboard must supply unpredictable token.
            if not hmac.compare_digest(request.headers.get('X-Renderfarm-Token',''),token):
                abort(403)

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
        return render_template('index.html',token=token,can_control=control_allowed())

    @app.get('/api/jobs')
    def jobs():
        with rq.connect() as db:
            summary = {s:0 for s in rq.STATUSES}
            summary.update({row['status']:row['n'] for row in db.execute('SELECT status,COUNT(*) n FROM jobs GROUP BY status')})
            queued = db.execute("SELECT COALESCE(SUM(duration),0) s FROM jobs WHERE status='pending'").fetchone()['s']
            worker = db.execute('SELECT * FROM worker WHERE id=1').fetchone()
            paused=db.execute("SELECT value FROM settings WHERE key='paused'").fetchone()['value']=='1'
            parallel=rq.parallel_settings(db)
            live=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status='rendering' AND delete_requested=0")]
            pending=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status='pending'")]
            history=[dict(r) for r in db.execute("SELECT * FROM jobs WHERE status='completed' ORDER BY finished_at DESC LIMIT 20")]
            samples=[json.loads(r['payload']) for r in db.execute("SELECT payload FROM telemetry ORDER BY id DESC LIMIT 180")][::-1]
            rows = db.execute('''SELECT * FROM jobs ORDER BY CASE status WHEN 'rendering' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END,
                CASE WHEN status IN ('rendering','pending') THEN queued_at ELSE -COALESCE(finished_at,created_at) END, id LIMIT 1000''').fetchall()
        worker_info = dict(worker) if worker else {'state':'offline','pid':None,'heartbeat':None,'job_id':None}
        worker_info['online'] = worker_info['state'] != 'offline' and worker_info['heartbeat'] is not None and time.time()-worker_info['heartbeat'] < 30
        if not worker_info['online']: worker_info['state']='offline'
        estimate=rq.estimate_queue(live,pending,history,worker_info['online'],paused)
        return jsonify(jobs=[public_job(r) for r in rows],counts=summary,worker=worker_info,queued_seconds=queued,
                       total=sum(summary.values()),server_time=time.time(),paused=paused,telemetry=samples,
                       eta=estimate,**parallel,paused_jobs=sum(bool(j['pause_requested']) for j in live+pending),
                       aggregate_fps=round(sum(j['capture_fps'] for j in live if not j['pause_requested']),1))

    @app.post('/api/scheduling')
    def scheduling():
        body=request.get_json(silent=True) or {}
        if not isinstance(body,dict) or not isinstance(body.get('paused'),bool):
            return jsonify(error='Expected a paused boolean'),400
        rq.set_paused(body['paused'])
        return jsonify(paused=body['paused'])

    @app.post('/api/parallel')
    def parallel():
        body=request.get_json(silent=True) or {}
        if not isinstance(body,dict) or not isinstance(body.get('enabled'),bool):
            return jsonify(error='Expected an enabled boolean'),400
        rq.set_parallel(body['enabled'])
        return jsonify(enabled=body['enabled'])

    @app.post('/api/parallel-limit')
    def parallel_limit():
        body=request.get_json(silent=True)
        if not isinstance(body,dict):
            return jsonify(error='Expected a max_parallel integer'),400
        try:
            rq.set_parallel_limit(body.get('max_parallel'))
        except ValueError as exc:
            return jsonify(error=str(exc)),400
        return jsonify(**rq.parallel_settings())

    @app.post('/api/jobs/<int:job_id>/pause')
    def pause_job(job_id):
        body=request.get_json(silent=True) or {}
        if not isinstance(body,dict) or not isinstance(body.get('paused'),bool):
            return jsonify(error='Expected a paused boolean'),400
        try:
            rq.set_job_paused(job_id,body['paused'])
        except KeyError:
            return jsonify(error='Job not found'),404
        except ValueError as exc:
            return jsonify(error=str(exc)),409
        return jsonify(paused=body['paused'],id=job_id)

    @app.delete('/api/jobs/<int:job_id>')
    def delete_job(job_id):
        try:
            status=rq.delete_job(job_id)
            return jsonify(status=status),202 if status=='stopping' else 200
        except ValueError:
            return jsonify(error='Job not found'),404

    @app.get('/api/jobs/<int:job_id>/frame')
    def frame(job_id):
        row=rq.get_job(job_id)
        if not row:
            abort(404)
        folder=rq.attempt_folder(job_id,row['attempts'])
        path=contained_file(folder/'full-preview.jpg',rq.VIDEOS) if request.args.get('full')=='1' else None
        path=path or contained_file(folder/'preview.jpg',rq.VIDEOS)
        if not path:
            abort(404)
        return send_file(path,mimetype='image/jpeg',conditional=False,max_age=0)

    @app.get('/recovered/<int:job_id>')
    def recovered(job_id):
        row=rq.get_job(job_id)
        path=contained_file(row.get('recovered_file') if row else None,rq.VIDEOS)
        if not path:
            abort(404)
        return send_file(path,mimetype='video/mp4',conditional=True,as_attachment=request.args.get('download')=='1',
                         download_name=f'job_{job_id:06}_recovered.mp4')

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
    parser.add_argument('--port',type=int,default=5001)
    parser.add_argument('--allow-remote-control',action='store_true',help='Allow remote pause/delete; use only behind authentication')
    args = parser.parse_args()
    if args.host not in ('127.0.0.1','localhost','::1'):
        print('WARNING: Dashboard has no authentication. Use loopback/SSH forwarding or an authenticated reverse proxy; do not expose to the internet.')
    if args.allow_remote_control:
        print('WARNING: Remote clients can pause scheduling or delete jobs. Protect with authentication.')
    create_app(allow_remote_control=args.allow_remote_control).run(host=args.host,port=args.port,debug=False,threaded=True,use_reloader=False)


if __name__ == '__main__':
    main()
