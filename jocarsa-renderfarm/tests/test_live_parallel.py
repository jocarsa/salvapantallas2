"""Persistent live concurrency limit and scheduler integration."""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import render_queue as rq
import record_web as rw

class LiveLimitTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.env=dict(os.environ,RENDERFARM_DATA=str(self.root))
        stack=patch.multiple(rq,DATA=self.root,DATABASE=self.root/'render_queue.sqlite',
                             VIDEOS=self.root/'videos',LOGS=self.root/'logs',POLL=.02)
        stack.start()
        self.addCleanup(stack.stop)
        rq.initialize()

    def submit(self):
        p=argparse.ArgumentParser()
        rw.add_render_args(p)
        return rq.add_job(p.parse_args(['https://example.test','64','64','1','25']))

    def test_persistence_and_claim(self):
        self.assertEqual(rq.parallel_settings()['max_parallel'],4)
        rq.seed_parallel_limit(2)
        jobs=[self.submit() for _ in range(4)]
        self.assertEqual(rq.claim()['id'],jobs[0])
        self.assertEqual(rq.claim()['id'],jobs[1])
        self.assertIsNone(rq.claim())
        rq.set_parallel_limit(1)
        self.assertIsNone(rq.claim())
        self.assertEqual(rq.get_job(jobs[0])['status'],'rendering')
        rq.finish(jobs[0],'failed')
        self.assertIsNone(rq.claim())
        rq.set_parallel_limit(3)
        self.assertEqual(rq.claim()['id'],jobs[2])
        rq.set_parallel(False)
        self.assertEqual(rq.parallel_settings()['effective_max_parallel'],1)
        rq.initialize()
        rq.seed_parallel_limit(8)
        self.assertEqual(rq.parallel_settings()['max_parallel'],3)
        rq.set_parallel(True)
        self.assertEqual(rq.claim()['id'],jobs[3])

    def test_cli_and_invalid_limits(self):
        cmd=[sys.executable,str(rq.BASE/'render_queue.py'),'parallel']
        for val in ['0','33','2.5','bad']:
            self.assertNotEqual(subprocess.run(cmd+[val],env=self.env,capture_output=True).returncode,0)
        for val in [True,2.0,None,'5']:
            with self.assertRaises(ValueError):
                rq.set_parallel_limit(val)
        subprocess.run(cmd+['off'],env=self.env,check=True)
        subprocess.run(cmd+['6'],env=self.env,check=True)
        self.assertEqual(rq.parallel_settings(),dict(parallel_enabled=True,max_parallel=6,effective_max_parallel=6))

    def test_worker_changes_while_rendering(self):
        jobs=[self.submit() for _ in range(5)]
        started=[]
        gates={j:threading.Event() for j in jobs}
        errors=[]
        rq.set_parallel_limit(1)
        def execute(job,lock,stopping,config):
            j=job['id']
            started.append(j)
            while not gates[j].wait(.02):
                if stopping(): break
            rq.finish(j,'failed','simulated completion')
        def wait_until(predicate):
            deadline=time.monotonic()+5
            while not predicate():
                if time.monotonic()>deadline: raise AssertionError('Timed out')
                time.sleep(.02)
        def controller():
            try:
                wait_until(lambda:len(started)==1)
                rq.set_parallel_limit(3)
                wait_until(lambda:len(started)==3)
                rq.set_parallel_limit(1)
                time.sleep(.3)
                assert len(started)==3
                assert all(rq.get_job(j)['status']=='rendering' for j in jobs[:3])
                gates[jobs[0]].set()
                gates[jobs[1]].set()
                time.sleep(.3)
                assert len(started)==3
                gates[jobs[2]].set()
                wait_until(lambda:len(started)==4)
                gates[jobs[3]].set()
                wait_until(lambda:len(started)==5)
            except BaseException as exc:
                errors.append(exc)
            finally:
                for gate in gates.values(): gate.set()
        sample=dict(timestamp=time.time(),cpu_avg=0,ram=0,ram_available_mb=100000,gpu=None,nvenc=None,vram=None)
        t=threading.Thread(target=controller)
        with patch.object(rq,'execute',execute),patch.object(rq.Sampler,'sample',return_value=sample):
            t.start()
            rq.worker(argparse.Namespace(once=True,max_parallel=1,cooldown=0,sample_interval=.1))
            t.join(timeout=5)
        if errors: raise errors[0]
        self.assertEqual(set(started),set(jobs))

    def test_dashboard_limit(self):
        try:
            from app import create_app
        except ModuleNotFoundError as e:
            if e.name=='flask': self.skipTest('Flask not installed')
            raise
        client=create_app().test_client()
        html=client.get('/').data.decode()
        self.assertIn('id="parallel-limit"',html)
        token=re.search(r'name="renderfarm-token" content="([^"]+)"',html).group(1)
        headers={'X-Renderfarm-Token':token}
        path='/api/parallel-limit'
        self.assertEqual(client.post(path,json={'max_parallel':5}).status_code,403)
        for val in [0,33,True,2.5,'3',None]:
            self.assertEqual(client.post(path,json={'max_parallel':val},headers=headers).status_code,400)
        self.assertEqual(client.post(path,json={'max_parallel':5},headers=headers,environ_base={'REMOTE_ADDR':'192.168.1.1'}).status_code,403)
        self.assertEqual(client.post(path,json={'max_parallel':5},headers=headers).status_code,200)
        result=client.get('/api/jobs').get_json()
        self.assertEqual(result['max_parallel'],5)
        self.assertEqual(result['effective_max_parallel'],5)
        self.assertTrue(result['parallel_enabled'])

if __name__=='__main__': unittest.main()
