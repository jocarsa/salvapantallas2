"""Regression tests for admission policy, web mutations, and crash recovery."""
import argparse
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import render_queue as rq
import record_web as rw
from app import create_app
from checkpoints import closed_segments, probe
from resources import launch_reason


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        path=Path(self.temp.name)
        self.stack=patch.multiple(rq,DATA=path,DATABASE=path/'queue.sqlite',VIDEOS=path/'videos',LOGS=path/'logs',POLL=.02)
        self.stack.start()
        rq.initialize()
        self.source=path/'test.html'
        self.source.write_text('<html></html>')

    def tearDown(self):
        self.stack.stop()
        self.temp.cleanup()

    def submit(self):
        parser=argparse.ArgumentParser()
        rw.add_render_args(parser)
        return rq.add_job(parser.parse_args([str(self.source),'64','64','4','--fps','5','--encoder','cpu']))

    def test_resource_admission(self):
        config=rq.DEFAULT_CONFIG
        sample=dict(cpu_avg=40,ram=50,ram_available_mb=3000,gpu=40,nvenc=40,vram=50)
        self.assertIsNone(launch_reason(sample,1,config))
        self.assertIn('CPU',launch_reason(dict(sample,cpu_avg=95),1,config))
        self.assertIn('RAM',launch_reason(dict(sample,ram_available_mb=1200),0,config))
        self.assertIn('NVENC',launch_reason(dict(sample,nvenc=98),1,config))
        self.assertIn('GPU memory',launch_reason(dict(sample,vram=96),1,config))
        self.assertIn('paused',launch_reason(sample,0,config,True))
        self.assertIn('limit',launch_reason(sample,4,config))
        self.assertIn('Stabilizing',launch_reason(sample,1,config,cooldown_left=5))
        self.assertIsNone(launch_reason(dict(sample,gpu=None,nvenc=None,vram=None),1,config))

    def test_pause_resume_delete(self):
        first=self.submit();second=self.submit()
        client=create_app().test_client()
        html=client.get('/').data.decode()
        token=re.search(r'name="renderfarm-token" content="([^"]+)"',html).group(1)
        headers={'X-Renderfarm-Token':token}
        self.assertEqual(client.post('/api/scheduling',json={'paused':True}).status_code,403)
        self.assertEqual(client.post('/api/scheduling',json={'paused':True},headers=headers).status_code,200)
        self.assertIsNone(rq.claim())
        self.assertTrue(client.get('/api/jobs').get_json()['paused'])
        client.post('/api/scheduling',json={'paused':False},headers=headers)
        self.assertEqual(rq.claim()['id'],first)
        self.assertEqual(client.delete(f'/api/jobs/{first}',headers=headers).status_code,202)
        self.assertTrue(rq.get_job(first)['delete_requested'])
        rq.finish(first,'pending')
        self.assertIsNone(rq.get_job(first))
        self.assertEqual(client.delete(f'/api/jobs/{second}',headers=headers).status_code,200)
        self.assertIsNone(rq.get_job(second))
        self.assertEqual(client.post('/api/scheduling',json={'paused':True},headers=headers,environ_base={'REMOTE_ADDR':'192.168.1.1'}).status_code,403)

    def test_recover_closed_segments_after_restart(self):
        if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
            self.skipTest('ffmpeg not installed')
        job_id=self.submit()
        job=rq.claim()
        folder=rq.attempt_folder(job_id,job['attempts'])/'test.checkpoints'
        folder.mkdir(parents=True)
        for i in [1,2]:
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i','color=s=64x64:r=5',
                            '-t','1','-c:v','libx264','-threads','1',str(folder/f'segment_{i:08d}.mp4')],check=True)
        (folder/'segment_00000003.part.mp4').write_bytes(b'incomplete')
        self.assertEqual(len(closed_segments(folder)),2)
        self.assertEqual(rq.recover(),1)
        result=rq.get_job(job_id)
        self.assertEqual(result['status'],'pending')
        self.assertAlmostEqual(result['recovered_seconds'],2,places=2)
        self.assertEqual(probe(result['recovered_file'])[0],10)
        self.assertEqual(rq.claim()['attempts'],2)
        self.assertTrue(rq.get_job(job_id)['recovered_file'])
        client=create_app().test_client()
        response=client.get(f'/recovered/{job_id}',headers={'Range':'bytes=0-31'})
        self.assertEqual(response.status_code,206)
        response.close()

    def test_eta(self):
        row=dict(width=1920,height=1080,total_frames=900,frames=300,capture_fps=30,stage='rendering',eta=20)
        pending=dict(row,frames=0,capture_fps=0)
        self.assertEqual(rq.estimate_queue([row],[pending],[],True,False)['seconds'],50)
        self.assertIsNone(rq.estimate_queue([row],[pending],[],True,True)['seconds'])
        self.assertEqual(rq.estimate_queue([],[],[],False,False)['seconds'],0)
        self.assertIsNone(rq.estimate_queue([row],[],[],False,False)['seconds'])


if __name__=='__main__':
    unittest.main()
