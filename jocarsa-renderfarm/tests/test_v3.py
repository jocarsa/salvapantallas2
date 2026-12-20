"""Regression coverage for persistent job holds, parallel mode and full frames."""
import argparse
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import render_queue as rq
import record_web as rw
from app import create_app


class V3Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        path=Path(self.temp.name)
        self.stack=patch.multiple(rq,DATA=path,DATABASE=path/'queue.sqlite',VIDEOS=path/'videos',LOGS=path/'logs')
        self.stack.start()
        rq.initialize()
        self.source=path/'source.html'
        self.source.write_text('<html></html>')

    def tearDown(self):
        self.stack.stop()
        self.temp.cleanup()

    def submit(self):
        parser=argparse.ArgumentParser()
        rw.add_render_args(parser)
        return rq.add_job(parser.parse_args([str(self.source),'1280','720','4']))

    def test_persistence_and_sequential_admission(self):
        first,second,third=self.submit(),self.submit(),self.submit()
        rq.set_job_paused(first,True)
        rq.set_parallel(False)
        rq.initialize()
        self.assertFalse(rq.parallel_enabled())
        self.assertEqual(rq.claim()['id'],second)
        self.assertIsNone(rq.claim())
        rq.set_job_paused(second,True)
        rq.recover()
        self.assertTrue(rq.get_job(second)['pause_requested'])
        self.assertEqual(rq.claim()['id'],third)
        self.assertIsNone(rq.claim())
        rq.set_parallel(True)
        rq.set_job_paused(first,False)
        self.assertEqual(rq.claim()['id'],first)
        rq.finish(first,'failed')
        self.assertFalse(rq.get_job(first)['pause_requested'])
        with self.assertRaises(ValueError):
            rq.set_job_paused(first,True)

    def test_api_control_and_previews(self):
        job=self.submit()
        client=create_app().test_client()
        token=re.search(r'name="renderfarm-token" content="([^"]+)"',client.get('/').data.decode()).group(1)
        headers={'X-Renderfarm-Token':token}
        path=f'/api/jobs/{job}/pause'
        self.assertEqual(client.post(path,json={'paused':True}).status_code,403)
        self.assertEqual(client.post(path,json={'paused':True},headers=headers).status_code,200)
        self.assertEqual(client.get('/api/jobs').get_json()['paused_jobs'],1)
        self.assertIsNone(rq.claim())
        self.assertEqual(client.post(path,json={'paused':False},headers=headers).status_code,200)
        self.assertEqual(client.post('/api/parallel',json={'enabled':False},headers=headers).status_code,200)
        self.assertFalse(client.get('/api/jobs').get_json()['parallel_enabled'])
        self.assertEqual(client.post('/api/parallel',json={'enabled':0},headers=headers).status_code,400)
        claimed=rq.claim()
        folder=rq.attempt_folder(job,claimed['attempts'])
        folder.mkdir(parents=True)
        for file,size in [('preview.jpg',(640,360)),('full-preview.jpg',(1280,720))]:
            Image.new('RGB',size).save(folder/file)
        for suffix,size in [('',(640,360)),('?full=1',(1280,720))]:
            response=client.get(f'/api/jobs/{job}/frame'+suffix)
            self.assertEqual(response.status_code,200)
            self.assertEqual(Image.open(io.BytesIO(response.data)).size,size)
            response.close()
        (folder/'full-preview.jpg').unlink()
        response=client.get(f'/api/jobs/{job}/frame?full=1')
        self.assertEqual(Image.open(io.BytesIO(response.data)).size,(640,360))
        response.close()

    def test_migration_existing_v2(self):
        job=self.submit()
        with rq.connect() as db:
            db.execute('ALTER TABLE jobs DROP COLUMN pause_requested')
            db.execute("DELETE FROM settings WHERE key='parallel_enabled'")
        rq.initialize()
        self.assertEqual(rq.get_job(job)['pause_requested'],0)
        self.assertTrue(rq.parallel_enabled())


if __name__=='__main__':
    unittest.main()
