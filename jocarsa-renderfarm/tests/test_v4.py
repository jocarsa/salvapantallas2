"""Renderfarm dashboard permissions and workstation control regression tests."""
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import render_queue as rq
from app import create_app


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        path=Path(self.temp.name)
        self.stack=patch.multiple(rq,DATA=path,DATABASE=path/'queue.sqlite',VIDEOS=path/'videos',LOGS=path/'logs')
        self.stack.start()

    def tearDown(self):
        self.stack.stop()
        self.temp.cleanup()

    def test_control_availability_agrees_with_mutation_guard(self):
        remote={'REMOTE_ADDR':'192.168.1.50'}
        for explicit_remote,client_env,host,expected in [
            (False,{},'localhost','yes'),
            (False,remote,'localhost','no'),
            (False,{},'example.com','no'),
            (True,remote,'example.com','yes')
        ]:
            with self.subTest(remote=explicit_remote,env=client_env,host=host):
                client=create_app(allow_remote_control=explicit_remote).test_client()
                headers={'Host':host}
                html=client.get('/',headers=headers,environ_base=client_env).data.decode()
                self.assertIn(f'name="renderfarm-control" content="{expected}"',html)
                self.assertEqual('Read-only monitor' in html,expected=='no')
                token=re.search(r'name="renderfarm-token" content="([^"]+)"',html).group(1)
                result=client.post('/api/parallel',json={'enabled':False},headers={**headers,'X-Renderfarm-Token':token},environ_base=client_env)
                self.assertEqual(result.status_code,200 if expected=='yes' else 403)

    def test_workstation_contains_control_surfaces(self):
        html=create_app().test_client().get('/').data.decode()
        for element_id in ('parallel','scheduling','pause-job','delete-job','active-jobs','frame-dialog','modal-pause','jobs','detail-data'):
            self.assertIn(f'id="{element_id}"',html)
        self.assertIn('class="overview"',html)
        self.assertIn('class="workspace"',html)


if __name__=='__main__':
    unittest.main()
