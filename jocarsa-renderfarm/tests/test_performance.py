"""Tests for default performance options, safe capture fallback and admission tuning."""
import argparse
import base64
import io
import unittest
from unittest.mock import Mock
from PIL import Image
from record_web import add_render_args
from canvas_capture import FrameCapture
from throughput import ThroughputController


def args(*extra):
    parser=argparse.ArgumentParser()
    add_render_args(parser)
    return parser.parse_args(['https://example.test','64','64','1',*extra])


def jpeg(color):
    data=io.BytesIO()
    Image.new('RGB',(64,64),color).save(data,'JPEG',quality=85)
    return data.getvalue()


class CaptureTests(unittest.TestCase):
    def test_defaults(self):
        a=args()
        self.assertEqual((a.capture,a.jpeg_quality,a.buffer,a.preview_interval,a.checkpoint_seconds),
                         ('auto',85,16,5,30))
        a=args('--capture','screenshot','--jpeg-quality','92','--checkpoint-seconds','10')
        self.assertEqual((a.capture,a.jpeg_quality,a.checkpoint_seconds),('screenshot',92,10))

    def test_direct_and_validation(self):
        page=Mock()
        frame=jpeg('red')
        page.evaluate.return_value=base64.b64encode(frame).decode()
        page.screenshot.return_value=frame
        capture=FrameCapture(page,args())
        capture.install()
        page.add_init_script.assert_called_once()
        self.assertEqual(capture.capture(),frame)
        self.assertEqual(capture.actual,'canvas')
        self.assertEqual(capture.capture(),frame)
        self.assertEqual(page.screenshot.call_count,2)
        page.evaluate.return_value=None
        self.assertEqual(capture.capture(),frame)
        self.assertEqual(capture.actual,'screenshot')
        self.assertTrue(capture.disabled)

    def test_mismatch_and_explicit_screenshot(self):
        page=Mock()
        red,blue=jpeg('red'),jpeg('blue')
        page.evaluate.return_value=base64.b64encode(red).decode()
        page.screenshot.return_value=blue
        capture=FrameCapture(page,args())
        self.assertEqual(capture.capture(),blue)
        self.assertEqual(capture.actual,'screenshot')
        page.evaluate.reset_mock()
        capture=FrameCapture(page,args('--capture','screenshot'))
        self.assertEqual(capture.capture(),blue)
        page.evaluate.assert_not_called()


def row(id,frames):
    return dict(id=id,frames=frames,width=1920,height=1080,stage='rendering',pause_requested=0,delete_requested=0)


class ThroughputTests(unittest.TestCase):
    def test_regression_holds_then_retries(self):
        t=ThroughputController(min_window=4,hold_seconds=20)
        for sec in (0,2,4): t.observe(sec,[row(1,sec*20)],1,8,True)
        t.launched(4)
        self.assertTrue(t.waiting_for_trial())
        for sec in (6,8,10):
            t.observe(sec,[row(1,80+(sec-4)*5),row(2,(sec-4)*5)],2,8,True)
        self.assertEqual(t.admission_limit(8),1)
        self.assertFalse(t.waiting_for_trial())
        t.observe(31,[row(1,200)],1,8,True)
        self.assertEqual(t.admission_limit(8),8)

    def test_improvement_not_throttled(self):
        t=ThroughputController(min_window=4)
        for sec in (0,2,4): t.observe(sec,[row(1,sec*10)],1,8,True)
        t.launched(4)
        for sec in (6,8,10):
            t.observe(sec,[row(1,40+(sec-4)*10),row(2,(sec-4)*10)],2,8,True)
        self.assertFalse(t.waiting_for_trial())
        self.assertEqual(t.admission_limit(8),8)

    def test_cohort_reset_and_manual_change(self):
        t=ThroughputController(min_window=4)
        for sec in (0,2,4): t.observe(sec,[row(1,sec*10)],1,8,True)
        t.launched(4)
        t.observe(6,[row(2,1)],1,8,True)
        self.assertFalse(t.waiting_for_trial())
        t.ceiling=2
        t.observe(8,[row(2,3)],1,12,True)
        self.assertEqual(t.admission_limit(12),12)


class BrowserCaptureTests(unittest.TestCase):
    def test_real_browser_canvas_and_overlay(self):
        """Optional real Chromium smoke test. Requires installed browser binaries."""
        import os
        import tempfile
        from pathlib import Path
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest('Playwright unavailable')
        with sync_playwright() as pw:
            binary=os.getenv('RENDERFARM_TEST_CHROMIUM') or pw.chromium.executable_path
            if not Path(binary).is_file():
                self.skipTest('Chromium binary is not installed')
            browser=pw.chromium.launch(executable_path=binary,headless=True,chromium_sandbox=False)
            try:
                page=browser.new_page(viewport={'width':64,'height':64})
                capture=FrameCapture(page,args())
                capture.install()
                with tempfile.TemporaryDirectory() as temp:
                    source=Path(temp)/'canvas.html'
                    source.write_text('<style>body{margin:0;overflow:hidden}canvas{display:block}</style>'
                        '<canvas width="64" height="64"></canvas><script>'
                        'const c=document.querySelector("canvas").getContext("2d");'
                        'c.fillStyle="red";c.fillRect(0,0,64,64);</script>')
                    page.goto(source.as_uri())
                    result=capture.capture()
                    self.assertEqual(capture.actual,'canvas')
                    with Image.open(io.BytesIO(result)) as image:
                        self.assertGreater(image.getpixel((32,32))[0],240)
                    page.evaluate("document.body.insertAdjacentHTML('beforeend','<div style=\"position:fixed;inset:0;background:blue\"></div>')")
                    result=capture.capture()
                    self.assertEqual(capture.actual,'screenshot')
                    with Image.open(io.BytesIO(result)) as image:
                        self.assertGreater(image.getpixel((32,32))[2],240)
            finally:
                browser.close()
