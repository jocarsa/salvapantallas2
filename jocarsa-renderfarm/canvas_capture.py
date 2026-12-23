"""Conservative full-viewport 2D canvas capture, with screenshot fallback."""
import base64
import io
import statistics
import time

# Record context type without creating a context or interfering with WebGL.
INIT_SCRIPT = """(() => {
  const contexts = new WeakMap();
  const original = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, ...args) {
    const result = original.call(this, type, ...args);
    if (result) contexts.set(this, {type, context:result});
    return result;
  };
  Object.defineProperty(window, '__renderfarmCaptureContext', {
    value: canvas => contexts.get(canvas), configurable: true
  });
})()"""

CAPTURE_SCRIPT = r"""({width,height,quality,strict}) => {
  const candidates = Array.from(document.querySelectorAll('canvas'));
  if (candidates.length !== 1) return null;
  const canvas = candidates[0];
  const info = window.__renderfarmCaptureContext?.(canvas);
  // Never read a WebGL backbuffer after the compositor has cleared it.
  if (!info || info.type !== '2d') return null;
  if (canvas.width !== width || canvas.height !== height) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.left !== 0 || rect.top !== 0 || rect.width !== width || rect.height !== height) return null;
  const styles = [document.documentElement, document.body, canvas].map(el => getComputedStyle(el));
  if (strict) {
    if (canvas.parentElement !== document.body) return null;
    if (document.body.scrollWidth !== width || document.body.scrollHeight !== height) return null;
    for (const element of document.body.children)
      if (element !== canvas && !['SCRIPT','STYLE','TEMPLATE','LINK','META','NOSCRIPT'].includes(element.tagName)) return null;
    if (Array.from(document.body.childNodes).some(n => n.nodeType === 3 && n.textContent.trim())) return null;
    for (const element of [document.documentElement, document.body, canvas]) {
      const s = getComputedStyle(element);
      if (s.opacity !== '1' || s.visibility !== 'visible' || s.filter !== 'none' ||
          s.transform !== 'none' || s.mixBlendMode !== 'normal' || s.clipPath !== 'none' ||
          s.maskImage !== 'none' || s.backgroundImage !== 'none' || s.boxShadow !== 'none' ||
          s.borderRadius !== '0px' || s.backdropFilter !== 'none') return null;
      if (['Top','Right','Bottom','Left'].some(side => parseFloat(s['border'+side+'Width']))) return null;
      if (['::before','::after'].some(p => !['none','normal'].includes(getComputedStyle(element,p).content))) return null;
    }
  }
  // 2D canvases with alpha require composition onto the same solid backgrounds.
  // Alpha-disabled canvases can be exported directly.
  let target=canvas;
  if (info.context.getContextAttributes?.().alpha !== false) {
    let scratch=window.__renderfarmCaptureScratch;
    if (!scratch || scratch.width!==width || scratch.height!==height) {
      scratch=document.createElement('canvas'); scratch.width=width; scratch.height=height;
      window.__renderfarmCaptureScratch=scratch;
    }
    const ctx=scratch.getContext('2d',{alpha:false});
    ctx.fillStyle='#fff'; ctx.fillRect(0,0,width,height);
    for(const style of styles) {
      ctx.fillStyle=style.backgroundColor;
      ctx.fillRect(0,0,width,height);
    }
    ctx.drawImage(canvas,0,0);
    target=scratch;
  }
  const value=target.toDataURL('image/jpeg',quality/100);
  return value.startsWith('data:image/jpeg;base64,') ? value.split(',')[1] : null;
}"""


def similar_frames(reference, candidate):
    """Check that the fast route matches the composited viewport."""
    from PIL import Image, ImageChops, ImageStat
    with Image.open(io.BytesIO(reference)) as a, Image.open(io.BytesIO(candidate)) as b:
        if a.size != b.size:
            return False
        # Compare full resolution on the occasional verification frame.
        delta = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
        stat = ImageStat.Stat(delta)
        return max(stat.mean) <= 3 and max(stat.rms) <= 12


class FrameCapture:
    def __init__(self, page, args):
        self.page, self.args = page, args
        self.mode = getattr(args, 'capture', 'auto')
        self.actual = 'screenshot'
        self.index = 0
        self.canvas_times=[]
        self.screenshot_times=[]
        self.disabled = self.mode == 'screenshot'

    def install(self):
        if not self.disabled:
            try:
                self.page.add_init_script(INIT_SCRIPT)
            except Exception:
                self.disabled = True

    def screenshot(self):
        return self.page.screenshot(type='jpeg', quality=self.args.jpeg_quality, timeout=30000)

    def capture(self):
        self.index += 1
        if not self.disabled:
            try:
                started=time.perf_counter()
                encoded = self.page.evaluate(CAPTURE_SCRIPT, dict(width=self.args.width,
                    height=self.args.height, quality=self.args.jpeg_quality, strict=self.mode=='auto'))
                if not encoded:
                    raise ValueError('Not a compatible full-viewport 2D canvas')
                frame = base64.b64decode(encoded, validate=True)
                if not frame.startswith(b'\xff\xd8'):
                    raise ValueError('Invalid JPEG')
                canvas_elapsed=time.perf_counter()-started
                if self.mode == 'auto' and (self.index <= 4 or self.index % 120 == 0):
                    started=time.perf_counter()
                    reference = self.screenshot()
                    screenshot_elapsed=time.perf_counter()-started
                    if not similar_frames(reference, frame):
                        self.disabled = True
                        self.actual = 'screenshot'
                        print('Capture: viewport differs from canvas; using screenshots', flush=True)
                        return reference
                    if 2 <= self.index <= 4:
                        self.canvas_times.append(canvas_elapsed)
                        self.screenshot_times.append(screenshot_elapsed)
                    if self.index==4 and statistics.median(self.canvas_times)>statistics.median(self.screenshot_times)*1.10:
                        self.disabled=True
                        self.actual='screenshot'
                        print('Capture: screenshots measured faster; using screenshots',flush=True)
                        return reference
                if self.actual != 'canvas':
                    print('Capture: direct 2D canvas', flush=True)
                self.actual = 'canvas'
                return frame
            except Exception as exc:
                self.disabled = True
                self.actual = 'screenshot'
                print(f'Capture: using screenshots ({exc})', flush=True)
        return self.screenshot()
