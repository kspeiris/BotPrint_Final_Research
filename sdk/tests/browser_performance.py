"""Measure SDK overhead on the same demo page in Chromium."""
import gzip
import json
import os
import pathlib
import statistics
import subprocess
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEMO = os.getenv('BOTPRINT_DEMO', 'http://localhost:5174')


def summary(values):
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return {'count': n, 'mean': statistics.mean(values), 'median': statistics.median(values),
            'sd': statistics.stdev(values) if n > 1 else 0, 'minimum': values[0],
            'maximum': values[-1], 'p95': values[min(n-1, int(.95*n))]}


def _metrics(cdp):
    try:
        data = {x['name']: x['value'] for x in cdp.send('Performance.getMetrics')['metrics']}
        return data.get('TaskDuration'), data.get('JSHeapUsedSize')
    except Exception:
        return None, None


def run(repeats=30, warmup=3):
    if repeats < 30 or warmup < 1:
        raise ValueError('requires >=30 measured repetitions and warmup')
    bundle = (ROOT/'sdk/dist/botprint.js').read_bytes()
    sizes = {'raw': len(bundle), 'gzip': len(gzip.compress(bundle)), 'brotli': None}
    try:
        import brotli
        sizes['brotli'] = len(brotli.compress(bundle))
    except ImportError:
        result = subprocess.run(['node', '-e',
            "const z=require('node:zlib');let b=[];process.stdin.on('data',x=>b.push(x));process.stdin.on('end',()=>process.stdout.write(z.brotliCompressSync(Buffer.concat(b),{params:{[z.constants.BROTLI_PARAM_QUALITY]:11}})))"],
            input=bundle, capture_output=True, check=False)
        if result.returncode == 0:
            sizes['brotli'] = len(result.stdout)
    samples = {mode: {k: [] for k in ('interaction_ms', 'cpu_task_ms', 'heap_delta_bytes', 'sdk_init_ms')}
               for mode in ('enabled', 'disabled')}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for i in range(repeats + warmup):
            for mode in (('enabled', 'disabled') if i % 2 else ('disabled', 'enabled')):
                context = browser.new_context(viewport={'width': 1280, 'height': 900})
                page = context.new_page()
                if mode == 'disabled':
                    page.route('**/sdk/botprint.js', lambda route: route.abort())
                page.goto(DEMO)
                page.wait_for_load_state('networkidle')
                if mode == 'enabled':
                    page.wait_for_function('typeof BotPrint === "object"')
                cdp = context.new_cdp_session(page)
                try:
                    cdp.send('Performance.enable')
                except Exception:
                    pass
                cpu0, heap0 = _metrics(cdp)
                init = None
                if mode == 'enabled':
                    page.locator('#consent').check()
                    init = page.evaluate('''() => {
                        const t=performance.now(); document.querySelector('#start').click();
                        return performance.now()-t;
                    }''')
                started = page.evaluate('performance.now()')
                for name in ('catalog', 'details', 'practice', 'catalog', 'practice'):
                    page.locator('[data-screen="'+name+'"]').click()
                    page.wait_for_timeout(45)
                page.get_by_label('Fictional typing practice').press_sequentially('sunny fictional weather', delay=45)
                page.mouse.wheel(0, 500)
                page.wait_for_timeout(60)
                duration = page.evaluate('performance.now()') - started
                cpu1, heap1 = _metrics(cdp)
                if i >= warmup:
                    row = samples[mode]
                    row['interaction_ms'].append(duration)
                    if init is not None:
                        row['sdk_init_ms'].append(init)
                    if cpu0 is not None and cpu1 is not None:
                        row['cpu_task_ms'].append((cpu1-cpu0)*1000)
                    if heap0 is not None and heap1 is not None:
                        row['heap_delta_bytes'].append(heap1-heap0)
                context.close()
        browser.close()
    return {'kind': 'actual_browser_performance', 'bundle_bytes': sizes,
            'method': {'page': DEMO, 'repeats': repeats, 'warmup': warmup, 'same_page': True,
                       'enabled': 'consented SDK', 'disabled': 'SDK script blocked',
                       'cpu': 'Chromium CDP Performance.TaskDuration',
                       'memory': 'Chromium CDP Performance.JSHeapUsedSize'},
            'measurements': {mode: {k: summary(v) for k, v in fields.items()}
                             for mode, fields in samples.items()},
            'limitations': ['Wall time includes deliberate pacing and browser scheduling',
                            'CDP CPU and memory estimates are null when unavailable',
                            'Fictional typing only; typed content is not transmitted']}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
