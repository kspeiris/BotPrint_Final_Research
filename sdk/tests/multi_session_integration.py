"""Consented local browser workloads. Workload names are not ground truth labels."""
import argparse
import asyncio
import json
import os
import time
import urllib.request
from playwright.async_api import async_playwright

BACKEND = os.getenv('BOTPRINT_BACKEND', 'http://127.0.0.1:8010')
DEMO = os.getenv('BOTPRINT_DEMO', 'http://localhost:5174')


def api(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BACKEND + path, data=data,
                                 headers={'Content-Type': 'application/json'} if data else {})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


async def _session(browser, index, mode):
    context = await browser.new_context(viewport={'width': 1280, 'height': 900})
    page = await context.new_page()
    errors, deliveries, captures = [], [], []
    intervals = {'ClickIntervalMs': [], 'InterKeyIntervalMs': []}
    page.on('pageerror', lambda error: errors.append(str(error)))

    async def capture(response):
        if '/api/events' not in response.url:
            return
        request = response.request
        raw = request.post_data_buffer or b''
        try:
            body = await response.body()
        except Exception:
            body = b''
        try:
            events = json.loads(raw).get('events', [])
            count = len(events)
            for event in events:
                for key in intervals:
                    value = event.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        intervals[key].append(value)
        except (ValueError, TypeError, AttributeError):
            count = None
        # Timing is from Chromium network events; null if timing is unavailable.
        timing = request.timing
        end = timing.get('responseEnd')
        latency = end if isinstance(end, (int, float)) and end >= 0 else None
        deliveries.append({'status': response.status, 'request_body_bytes': len(raw),
                           'response_body_bytes': len(body), 'events_in_batch': count,
                           'ack_latency_ms': latency})

    page.on('response', lambda response: captures.append(asyncio.create_task(capture(response))))
    try:
        await page.goto(DEMO)
        await page.wait_for_function('typeof BotPrint === "object"')
        await page.locator('#consent').check()
        await page.locator('#start').click()
        started = time.perf_counter()
        delay = 45 if mode == 'similar' else 25 + (index % 5) * 31
        for name in ('catalog', 'details', 'practice'):
            await page.locator('[data-screen="'+name+'"]').click()
            await page.wait_for_timeout(delay)
        await page.get_by_label('Fictional typing practice').press_sequentially(
            'sunny fictional weather', delay=delay)
        for _ in range(4):
            await page.locator('[data-screen="catalog"]').click()
            await page.wait_for_timeout(delay)
            await page.locator('[data-screen="practice"]').click()
            await page.wait_for_timeout(delay)
        await page.mouse.wheel(0, 500)
        await page.locator('#finish').click()
        await page.wait_for_function('BotPrint.getStatus().status === "ended"', timeout=30000)
        status = await page.evaluate('BotPrint.getStatus()')
        if captures:
            await asyncio.gather(*captures)
        sid = status['sessionId']
        detail = await asyncio.to_thread(api, '/api/sessions/'+sid)
        result = {'session_id': sid, 'mode': mode, 'events': detail['events'],
                  'delivered': status['delivered'], 'dropped': status['dropped'],
                  'outcome': detail['detection']['outcome'], 'network': deliveries,
                  'interval_features_ms': {k: {'count': len(v), 'mean': sum(v)/len(v) if v else None}
                                           for k, v in intervals.items()},
                  'page_errors': errors, 'interaction_start_monotonic': started,
                  'interaction_end_monotonic': time.perf_counter()}
        assert status['delivered'] > 0 and not errors and deliveries and all(
            r['status'] == 200 for r in deliveries), result
        return result
    finally:
        await context.close()


async def _run(counts, workloads):
    assert (await asyncio.to_thread(api, '/api/health'))['model_available']
    runs = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            for workload in workloads:
                for count in counts:
                    started = time.perf_counter()
                    tasks = [_session(browser, i, 'similar' if i < count//2 else 'dissimilar')
                             for i in range(count)]
                    if workload == 'concurrent':
                        rows = await asyncio.gather(*tasks)
                    else:
                        rows = [await task for task in tasks]
                    overlap = max(0, min(r['interaction_end_monotonic'] for r in rows) -
                                  max(r['interaction_start_monotonic'] for r in rows)) * 1000
                    t = time.perf_counter()
                    detected = (await asyncio.to_thread(api, '/api/detect/batch',
                                {'session_ids': [r['session_id'] for r in rows]}))['results']
                    batch_ms = (time.perf_counter()-t)*1000
                    by_id = {r['SessionId']: r for r in detected}
                    for row in rows:
                        row['batch_detection'] = by_id[row['session_id']]
                        row['eligible'] = by_id[row['session_id']]['outcome'] != 'Inconclusive'
                    # Backend candidate endpoint is global: restrict it to this workload.
                    ids = {r['session_id'] for r in rows}
                    candidates = [c for c in (await asyncio.to_thread(
                        api, '/api/coordination/candidates'))['candidates']
                        if c.get('SessionId') in ids]
                    assignments = [{'session_id': r['session_id'], 'mode': r['mode'],
                                    'candidate_group_id': r['batch_detection'].get('candidate_group_id'),
                                    'evidence_score': r['batch_detection'].get('coordination_evidence_score'),
                                    'evidence_available': r['batch_detection'].get('evidence_available'),
                                    'feature_eligible': r['eligible'],
                                    'interval_features_ms': r['interval_features_ms']} for r in rows]
                    comparison = {}
                    for mode in ('similar', 'dissimilar'):
                        subset = [a for a in assignments if a['mode'] == mode]
                        scores = [a['evidence_score'] for a in subset
                                  if isinstance(a['evidence_score'], (int, float))]
                        comparison[mode] = {
                            'sessions': len(subset),
                            'feature_eligible': sum(a['feature_eligible'] for a in subset),
                            'candidate_assigned': sum(bool(a['candidate_group_id']) for a in subset),
                            'mean_evidence_score': sum(scores)/len(scores) if scores else None,
                            'mean_intervals_ms': {
                                key: (sum(vals)/len(vals) if vals else None)
                                for key in ('ClickIntervalMs', 'InterKeyIntervalMs')
                                for vals in [[a['interval_features_ms'][key]['mean'] for a in subset
                                              if a['interval_features_ms'][key]['mean'] is not None]]}}
                    runs.append({'workload': workload, 'count': count, 'sessions': rows,
                                 'batch_ms': batch_ms, 'total_ms': (time.perf_counter()-started)*1000,
                                 'interaction_overlap_ms': overlap, 'eligible': sum(r['eligible'] for r in rows),
                                 'candidate_count': len(candidates), 'candidate_assignments': assignments,
                                 'workload_comparison': comparison,
                                 'outcomes': {k: sum(r['batch_detection']['outcome'] == k for r in rows)
                                              for k in ('Human', 'Individual Bot', 'Coordinated Bot', 'Inconclusive')}})
        finally:
            await browser.close()
    return {'kind': 'actual_browser_multi_session', 'runs': runs,
            'method': {'workloads': list(workloads), 'counts': list(counts),
                       'overlap': 'intersection of observed interaction windows; 0 means no common overlap',
                       'network_bytes': 'HTTP request/response body bytes, excluding headers',
                       'ack_latency': 'Chromium request start to response end'},
            'limitations': ['Model outputs and candidate assignments are not ground truth',
                            'Candidate endpoint is global; assignments are scoped by session ID',
                            'Null network timing indicates Chromium did not expose that metric']}


def run(counts=(5, 10, 20), workloads=('sequential', 'concurrent')):
    """Preserves parent run(counts) API; adds both workload types by default."""
    return asyncio.run(_run(counts, workloads))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--counts', default='5,10,20')
    args = parser.parse_args()
    print(json.dumps(run(tuple(int(x) for x in args.counts.split(','))), indent=2))
