"""Real Chromium integration; start `npm run start:live` first."""
import json, pathlib, urllib.request
from playwright.sync_api import sync_playwright

ROOT=pathlib.Path(__file__).resolve().parents[2]
def post(path,body):
    request=urllib.request.Request('http://127.0.0.1:8010'+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=10) as response:return json.load(response)
with sync_playwright() as playwright:
    browser=playwright.chromium.launch(headless=True)
    demo=browser.new_page(); demo.goto('http://localhost:5174'); demo.locator('#consent').check(); demo.locator('#start').click()
    for screen in ('catalog','details','catalog','details','catalog','practice'):
        demo.locator(f'[data-screen="{screen}"]').click(); demo.wait_for_timeout(60)
    demo.get_by_label('Fictional typing practice').press_sequentially('sunny fictional weather',delay=45)
    demo.locator('#finish').click(); demo.wait_for_function('BotPrint.getStatus().status === "ended"')
    sid=demo.evaluate('BotPrint.getStatus().sessionId')
    detected=post('/api/detect/session',{'SessionId':sid})
    assert detected['outcome'] in ('Human','Individual Bot','Coordinated Bot'),detected
    batch=post('/api/detect/batch',{'session_ids':[sid]})
    assert batch['results'][0]['SessionId']==sid
    dashboard=browser.new_page(); dashboard.goto('http://localhost:5173'); dashboard.get_by_role('button',name='View live data').click(); dashboard.get_by_text('Backend connected').first.wait_for()
    dashboard.get_by_role('button',name='Refresh').click(); dashboard.get_by_text('Actual local backend data').first.wait_for()
    path=ROOT/'benchmarks/dashboard';path.mkdir(parents=True,exist_ok=True)
    dashboard.screenshot(path=str(path/'live_overview.png'),full_page=True)
    dashboard.get_by_title(sid).first.wait_for(); dashboard.locator('a[href="#sessions"]').click(); dashboard.get_by_title(sid).first.click()
    dashboard.get_by_text('Measured model inputs').wait_for(); assert dashboard.get_by_text('ClickIntervalMs_mean').count()>0
    dashboard.locator('[data-action="close-drawer"]').last.click(); dashboard.locator('a[href="#coordination"]').click()
    dashboard.get_by_text('Analysis diagnostics').first.wait_for()
    dashboard.locator('a[href="#performance"]').click()
    dashboard.get_by_text('Phase 4C runtime comparison').first.wait_for()
    dashboard.get_by_text('Measured whole-pipeline timings').first.wait_for()
    dashboard.screenshot(path=str(path/'live_dashboard.png'),full_page=True)
    print(json.dumps({'session_id':sid,'prediction':detected['outcome'],'screenshot':str(path/'live_dashboard.png')}))
    browser.close()
