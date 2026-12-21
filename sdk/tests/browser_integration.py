"""Optional real-browser SDK -> V2.2 backend smoke test."""
import json, os, urllib.request
from playwright.sync_api import sync_playwright
backend=os.environ.get('BOTPRINT_BACKEND','http://127.0.0.1:8010'); demo=os.environ.get('BOTPRINT_DEMO','http://localhost:5174')
def request(path,payload=None):
 req=urllib.request.Request(backend+path,data=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'} if payload is not None else {})
 with urllib.request.urlopen(req,timeout=10) as response:return json.load(response)
assert request('/api/health')['model_available'] is True
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True); page=browser.new_page(viewport={'width':1280,'height':900}); errors=[]; page.on('pageerror',lambda e:errors.append(str(e))); page.goto(demo); page.wait_for_function('typeof BotPrint === "object"')
 assert page.locator('#start').is_disabled(); page.locator('#consent').check(); page.locator('#start').click(); page.mouse.move(300,300); page.wait_for_timeout(70); page.mouse.move(400,350)
 page.locator('[data-screen="catalog"]').click(); page.get_by_role('button',name='Notebook',exact=True).click(); page.locator('[data-screen="practice"]').click(); page.get_by_label('Fictional typing practice').press_sequentially('Weather is sunny',delay=40); page.mouse.wheel(0,600); page.wait_for_timeout(400); page.locator('#finish').click(); page.wait_for_function('BotPrint.getStatus().status === "ended"')
 sid=page.evaluate('BotPrint.getStatus().sessionId'); detail=request('/api/sessions/'+sid); assert detail['events']>=7 and detail['detection']['outcome'] in {'Human','Individual Bot','Coordinated Bot','Inconclusive'}; assert page.evaluate('BotPrint.getStatus().delivered')>0 and not errors,errors
 print('Real browser SDK -> backend passed:',sid,detail['events'],detail['detection']['outcome']); browser.close()
