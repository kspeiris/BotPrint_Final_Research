import asyncio, json, random, time, hashlib, sys
from pathlib import Path
from playwright.async_api import async_playwright
from research_engine.service import ResearchService

out=Path('validation')/sys.argv[1]
out.mkdir()
svc=ResearchService(db_path=out/'events.sqlite')
digest=lambda: hashlib.sha256(svc.model_path.read_bytes()).hexdigest()
sha=digest()
assert sha=='06dbd82677b13b664720e3b65bbdc3e6d2c3bc525399ea1034d44b91ab8baeaf'
origin='http://localhost:5174'
plan=[]
for pair in range(12):
    for sync in (pair%2,1-pair%2):
        for i in range(5):
            plan.append(dict(pair=pair,profile=['Fast','Random','Mimic'][pair%3],
                seed=72942361970000+pair*5+i,group=f'{pair}-{sync}',sync=sync,
                mechanism='five-party barrier' if sync else 'independent',
                truth='Coordinated Bot' if sync else 'Individual Bot',
                status='pending',checkpoints=[],sid=None))
def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2))
async def run(browser,r,gate):
    rng=random.Random(r['seed'])
    ctx=await browser.new_context()
    page=await ctx.new_page()
    page.set_default_timeout(5000)
    async def route(req):
        path=req.request.url
        if path==origin+'/api/events':
            return await req.fulfill(json=svc.ingest(req.request.post_data_json['events']))
        if path==origin+'/':
            return await req.fulfill(content_type='text/html',body='<button>Step</button><textarea data-botprint-typing="true"></textarea><script src="/sdk.js" data-site-id="demo-website"></script>')
        if path==origin+'/sdk.js':
            return await req.fulfill(path='sdk/dist/botprint.js',content_type='application/javascript')
        await req.abort()
    try:
        await page.route('**/*',route)
        await page.goto(origin+'/')
        r['sid']=await page.evaluate("BotPrint.start({consent:true,endpoint:location.origin+'/api/events'}).sessionId")
        await asyncio.sleep(rng.random()*.65)
        for j in range(5):
            delay=[rng.uniform(.01,.035),rng.uniform(.03,.23),rng.triangular(.09,.36,.16)][r['pair']%3]
            await asyncio.sleep(delay)
            cp=dict(arrive=time.time_ns()/1e6)
            r['checkpoints'].append(cp)
            if r['sync']:
                await asyncio.wait_for(gate.wait(),10)
            cp['release']=time.time_ns()/1e6
            await page.click('button')
        await page.focus('textarea')
        for _ in range(7):
            await asyncio.sleep([.018,rng.uniform(.025,.14),rng.triangular(.055,.2,.095)][r['pair']%3])
            await page.keyboard.press('a')
        r['receipt']=await page.evaluate('BotPrint.finish()')
        r['status']='finished'
    except Exception as exc:
        r['status']='failed'
        r['error']=str(exc)
    finally:
        await ctx.close()
async def main():
    save('manifest.json',plan)
    async with async_playwright() as p:
        browser=await p.chromium.launch()
        save('environment.json',dict(chromium=browser.version,sha256=sha,python=sys.version))
        for n in range(0,120,5):
            gate=asyncio.Barrier(5)
            await asyncio.gather(*(run(browser,r,gate) for r in plan[n:n+5]))
            save('manifest.json',plan)
            print(n+5,sum(r['status']=='failed' for r in plan),flush=True)
        await browser.close()
    save('predictions.json',svc.detect_batch(sorted(svc.sessions)))
    assert sha==digest()
asyncio.run(main())
