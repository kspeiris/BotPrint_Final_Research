/* BotPrint SDK 0.1.0 — local research collector; no bot classification. */
(function (window) {
  'use strict';
  if (window.BotPrint) return;
  const VERSION = '0.1.0', SCHEMA = 'botprint.events.v1';
  const script = document.currentScript;
  const defaults = { siteId: script?.dataset.siteId, endpoint: script?.dataset.endpoint || 'http://localhost:8010/api/events' };
  const safeId = /^[A-Za-z0-9_-]{1,64}$/;
  const loopback = new Set(['localhost', '127.0.0.1']);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const round = v => Math.round(v * 1000) / 1000;
  const uuid = () => window.crypto.randomUUID();
  let cfg, status = 'idle', sessionId = null, started = 0, seq = 0, page = null;
  let queue = [], dropped = 0, delivered = 0, lastError = null, timer = null, pending = null, generation = 0;
  let listeners = [], lastMove, lastClick, lastScroll, lastKey, lastInteraction, counts, endEventId, suspended = false, retryAt = 0, failures = 0;
  function snapshot() { return Object.freeze({ version: VERSION, schema: SCHEMA, status, sessionId, page, queued: queue.length, delivered, dropped, lastError }); }
  function notify() { try { window.dispatchEvent(new CustomEvent('botprint:status', {detail: snapshot()})); } catch (_) {} }
  function config(options = {}) {
    const siteId = options.siteId ?? defaults.siteId;
    if (typeof siteId !== 'string' || !safeId.test(siteId)) throw Error('A valid siteId is required.');
    const endpoint = new URL(options.endpoint ?? defaults.endpoint);
    if (!loopback.has(endpoint.hostname) || !['http:','https:'].includes(endpoint.protocol) || endpoint.username || endpoint.password || endpoint.search || endpoint.hash || !['/api/events','/api/v1/events'].includes(endpoint.pathname)) throw Error('Use a local BotPrint events endpoint.');
    const pages = options.pages ?? ['home'];
    if (!Array.isArray(pages) || !pages.length || pages.length > 100 || pages.some(p => typeof p !== 'string' || !safeId.test(p))) throw Error('pages must contain approved logical screen IDs.');
    const initialPage = options.initialPage ?? pages[0];
    if (!pages.includes(initialPage)) throw Error('initialPage must be allowlisted.');
    const integer = (name, fallback, lo, hi) => { const v = options[name] ?? fallback; if (!Number.isInteger(v) || v < lo || v > hi) throw Error('Invalid '+name); return v; };
    return Object.freeze({ siteId, endpoint: endpoint.href, pages: Object.freeze([...new Set(pages)]), initialPage,
      mouseSampleMs: integer('mouseSampleMs', 50, 16, 1000), flushIntervalMs: integer('flushIntervalMs', 2000, 250, 30000),
      batchSize: integer('batchSize', 50, 1, 100), maxQueue: integer('maxQueue', 1000, 102, 5000) });
  }
  function event(type, fields = {}, lifecycle = false) {
    if (status !== 'active' && !(lifecycle && status === 'ending')) return null;
    const now = performance.now();
    // Reserve one buffer slot for the end marker; never evict an unacknowledged event.
    if (queue.length >= cfg.maxQueue - (type === 'session_end' ? 0 : 1)) { dropped++; return null; }
    const e = { EventID: uuid(), SessionID: sessionId, SiteID: cfg.siteId, CollectorVersion: VERSION, SchemaVersion: SCHEMA,
      EventSequence: ++seq, EventType: type, Timestamp: new Date().toISOString(), ElapsedMs: round(now - started),
      IdleMs: round(now - lastInteraction), Page: page, ...fields };
    queue.push(e);
    if (['mousemove','click','scroll','keypress'].includes(type)) lastInteraction = now;
    if (queue.length >= cfg.batchSize && !pending && !suspended) void flush(false).catch(()=>{});
    return e.EventID;
  }
  function privateTarget(target) { return target instanceof Element && !!target.closest('[data-botprint-ignore],input[type=password],input[type=email],input[type=tel],input[autocomplete*=password],input[autocomplete*=cc-]'); }
  function listen(target, type, fn, options) { target.addEventListener(type, fn, options); listeners.push(()=>target.removeEventListener(type, fn, options)); }
  function clearListeners() { listeners.splice(0).forEach(fn=>fn()); clearInterval(timer); timer=null; }
  function install() {
    listen(document,'pointermove', e=>{
      if (status !== 'active' || document.hidden || e.pointerType !== 'mouse' || privateTarget(e.target)) return;
      const t=performance.now(); if (lastMove && t-lastMove.t < cfg.mouseSampleMs) return;
      const x=round(e.clientX), y=round(e.clientY), dt=lastMove?t-lastMove.t:0;
      const dx=lastMove?x-lastMove.x:0, dy=lastMove?y-lastMove.y:0, speed=dt>0?Math.hypot(dx,dy)*1000/dt:0;
      counts.mouse++; event('mousemove',{X:x,Y:y,DX:round(dx),DY:round(dy),Speed:round(speed),Acceleration:dt>0&&lastMove?round((speed-lastMove.speed)*1000/dt):0});
      lastMove={t,x,y,speed};
    },{passive:true});
    listen(document,'click',e=>{
      if (status !== 'active' || document.hidden || privateTarget(e.target) || e.target?.closest?.('[data-botprint-control]')) return;
      const t=performance.now(); counts.click++; event('click',{X:round(e.clientX),Y:round(e.clientY),ClickIntervalMs:lastClick===null?null:round(t-lastClick),ClickCount:counts.click}); lastClick=t;
    },{passive:true});
    listen(window,'scroll',()=>{
      if (status !== 'active' || document.hidden) return;
      const t=performance.now(), y=window.scrollY, dt=t-lastScroll.t, dy=y-lastScroll.y; if (!dy || dt<=0) return;
      counts.scroll++; event('scroll',{ScrollDelta:round(dy),ScrollSpeed:round(Math.abs(dy)*1000/dt),ScrollCount:counts.scroll}); lastScroll={t,y};
    },{passive:true});
    listen(document,'keydown',e=>{
      // Explicit fictional-input opt-in; no key value, code, clipboard or form contents are stored.
      if (status !== 'active' || document.hidden || e.repeat || e.isComposing || privateTarget(e.target) || !(e.target instanceof Element) || !e.target.matches('input[data-botprint-typing="true"][type="text"],textarea[data-botprint-typing="true"]')) return;
      const t=performance.now(); const category=e.key==='Backspace'||e.key==='Delete'?'correction':e.key.length===1?'printable':'special';
      counts.key++; event('keypress',{KeyCategory:category,InterKeyIntervalMs:lastKey===null?null:round(t-lastKey),TypingCount:counts.key}); lastKey=t;
    },{passive:true});
    listen(document,'visibilitychange',()=>{ if(status!=='active')return; lastMove=null;lastKey=null;lastScroll={t:performance.now(),y:window.scrollY};event('visibility',{Visibility:document.hidden?'hidden':'visible'}); if(document.hidden)void flush(false).catch(()=>{}); });
    listen(window,'pagehide',()=>{ if(status==='active'){event('visibility',{Visibility:'hidden'}); void flush(false,true).catch(()=>{});} });
    timer=setInterval(()=>void flush(false).catch(()=>{}),cfg.flushIntervalMs);
  }
  async function sendBatch(batch) {
    const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),5000);
    try {
      const r=await fetch(cfg.endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({schema:SCHEMA,events:batch}),credentials:'omit',cache:'no-store',signal:controller.signal,keepalive:true});
      const body=await r.json();
      if(!r.ok) throw Error(`Backend HTTP ${r.status}: ${body.error||'request rejected'}`);
      const ids=new Set(body.acknowledged);
      if(!Array.isArray(body.acknowledged)||batch.some(e=>!ids.has(e.EventID))) throw Error('Incomplete acknowledgement');
    } finally { clearTimeout(timeout); }
  }
  async function flush(force=true, keepalive=false) {
    if (!cfg || status==='withdrawn' || status==='idle' || !queue.length) return snapshot();
    if (!force && performance.now()<retryAt) return snapshot();
    if (pending) { await pending; return force && queue.length?flush(true):snapshot(); }
    const ownGeneration=generation;
    pending=(async()=>{
      do {
        // JSON stays below the keepalive size limit, including UTF-8 overhead (all fields ASCII).
        const batch=queue.slice(0,cfg.batchSize); while(batch.length>1&&JSON.stringify({schema:SCHEMA,events:batch}).length>48000)batch.pop();
        try { await sendBatch(batch); if(ownGeneration!==generation)return; queue.splice(0,batch.length); delivered+=batch.length; lastError=null;failures=0;retryAt=0; }
        catch(err){if(ownGeneration===generation){lastError=String(err.message||err);failures++;retryAt=performance.now()+Math.min(30000,1000*2**Math.min(failures,5));}throw err;}
      } while(force && !keepalive && queue.length && ownGeneration===generation);
    })();
    try { await pending; } finally { pending=null; if(status==='ending'&&!queue.length&&endEventId){status='ended';clearListeners();}notify(); }
    return snapshot();
  }
  function start(options={}) {
    if(options.consent!==true)throw Error('Explicit consent is required before collection.');
    if(status==='active'||status==='ending'||pending)throw Error('Finish or withdraw the previous session first.');
    if(!loopback.has(location.hostname)||!window.isSecureContext||!window.crypto?.randomUUID)throw Error('Run on an authorised localhost page in a secure browser context.');
    cfg=config(options); generation++; sessionId=uuid(); started=performance.now();seq=0;page=cfg.initialPage;queue=[];dropped=0;delivered=0;lastError=null;retryAt=0;failures=0;endEventId=null;suspended=false;
    lastMove=null;lastClick=null;lastKey=null;lastScroll={t:started,y:window.scrollY};lastInteraction=started;counts={mouse:0,click:0,scroll:0,key:0,nav:0};status='active';
    event('session_start'); install();notify();return snapshot();
  }
  function navigate(next) {
    if(status!=='active')throw Error('No active session.');
    if(!cfg.pages.includes(next))throw Error('Screen is not allowlisted.');
    if(next===page)return snapshot();
    const prev=page;page=next;counts.nav++;event('navigation',{PreviousPage:prev,NavigationCount:counts.nav});lastMove=null;lastKey=null;lastScroll={t:performance.now(),y:window.scrollY};notify();return snapshot();
  }
  async function finish() {
    if(status==='ended')return snapshot();
    if(status!=='active'&&status!=='ending')throw Error('No active session.');
    if(status==='active') {
      status='ending';clearListeners();suspended=true;
      endEventId=event('session_end',{SessionDurationMs:round(performance.now()-started),TotalMouseSamples:counts.mouse,TotalClicks:counts.click,TotalScrolls:counts.scroll,TotalTypingEvents:counts.key,TotalNavigations:counts.nav,DroppedEvents:dropped},true);
      suspended=false;
      if(!endEventId)throw Error('End marker could not be queued.');
    }
    await flush(true);return snapshot();
  }
  function withdraw() { clearListeners();generation++;queue=[];status='withdrawn';lastError=null;notify();return snapshot(); }
  window.BotPrint=Object.freeze({version:VERSION,schema:SCHEMA,start,navigate,flush:()=>flush(true),finish,withdraw,getStatus:snapshot});
})(window);
