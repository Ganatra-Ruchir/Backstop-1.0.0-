// Independent static research UI, synthetic browser session only.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch();
 try {
  const context=await browser.newContext({viewport:{width:1440,height:900},reducedMotion:'reduce'});
  const p=await context.newPage(), errors=[], external=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.route(/^https?:\/\//,r=>{external.push(r.request().url());return r.abort();});
  await p.goto(pathToFileURL(path.resolve(__dirname,'../web/index.html')).href);
  await p.locator('#budget-table tr').last().waitFor({state:'attached'});
  const data=JSON.parse(await p.locator('#evaluation-data').textContent());
  assert.equal(await p.locator('body').evaluate(el=>getComputedStyle(el).backgroundColor),'rgb(243, 233, 228)','Champagne canvas');
  assert.equal(await p.locator('.metric').last().evaluate(el=>getComputedStyle(el).backgroundColor),'rgb(72, 28, 48)','Burgundy featured KPI');
  assert.equal(await p.locator('.btn.primary').evaluate(el=>getComputedStyle(el).backgroundColor),'rgb(146, 43, 80)','Mulberry primary action');
  assert.equal(await p.locator('[data-stage="development"]').getAttribute('aria-pressed'),'true');
  assert.equal((await p.locator('#stage-title').innerText()).replace(/\D/g,''),String(data.trained));
  await p.locator('[data-stage="test"]').focus();
  await p.locator('[data-stage="test"]').press('Enter');
  assert.equal(await p.locator('#hero-figure').getAttribute('data-active'),'test');
  assert.equal(await p.locator('[data-stage][aria-pressed=true]').count(),1);
  assert.equal((await p.locator('#stage-title').innerText()).replace(/\D/g,''),String(data.test.n));
  await p.locator('[data-stage="development"]').click();
  assert.equal(await p.locator('#hero-figure').getAttribute('data-active'),'development');
  const actual=await p.locator('#tn').innerText();
  assert.equal(actual.replace(/\D/g,''),String(data.test.n-data.cost.true_positives-data.cost.false_positives-data.cost.false_negatives));
  assert.equal(await p.locator('#budget-table tr').count(),5);
  assert.equal(await p.locator('[data-chart-point]').count(),5,'Five historical savings bars');
  assert.equal(await p.locator('[data-chart-point][aria-pressed=true]').count(),1);
  const heights=await p.locator('.column-bar').evaluateAll(bars=>bars.map(bar=>Number(bar.style.getPropertyValue('--height'))));
  for(const [i,v] of [1629,5436,data.savings,7190,6653].entries())assert.ok(Math.abs(heights[i]-v/7190)<1e-9,'Bar height must reflect historical value');
  await p.locator('[data-chart-point="3"]').focus();
  await p.locator('[data-chart-point="3"]').press('Enter');
  assert.equal(await p.locator('[data-point="3"]').getAttribute('aria-pressed'),'true','Chart and controls synchronized');
  assert.match(await p.locator('#budget-label').innerText(),/98 alerts/);
  for(const [i,alerts] of [12,40,66,98,151].entries()){
   const btn=p.locator('[data-point="'+i+'"]');await btn.focus();await btn.press('Enter');
   assert.equal(await btn.getAttribute('aria-pressed'),'true');
   assert.equal(await p.locator('[data-point][aria-pressed=true]').count(),1);
   assert.equal(await p.locator('[data-chart-point="'+i+'"]').getAttribute('aria-pressed'),'true','Selection updates chart');
   assert.equal(await p.locator('[data-chart-point][aria-pressed=true]').count(),1);
   assert.match(await p.locator('#budget-label').innerText(),new RegExp('· '+alerts+' alerts'));
  }
  await p.locator('#budget-buttons [data-point="2"]').click();
  assert.match(await p.locator('#budget-recall').innerText(),/67\.0%/);
  assert.match(await p.locator('#budget-precision').innerText(),/98\.5%/);
  for(const width of [1440,1024,768,390,320]){
   await p.setViewportSize({width,height:844});
   const layout=await p.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,offenders:[...document.querySelectorAll('body *')].map(e=>({tag:e.tagName,id:e.id,cls:typeof e.className==='string'?e.className:'svg',r:e.getBoundingClientRect()})).filter(e=>e.r.width>0&&e.r.right>innerWidth+1).slice(0,10).map(e=>({tag:e.tag,id:e.id,cls:e.cls,right:Math.round(e.r.right)}))}));
   assert.ok(layout.scroll<=width+1,'Horizontal overflow at '+width+': '+JSON.stringify(layout));
  }
  assert.equal(await p.locator('h1').evaluate(el=>getComputedStyle(el).animationName),'none');
  assert.deepEqual(errors,[],'No JavaScript errors');
  assert.deepEqual(external,[],'No external runtime requests');
  console.log('Backstop research evidence, five capacity controls, keyboard, five viewport widths and reduced motion verified.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
