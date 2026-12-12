const {chromium}=require("playwright"),assert=require("node:assert");
(async()=>{
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu']});
try {
const p=await browser.newPage({viewport:{width:1300,height:760}});
p.setDefaultTimeout(4500);
p.on("pageerror",e=>console.error(e));p.on("console",m=>console.log(m.text().slice(0,120)));
await p.goto("http://127.0.0.1:8765/");
await p.waitForTimeout(500);
await p.screenshot({path:'/tmp/qw-ui.png'});
await p.setInputFiles('#files',{name:'sample.py',mimeType:'text/plain',buffer:Buffer.from('x = 0\nprint(21*2)')});
await p.locator('#source').evaluate(x=>x.setSelectionRange(6,17));
await p.click('#insert');
assert.equal((await p.inputValue('#input')).includes('x = 0'),false);
await p.fill('#input','Напиши только блок кода Markdown с меткой python, в нём одна строка print(42).');
await p.click('#send');
await p.waitForSelector('#stop[hidden]',{state:'attached',timeout:120000});
console.log(await p.innerText('#msgs'));
await p.click('.code-head .turn-action');
console.log(await p.inputValue('#source'));
await p.fill('#source','def hello():\n    print("Hello")');
const dl = p.waitForEvent('download');
await p.locator('#source').press('Control+s');
const download=await dl;
assert.equal(require('fs').readFileSync(await download.path(),'utf8'),await p.inputValue('#source'));
assert.equal(await p.locator('#paint').textContent(),await p.inputValue('#source')+'\n');
console.log(download.suggestedFilename(),'download OK');
await p.click('#newThread');
await p.click('#threadList button');
await p.waitForSelector('.code-block');
await p.screenshot({path:'/tmp/qw-reply.png'});
await p.setViewportSize({width:390,height:790});await p.click('#hideDesk');await p.click('#hideRail');await p.click('#settings summary');
await p.screenshot({path:'/tmp/qw-phone.png'});
console.log('mobile',await p.evaluate(()=>document.body.scrollWidth));
}finally{await browser.close()}
})()
