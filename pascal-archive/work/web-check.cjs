const {chromium}=require('playwright');
(async()=>{
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--disable-gpu']});
try {
const p=await browser.newPage();
p.on('pageerror',console.error);
p.on('request',r=>{if(r.method()==='POST') console.log('sent',r.postDataJSON().context_length)});
await p.goto('http://127.0.0.1:8765/');
const sel=p.locator('#contextWindow');
await p.click('#settings summary');await sel.waitFor({timeout:5000});
console.log(await sel.inputValue(),await sel.innerText());await sel.selectOption('8192');
await p.reload();await p.click('#settings summary');await sel.waitFor({timeout:5000});
console.log('restored',await sel.inputValue());
await p.fill('#input','Сколько будет 25 плюс 17? Только число.');
await p.click('#send');await p.waitForSelector('#stop:not([hidden])');await p.waitForSelector('#stop[hidden]',{state:'attached',timeout:120000});
console.log((await p.innerText('body')).slice(-500));
} finally {await browser.close()}
})()
