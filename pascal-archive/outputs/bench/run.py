import urllib.request as u,time,json,random,pathlib
data=list(map(json.loads,open('human.jsonl')))
for i in random.Random(42).sample(range(164),10):
 d=data[i]; path=pathlib.Path(f'local-{i}.json')
 if path.exists():continue
 body=dict(model='qwen4-5.3-13.5gb',messages=[dict(role='user',content='Complete this Python function. Return only Python code with imports and signature, no docstring, examples or explanation.\n'+d['prompt'])],temperature=0,reasoning_effort='off',max_tokens=256,context_length=2048)
 req=u.Request('http://127.0.0.1:8765/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
 t=time.monotonic()
 with u.urlopen(req,timeout=420) as r: res=json.load(r)
 row=dict(id=i,request=body,response=res,seconds=round(time.monotonic()-t,2))
 path.write_text(json.dumps(row,indent=2,ensure_ascii=False))
 print(i,row['seconds'],res['usage'],res['choices'][0]['message']['content'],flush=True)
