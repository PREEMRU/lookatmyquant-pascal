from score import ids, data, grade, json, Path
import urllib.request as u,tarfile,concurrent.futures as f
rev='ea6f8fa7ea62556a6ab39af1ee2e2d9497fac3e2'
models=['gpt5','claude','deepseek']
root=Path('modern')
root.mkdir(exist_ok=True)
files={f'humaneval_{i:03d}__{m}_model__basic__r{k}.json':(i,m,k) for i in ids for m in models for k in range(1,6)}
if not list(root.iterdir()):
 try:
  with u.urlopen('https://codeload.github.com/jelee0527/llm-ast-reliability/tar.gz/'+rev,timeout=25) as raw,tarfile.open(fileobj=raw,mode='r|gz') as archive:
   for item in archive:
    name=item.name.split('/')[-1]
    if '/outputs/raw/' in item.name and name in files and item.isfile() and item.size<150000:
     (root/name).write_bytes(archive.extractfile(item).read())
 except Exception as e:print(e)
def fetch(name):
 p=root/name
 if not p.exists():
  for j in range(3):
   try:
    p.write_bytes(u.urlopen('https://raw.githubusercontent.com/jelee0527/llm-ast-reliability/'+rev+'/outputs/raw/'+name,timeout=14).read());return
   except Exception as e:print(e)
with f.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,files))
out={m:{i:[] for i in ids} for m in models}
for name,(i,m,k) in files.items():
 r=json.loads((root/name).read_text())
 assert r['task_id']==data[i]['task_id'] and r['official_prompt'].strip()==data[i]['prompt'].strip() and r['status']=='success'
 out[m][i].append({'result':grade(r['raw_response'],i),'model':r['model_id']})
for m in models:
 print(m,[(i,sum(r['result']=='pass' for r in vals)) for i,vals in out[m].items()])
 Path(m+'.json').write_text(json.dumps(out[m],indent=2))
