import concurrent.futures as f,urllib.request as u,pathlib,random,itertools
def get(job):
 model,i=job
 p=pathlib.Path('traces',model,f'{i}.md')
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return
 url='https://raw.githubusercontent.com/jamesmurdza/humaneval-results/5eac7809fcfedaafeef5cea7f0a5b37783e19704/'+model+'/'+p.name
 for k in range(3):
  try:
   p.write_bytes(u.urlopen(url,timeout=12).read())
   return
  except Exception as e: print(job,e)
with f.ThreadPoolExecutor(5) as pool:list(pool.map(get,itertools.product(['gpt-4','gpt-3.5-turbo','codellama-34b-instruct'],random.Random(42).sample(range(164),10))))
