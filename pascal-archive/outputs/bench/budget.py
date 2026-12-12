from tokenizers import Tokenizer
from score import *
tokenizer=Tokenizer.from_file('../../work/models/qwen4-5.3-13.5gb/tokenizer.json')
counts=collections.defaultdict(list)
for p in sorted(Path('modern').glob('*.json')):
 r=json.loads(p.read_text())
 tokens=tokenizer.encode(r['raw_response'],add_special_tokens=False).ids
 idx=int(r['task_id'].split('/')[-1])
 res=grade(tokenizer.decode(tokens[:256],skip_special_tokens=False),idx)
 counts[r['model_id']].append({'id':idx,'repeat':r['repeat_idx'],'tokens':len(tokens),'result':res})
for m,rows in counts.items():
 print(m, sum(d['tokens']>256 for d in rows),max(d['tokens'] for d in rows),sum(d['result']=='pass' for d in rows))
 print([(v['id'],v['tokens']) for v in rows if v['tokens']>256])
Path('budget.json').write_text(json.dumps(counts,indent=2))
