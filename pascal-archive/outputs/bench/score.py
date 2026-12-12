import json,re,random,subprocess,pathlib,collections,sys
from pathlib import Path
ids=random.Random(42).sample(range(164),10)
data=list(map(json.loads,open('human.jsonl')))
def grade(code,i):
    block=re.search(r'^```(?:python|py)?[ \t]*\n(.*?)^```',code,re.M|re.S|re.I)
    if block:code=block.group(1)
    task=data[i]
    source=code+'\n'+task['test']+'\ncheck('+task['entry_point']+')\nprint("OK")\n'
    cmd='prlimit --as=201326592 --cpu=2 --fsize=0 --nofile=32 --core=0 -- bwrap --die-with-parent --new-session --unshare-all --cap-drop ALL --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --tmpfs /tmp --chdir /tmp --clearenv --setenv PYTHONIOENCODING utf-8 /usr/bin/python3 -I -S -B -'.split()
    try: r=subprocess.run(cmd,input=source.encode(),capture_output=True,timeout=4)
    except subprocess.TimeoutExpired:return 'timeout'
    if r.returncode==0 and r.stdout.rstrip().endswith(b'OK'):return 'pass'
    err=r.stderr.decode(errors='replace').splitlines()
    if err and err[0].startswith(('bwrap:','prlimit:')):raise RuntimeError(err)
    return err[-1][:120] if err else 'no success signal'
def main():
    if '--cloud' in sys.argv:
        for i in ids:
            res=grade(data[i]['prompt']+data[i]['canonical_solution'],i)
            assert res=='pass',(i,res)
        for folder in Path('traces').iterdir():
            out={}
            for i in ids:
                raw=(folder/f'{i}.md').read_text()
                runs=re.split(r'^### .+? Run \d+\n',raw,flags=re.M)[1:]
                assert len(runs)==10
                out[i]=[]
                for run in runs:
                    code=run.split('Result: ',1)[1].split('\n',1)[1].strip()
                    out[i].append({'result':grade(code,i),'original':'Result: Pass' in run})
                print(folder.name,i,sum(x['result']=='pass' for x in out[i]),sum(x['original'] for x in out[i]),flush=True)
            Path(folder.name+'.json').write_text(json.dumps(out,indent=2))
    loc={}
    for i in ids:
        path=Path(f'local-{i}.json')
        if not path.exists():continue
        row=json.loads(path.read_text())
        choice=row['response']['choices'][0]
        loc[i]=dict(result=grade(choice['message']['content'],i),stop=choice['finish_reason'],seconds=row['seconds'],tokens=row['response']['usage']['completion_tokens'])
        print(i,loc[i])
    Path('local-score.json').write_text(json.dumps(loc,indent=2))
if __name__=='__main__':main()
