"""Previous-token routes as prefetch hints. Replay only, predictions never change demand or LRU."""
from collections import OrderedDict, defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

for path in map(Path,sys.argv[1:]):
    cache = OrderedDict()
    history = defaultdict(dict)
    used = hits = demand = predicted = useful = 0
    decode = [r for r in json.loads(path.read_text()) if r[0] > 0]
    for (pos,layer),group in groupby(decode,key=lambda r:(r[0],r[1])):
        current = {row[2]:row[3] for row in group}
        last_pos,previous = history[layer].get("last",(-2,{}))
        guesses = {e:b for e,b in previous.items() if last_pos == pos-1 and (layer,e) not in cache}
        predicted += sum(guesses.values())
        for e,size in current.items():
            key = (layer,e)
            demand += size
            if key in cache:
                hits += size
                cache.move_to_end(key)
            else:
                if e in guesses:
                    useful += size
                span = (size+255)&~255
                while used+span > 512<<20:
                    used -= cache.popitem(last=False)[1]
                cache[key] = span
                used += span
        history[layer]["last"] = (pos,current)
    print(json.dumps(dict(trace=path.name,steps=len({r[0] for r in decode}),demand=demand,
                          hits=hits,predicted=predicted,useful=useful,
                          recall=useful/(demand-hits),precision=useful/predicted if predicted else None)))
