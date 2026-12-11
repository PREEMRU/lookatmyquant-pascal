"""Short decode replay. Gate: 10% fewer missed bytes vs first-fit LRU on every trace."""
from bisect import insort
from collections import OrderedDict
from itertools import groupby
import json
from pathlib import Path
import sys


class Cache:
    def __init__(self, mode, capacity):
        self.mode = mode
        self.entries = OrderedDict()
        self.free = [(0, capacity)]
        self.capacity = capacity
        self.used = 0

    def hit(self, key):
        if key not in self.entries:
            return False
        self.entries.move_to_end(key)
        return True

    def put(self, key, size):
        if self.mode == "fixed" and self.capacity - self.used < size:
            return
        while True:
            for i,(start,length) in enumerate(self.free):
                if length >= size:
                    self.used += size
                    self.entries[key] = (start,size)
                    self.free[i:i+1] = [(start+size,length-size)] if length > size else []
                    return
            _,block = self.entries.popitem(last=False)
            self.used -= block[1]
            if self.mode == "compact":
                self.free = [(0,self.capacity-self.used)]  # count bytes only, ideal allocator
                continue
            insort(self.free,block)
            merged = []
            for start,length in self.free:
                if merged and sum(merged[-1]) == start:
                    a,b = merged.pop()
                    start,length = a,b+length
                merged.append((start,length))
            self.free = merged


def run(rows, mode, cap):
    per_layer = mode in ("fixed","layer")
    count = 40 if per_layer else 1
    pools = [Cache(mode, ((cap << 20)//count)&~255) for _ in range(count)]
    missed = 0
    for (_,layer),group in groupby(rows,lambda r:r[:2]):
        pool = pools[layer if per_layer else 0]
        fill = []
        for _,li,e,size,*_ in group:
            assert li == layer and size == sizes[li,e][0]
            if not pool.hit((li,e)):
                missed += size
                fill.append(((li,e),sizes[li,e][1]))
        for key,span in fill:
            pool.put(key,span)
    return missed


sizes = {}
for path in Path("../models/qwen4-5.3-13.5gb").glob("layer_*_meta.json"):
    meta = json.loads(path.read_text())
    for key,row in meta["experts"]["cold_index"].items():
        size = row["nbytes"]
        span = (size + 3) & ~3
        for p in row["parts"]:
            if p["name"] == "s_in_bits":
                span += 512*4
            if p["name"] == "s_out_bits":
                span += (1024 if p["side"] == "gu" else 2048)*4
        sizes[meta["layer_idx"],int(key)] = size,(span+255)&~255

for path in map(Path,sys.argv[1:]):
    rows = [r for r in json.loads(path.read_text()) if r[0] > 0]
    for cap in (512,1024):
        result = {mode:run(rows,mode,cap) for mode in ("lru","compact","layer","fixed")}
        print(json.dumps(dict(trace=path.name,mib=cap,miss_bytes=result,
                              saved_pct={k:round(100*(1-v/result["lru"]),2) for k,v in result.items()})))
