"""Disjoint host×device timeline partition, including concurrent streams. Durations in us."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

EVENTS = json.loads(Path(sys.argv[1]).read_text())["traceEvents"]
STEPS = [e for e in EVENTS if e.get("cat") == "user_annotation" and e["name"].startswith("v2/token-")]
assert len(STEPS) == 3
GPU = {"kernel","gpu_memcpy","gpu_memset"}
grid_totals, transfers, calls, durations, totals, attributed = (Counter() for _ in range(6))
cross = defaultdict(Counter)


def gpu_label(e):
    name = e["name"]
    if e["cat"] != "kernel":
        return name
    for part in ("fixed_lut_gemv","dense_stage","packed_arena","packed_gemv","moe_gemv","qsa","gdn","deltanet","int8_row","fwht","hadamard","rms","reduce"):
        if part in name.lower():
            return part
    return "other-kernel"


def host_label(e):
    name = e["name"]
    if e["cat"] in ("cuda_runtime","cuda_driver"):
        if "Synchronize" in name:
            return "synchronize"
        if "Launch" in name:
            return "launch"
        if "Memcpy" in name:
            return "enqueue-copy"
        return "other-api"
    return name[3:]


for step in STEPS:
    lo,hi = step["ts"],step["ts"]+step["dur"]
    events = []
    launches = {}
    ranges = []
    gpu_only = []
    for e in EVENTS:
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        a,b = max(lo,e["ts"]),min(hi,e["ts"]+e["dur"])
        if b <= a:
            continue
        cat = e.get("cat")
        if cat in GPU:
            label = gpu_label(e)
            gpu_only.append((e,label,b-a))
            if cat == "gpu_memcpy":
                transfers[label] += e.get("args",{}).get("bytes",0)
            if label == "dense_stage":
                grid_totals[str(e["args"].get("grid"))] += b-a
            side = "device"
        elif (step["tid"] == e["tid"] and step["pid"] == e["pid"] and
              (cat in ("cuda_runtime","cuda_driver") or e["name"].startswith("v2/"))):
            if e["name"].startswith("v2/token-"):
                continue
            label = host_label(e)
            calls[label] += 1
            durations[label] += b-a
            corr = e.get("args",{}).get("correlation")
            if corr is not None:
                launches[corr] = e["ts"]
            elif e["name"].startswith("v2/"):
                ranges.append((e["ts"],e["ts"]+e["dur"],label))
            side = "host"
        else:
            continue
        # Order by shortest enclosing interval for the host, count every active GPU stream.
        key = (e["dur"],label)
        events.extend([(a,1,side,key),(b,-1,side,key)])
    for e,label,dt in gpu_only:
        launch = launches.get(e["args"].get("correlation"),-1)
        owner = min(((b-a,n) for a,b,n in ranges if a <= launch < b),default=(0,"outside"))[1]
        attributed[owner+" / "+label] += dt
    active = {"device":Counter(),"host":Counter()}
    prev = lo
    for t,sign,side,key in sorted(events+[(hi,0,"host",(0,"end"))]):
        dt = t-prev
        if dt:
            hc = min(active["host"],default=(0,"unmarked"))[1]
            occupied = list(active["device"].elements())
            dc = "idle" if not occupied else ("concurrent" if len(occupied)>1 else occupied[0][1])
            totals[dc] += dt
            cross[hc]["idle" if dc == "idle" else "busy"] += dt
        if sign:
            active[side][key] += sign
            if active[side][key] == 0:
                del active[side][key]
        prev=t

print(json.dumps(dict(steps_us=[s["dur"] for s in STEPS],device_us=totals,host_cross_us=cross,
                      cpu_inclusive_us=durations,host_calls=calls,transfer_bytes=transfers,
                      dense_grid_us=grid_totals,device_by_launch_scope_us=attributed),indent=2))
