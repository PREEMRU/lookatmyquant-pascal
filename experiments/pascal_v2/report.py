"""Audit matched outputs and print compact paired results. Pass logs in run order."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("logs",nargs="+",type=Path)
parser.add_argument("--order",required=True)
args = parser.parse_args()
reference = {
    "anchor": "852b802fe8c892f0b2eee2960c2d6f7dd79a8e0548fa1063dd41210b2efd2487",
    "code": "101c9537af552232458d90412efba47d88500b7939383b81c637140b4ffc86d7",
    "context": "6bffa4e7e647c4293f5b8a0974650fade0a5d133d861104fb95cfdbc2968ac59",
}
cases = defaultdict(list)
for path in args.logs:
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("case") in ("anchor","code","context"):
            cases[row["case"]].append(row)
assert set(cases) == {"anchor","code","context"}
for name,rows in cases.items():
    assert "".join(r["arm"] for r in rows) == args.order, name
    for r in rows:
        assert r["sha256"] == reference[name], (name, r["arm"], "stock mismatch")
        assert len(r["steps_ms"]) == len(r["ids"]) - 1
        assert r["input_ids"] == rows[0]["input_ids"] and r["ids"] == rows[0]["ids"]
        assert hashlib.sha256(json.dumps(r["ids"]).encode()).hexdigest() == r["sha256"]
    if name == "anchor":
        assert hashlib.sha256(json.dumps(rows[0]["ids"][:64]).encode()).hexdigest() == (
            "85aa17f91992692c6057be7ae45d26a208ff6073f90773976e04c2cd42b496c6")
    for arm in dict.fromkeys(args.order):
        group = [r for r in rows if r["arm"] == arm]
        steps = [v for r in group for v in r["steps_ms"]]
        n = len(steps)
        totals = {k:sum(r["decode"][k] for r in group) for k in ("physical","cached","logical")}
        print(json.dumps(dict(case=name,arm=arm,prompt=len(group[0]["input_ids"]),out=len(group[0]["ids"]),
                              sha256=group[0]["sha256"],eos=group[0]["eos"],samples=[r["tps"] for r in group],
                              tps=1000/statistics.mean(steps),p50_ms=statistics.median(steps),
                              p95_ms=sorted(steps)[int(.95*(n-1))],ttft=statistics.mean(r["ttft"] for r in group),
                              rss=max(r["VmRSS_mib"] for r in group),swap=max(r["VmSwap_mib"] for r in group),
                              alloc=max(r["torch_gpu_max_allocated_mib"] for r in group),
                              reserved=max(r["torch_gpu_max_reserved_mib"] for r in group),
                              used=max(r["gpu_total_system_used_mib"] for r in group),
                              hit_fraction=totals["cached"]/(totals["logical"]+totals["cached"]),
                              physical_MB=totals["physical"]/n/1e6,read_MB=totals["logical"]/n/1e6)))
