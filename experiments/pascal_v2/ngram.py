"""Offline causal n-gram replay on emitted stock IDs. Oracle ONLY scores a proposal."""
import json
from pathlib import Path
import sys


def propose(history, width):
    for suffix in range(min(5,len(history)),1,-1):
        for end in range(len(history)-width, suffix-1, -1):
            if history[end-suffix:end] == history[-suffix:]:
                return history[end:end+width]
    return []


def replay(row,width):
    ids = row["ids"]
    pos = 1  # first ID already paid for by prefill
    checks = singles = matched = emitted = rollback = 0
    while pos < len(ids):
        guesses = propose(row["input_ids"]+ids[:pos],width) if len(ids)-pos >= width else []
        if not guesses:
            singles += 1
            pos += 1
            continue
        checks += 1
        keep = 0
        for a,b in zip(guesses,ids[pos:]):
            if a != b:
                break
            keep += 1
        matched += keep
        rollback += keep < width
        accepted = min(keep+1,len(ids)-pos)
        emitted += accepted
        pos += accepted
    assert singles+emitted == len(ids)-1
    return dict(case=row["case"],T=width+1,verify=checks,singles=singles,matched=matched,
                proposed=checks*width,rollback=rollback,verified_emitted=emitted,
                issued=singles+emitted)


seen = set()
for line in Path(sys.argv[1]).read_text().splitlines():
    row = json.loads(line)
    name = row.get("case")
    if row.get("arm") != "A" or name in seen or name == "warmup":
        continue
    seen.add(name)
    for width in (1,2):
        print(json.dumps(replay(row,width)))
