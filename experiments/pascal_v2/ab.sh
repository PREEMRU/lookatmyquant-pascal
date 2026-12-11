#!/usr/bin/env bash
# Future runtime switches only. Use from repo root. No changes to the caller's env.
set -euo pipefail
source experiments/pascal_v2/env.sh
flag=${1:?expected LAMQ_QWEN4_* switch}
order=${2:-ABBA}
[[ $flag =~ ^LAMQ_QWEN4_[A-Z0-9_]+$ && ( $order == ABBA || $order == BAAB ) ]] || exit 2
git grep -q -F "$flag" -- runtime_cuda || { echo "Missing runtime flag $flag" >&2; exit 2; }
dir=$(mktemp -d "../optimization-profile/v2/$flag-XXXXXXXX")
echo "$dir"
{
    git rev-parse HEAD
    git status --short
    git diff HEAD -- runtime_cuda | sha256sum
    free -b
    ps -eo pid,etimes,pcpu,rss,comm --sort=-rss | head -16 || true
} > "$dir/host.txt"
nvidia-smi --query-gpu=timestamp,pcie.link.gen.gpucurrent,pcie.link.width.current,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu,pstate --format=csv -l 1 > "$dir/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
for i in 0 1 2 3; do
    arm=${order:i:1}
    value=0
    if [[ $arm == B ]]; then value=1; fi
    fincore -b -o RES,SIZE,FILE ../models/qwen4-5.3-13.5gb/layer_*_cold.bin > "$dir/$i-before.txt"
    free -b >> "$dir/host.txt"
    env "$flag=$value" ../.venv/bin/python -u experiments/pascal_v2/matrix.py \
        --fixed-cache 512 --order "$arm" > "$dir/$i.jsonl" 2> "$dir/$i.err"
done
fincore -b -o RES,SIZE,FILE ../models/qwen4-5.3-13.5gb/layer_*_cold.bin > "$dir/after.txt"
python3 experiments/pascal_v2/report.py --order "$order" "$dir"/[0-3].jsonl | tee "$dir/summary.jsonl"
