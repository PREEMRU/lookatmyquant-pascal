"""Kineto CPU/CUDA with main-thread scope and preadv markers; no timing claims from this run."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch
import cProfile
import json
from pathlib import Path
import sys

import torch

from matrix import ANCHOR
from runtime_mlx.runtime import encode_prompt
from runtime_cuda import eos_ids, open_model, stream_tokens
from runtime_cuda.qwen4 import model as q, codec
from runtime_cuda.qwen4.route_handoff import RouteHandoff
from runtime_cuda.qwen4.expert_staging import ColdExpertStaging

MARK = torch.profiler.record_function


def wrap(stack, obj, name, label):
    func = getattr(obj,name)
    @wraps(func)
    def measured(*a,**kw):
        with MARK("v2/"+label):
            return func(*a,**kw)
    stack.enter_context(patch.object(obj,name,measured))


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    with open_model("../models/qwen4-5.3-13.5gb",device="cuda",router_mode="stock",global_kv="bf16") as (model,tok):
        ids = encode_prompt(tok,ANCHOR,thinking=False)
        iterator = stream_tokens(model,ids,max_tokens=12,eos_ids=eos_ids(model,tok),temperature=0.,prefill_chunk=16)
        tokens = [next(iterator) for _ in range(3)]
        with ExitStack() as stack:
            outputs = {id(getattr(layer, "out_proj", None) or layer.o_proj) for layer in model.target.layers}
            linear = q.PackedQwen4Linear.__call__

            @wraps(linear)
            def measured_linear(op, x):
                if id(op) in outputs:
                    with MARK("v2/output_projection"):
                        return linear(op, x)
                return linear(op, x)

            stack.enter_context(patch.object(q.PackedQwen4Linear, "__call__", measured_linear))
            batch = ColdExpertStaging.batch

            @contextmanager
            def measured_batch(*a, **kw):
                with ExitStack() as lease:
                    with MARK("v2/staging"):
                        value = lease.enter_context(batch(*a, **kw))
                    yield value

            stack.enter_context(patch.object(ColdExpertStaging,"batch",measured_batch))
            for obj,name,label in [
                    (torch,"topk","topk"),
                    (q.PackedQwen4LMHead,"__call__","head"),(q.PackedQwen4MoE,"__call__","moe"),
                    (q.PackedQwen4MoE,"_shared_work","shared"),(q.PackedQwen4MoE,"_run_hot_group","hot"),
                    (q.PackedQwen4MoE,"_run_staged_group","cold"),
                    (q.Qwen4DecoderLayer,"_run_gdn","gdn"),(q.Qwen4DecoderLayer,"_run_full_attn_common","attention"),
                    (RouteHandoff,"launch_and_read","handoff"),(codec,"_preadv_exact","read_into")]:
                wrap(stack,obj,name,label)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                for step in range(3):
                    with MARK(f"v2/token-{step}"):
                        tokens.append(next(iterator))
            prof.export_chrome_trace(str(directory/"timeline.json"))
        with cProfile.Profile() as host:
            for _ in range(3):
                tokens.append(next(iterator))
        host.dump_stats(str(directory/"host.pstats"))
        iterator.close()
        print(json.dumps({"ids":tokens}))


if __name__ == "__main__":
    main()
