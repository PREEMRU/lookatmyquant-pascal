"""Sample remaining layers and a real cold GU/DN at each. Log rejected split-K shapes."""
import json
from types import SimpleNamespace
import torch

from head_probe import compare, milliseconds, stage_candidate
from runtime_cuda import open_model
from runtime_cuda.inkling.gemv import packed_arena_gemv
from runtime_cuda.inkling.tuning import tuning_for


def inputs(rows,width):
    return [torch.randn((rows,width),device="cuda") for _ in range(4)]


def dense(label,stage,linears):
    mats = [(op.fmt,op.m,op.codes,op.scales,op.lut) for op in linears]
    xs = inputs(len(mats),stage.n)
    candidate = stage_candidate(stage,mats)
    if candidate is None:
        print(json.dumps(dict(label=label,formats=[m[0] for m in mats],split_k=stage.split_k,
                              ref_ms=milliseconds(lambda:stage(xs[0])),eligible=False)),flush=True)
    else:
        compare(label,stage,candidate,xs)


def main():
    torch.set_num_threads(6)
    torch.manual_seed(2612)
    with torch.inference_mode(), open_model("../models/qwen4-5.3-13.5gb",device="cuda",
                                            router_mode="stock",global_kv="bf16") as (model,_):
        target = model.target
        for li in (0,12,25):
            layer = target.layers[li]
            if layer.out_proj._stage is not None:
                dense(f"out.{li}",layer.out_proj._stage,[layer.out_proj])
            shared = layer.mlp.shared_gu_fused
            if shared.can_fuse:
                dense(f"shared_gu.{li}",shared.stage,shared.linears)
            experts = target.cold_store._index[li]
            eid = next(e for e,record in experts.items()
                       if all(record[s+"_fmt"] in ("rtr3","rtr4") for s in ("gu","dn")))
            record = target.cold_store.get_expert_raw(li,eid)
            for s,m,n in [("gu",2*layer.mlp.I,layer.mlp.H),("dn",layer.mlp.H,layer.mlp.I)]:
                fmt = record[s+"_fmt"]
                parts = record[s]
                codes = torch.from_numpy(parts["codes"].copy()).cuda()
                scales = torch.from_numpy(parts["scales"].copy()).cuda()
                lut = getattr(layer.mlp,s+"_luts")[fmt]
                offsets = torch.zeros((2,1),device="cuda",dtype=torch.int32)
                bm,bc,w,_ = tuning_for(codes.device).gemv_cfg("single:rt")
                spec = SimpleNamespace(n=n,split_k=1,BLOCK_M=bm,BLOCK_C=bc,num_warps=w,offsets=[0],total=m)
                candidate = stage_candidate(spec,[(fmt,m,codes,scales,lut)],arena_probe=True)
                def ref(x):
                    return packed_arena_gemv(x,codes,scales,offsets,fmt,m,n,lut,1).flatten()
                compare(f"arena.{li}.{eid}.{s}.{fmt}",ref,candidate,inputs(1,n))


if __name__ == "__main__":
    main()
