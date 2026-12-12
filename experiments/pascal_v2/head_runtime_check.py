"""Parity and dispatch check for the production head path."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from head_probe import milliseconds
from matrix import CASES
from runtime_cuda import open_model
from runtime_cuda.inkling.gemv import DenseStageGEMV
from runtime_cuda.inkling.pascal_gemv import PascalFixedLUTStage, PascalRTRStage
from runtime_cuda.qwen4.model import PackedQwen4LMHead
from runtime_mlx.runtime import encode_prompt


def main():
    root = Path("../models/qwen4-5.3-13.5gb")
    torch.set_num_threads(6)
    torch.manual_seed(2612)

    with torch.inference_mode(), open_model(root, device="cuda", router_mode="stock", global_kv="bf16") as (opened, tok):
        target = opened.target
        head = target.lm_head
        groups = [g for g in head._fast_groups if g["kind"] == "stage"]
        fast = [g["pascal_stage"] for g in groups]
        assert [type(op) for op in fast] == [PascalFixedLUTStage, PascalRTRStage]
        assert sum(fast[1].rows) > 117215 and 117215 in fast[1].rows
        bucket_luts = {b["lut"].data_ptr() for b in head.buckets if "lut" in b}
        saved_luts = sum(t.nbytes for t in fast[1].luts if t.data_ptr() not in bucket_luts)
        assert saved_luts <= 8 << 20

        def toggle(enabled):
            for group, op in zip(groups, fast):
                group["pascal_stage"] = op if enabled else None

        def bits_equal(a, b):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
            assert torch.equal(a.bfloat16().view(torch.int16), b.bfloat16().view(torch.int16))

        x_rows = [torch.randn((1, head.D), device=target.device).bfloat16() for _ in range(4)]
        for name, (prompt, _) in CASES.items():
            ids = encode_prompt(tok, prompt, thinking=False)
            cache = target.make_cache(max_seq=len(ids) + 32)
            logits, hidden = target.prefill(ids, cache, chunk=16)
            x_rows.append(hidden.reshape(1, head.D))
            if name == "anchor":
                bits_equal(logits.reshape(1, head.V), head(x_rows[-1]))
            del cache

        for x in x_rows:
            toggle(False)
            ref = head(x)
            toggle(True)
            bits_equal(ref, head(x))

        counts = dict(fixed=0, rtr=0, triton=0)
        original = {
            DenseStageGEMV: DenseStageGEMV.__call__,
            PascalFixedLUTStage: PascalFixedLUTStage.__call__,
            PascalRTRStage: PascalRTRStage.__call__,
        }

        def counted(cls, counter):
            def run(self, x, *args, **kwargs):
                counts[counter] += 1
                return original[cls](self, x, *args, **kwargs)
            return run

        with (patch.object(DenseStageGEMV, "__call__", counted(DenseStageGEMV, "triton")),
              patch.object(PascalFixedLUTStage, "__call__", counted(PascalFixedLUTStage, "fixed")),
              patch.object(PascalRTRStage, "__call__", counted(PascalRTRStage, "rtr"))):
            ref_outputs = []
            toggle(False)
            for n in range(1, 5):
                ref_outputs.append(head(torch.cat(x_rows[:n])))
            assert counts == dict(fixed=0, rtr=0, triton=8), counts
            counts.update(fixed=0, rtr=0, triton=0)
            toggle(True)
            for n in range(1, 5):
                bits_equal(ref_outputs[n - 1], head(torch.cat(x_rows[:n])))
            assert counts == dict(fixed=1, rtr=1, triton=6), counts

        rows = torch.randn((len(groups[1]["s_in"]), head.D * 2), device=target.device)[:, ::2]
        assert not fast[1].supports(rows)
        with patch.dict(os.environ, {"LAMQ_QWEN4_PASCAL_HEAD": "0"}):
            fallback = PackedQwen4LMHead(root, target.luts, target.device)
            assert not any(g.get("pascal_stage") is not None for g in fallback._fast_groups)
            bits_equal(fallback(x_rows[0]), head(x_rows[0]))
        del fallback

        toggle(False)
        a = milliseconds(lambda: head(x_rows[0]))
        toggle(True)
        b = milliseconds(lambda: head(x_rows[0]))
        print(json.dumps(dict(V=head.V, bf16_inputs=len(x_rows), prompts=list(CASES), exact=True,
                              dispatch=counts, extra_lut_bytes=saved_luts, baseline_ms=a,
                              runtime_ms=b, saved_ms=a-b)))
        assert a-b >= 12


if __name__ == "__main__":
    main()
