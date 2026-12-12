"""Parity of the production output projections and dispatch on a real decode step."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import torch

from head_probe import milliseconds
from matrix import ANCHOR
from runtime_cuda import open_model
from runtime_cuda.inkling.pascal_gemv import PascalFixedLUTStage
from runtime_cuda.qwen4.model import _fast_rht_in
from runtime_mlx.runtime import encode_prompt


def main():
    root = Path("../models/qwen4-5.3-13.5gb")
    torch.set_num_threads(6)
    with torch.inference_mode(), open_model(root, device="cuda", router_mode="stock", global_kv="bf16") as (opened, tok):
        target = opened.target
        outputs = [getattr(layer, "out_proj", None) or layer.o_proj for layer in target.layers]
        assert len(outputs) == 40
        candidates = [op._pascal_stage for op in outputs]
        assert all(candidate is not None for candidate in candidates)
        assert all(
            fast.codes[0] is op.codes and fast.scales[0] is op.scales and fast.luts[0] is op.lut
            for op, fast in zip(outputs, candidates)
        )
        generator = torch.Generator(device=target.device).manual_seed(2622)
        reference_ms = candidate_ms = 0.0
        for op, fast in zip(outputs, candidates):
            for _ in range(4):
                x = torch.randn((1, op.n), device=target.device, generator=generator)
                xb = x.bfloat16()
                xr = _fast_rht_in(xb, op.s_in)
                assert fast.supports(xr)
                assert torch.equal(fast(xr).view(torch.int32), op._stage(xr).view(torch.int32))
                actual32, actual16 = op(x), op(xb)
                op._pascal_stage = None
                expected32, expected16 = op(x), op(xb)
                op._pascal_stage = fast
                assert torch.equal(actual32.view(torch.int32), expected32.view(torch.int32))
                assert torch.equal(actual16.view(torch.int16), expected16.view(torch.int16))
            reference_ms += milliseconds(lambda: op._stage(xr))
            candidate_ms += milliseconds(lambda: fast(xr))

        prompt = encode_prompt(tok, ANCHOR, thinking=False)
        cache = target.make_cache(max_seq=len(prompt) + 32)
        logits, _ = target.prefill(prompt, cache, chunk=16)
        token = logits[:, -1:, :].argmax(dim=-1).cpu()
        known = {id(op) for op in candidates}
        counts = Counter()
        native = PascalFixedLUTStage.__call__

        def counted(stage, x):
            if id(stage) in known:
                counts[id(stage)] += 1
            return native(stage, x)

        with patch.object(PascalFixedLUTStage, "__call__", counted):
            target.forward(token, cache=cache, use_cuda_graph=False)
        assert counts == Counter(known), counts
        print(json.dumps(dict(projections=len(outputs), inputs_per_projection=4, fp32_exact=True,
                              bf16_exact=True, decode_dispatches=sum(counts.values()), additional_weight_bytes=0,
                              ref_ms=reference_ms, native_ms=candidate_ms,
                              saved_ms=reference_ms - candidate_ms)), flush=True)


if __name__ == "__main__":
    main()
