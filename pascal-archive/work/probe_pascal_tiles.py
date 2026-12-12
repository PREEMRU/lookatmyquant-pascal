import os
from itertools import product
from unittest.mock import patch

import torch

from runtime_cuda.qwen4 import triton_kernels as tk
from runtime_cuda.tests.test_qwen4_triton import make_case, oracle, run_sparse


class Observe:
    def __init__(self, kernel, tile, warps):
        self.kernel, self.tile, self.warps = kernel, tile, warps
        self.shared = set()

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.update(BLOCK_N=self.tile, num_warps=self.warps)
            kernel = self.kernel[grid](*args, **kwargs)
            self.shared.add(kernel.metadata.shared)
            return kernel
        return launch


torch.set_num_threads(6)
for kind, mode in product(("dense-split", "sparse-single", "sparse-split"), ("bf16", "q8_0")):
    with torch.inference_mode():
        dense = kind == "dense-split"
        c = make_case(44, mode, T=4, kv_len=1024, budget=512)
        ref = oracle(c.q, c.k_ref, c.v_ref, c.top_g, c.pos, c.scale, c.gs, dense=dense)
        name = "_q4_qsa_attn_kernel" if kind.endswith("single") else "_q4_qsa_attn_split_kernel"
        for block, warps in product((32, 16, 8), (4, 2)):
            call = Observe(getattr(tk, name), block, warps)
            with patch.object(tk, name, call), patch.dict(os.environ, {"LAMQ_QWEN4_ATTN_SPLITS": "1" if kind.endswith("single") else "16"}):
                try:
                    def execute():
                        if dense:
                            return tk.qwen4_dense_quant_attn_fwd(c.q,c.k,c.v,c.ks,c.vs,c.pos,c.scale,c.mode_id,out_dtype=torch.float32)
                        return run_sparse(c,out_dtype=torch.float32)
                    got = execute()
                    delta = (got.double() - ref).abs().max().item()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(10):
                        execute()
                    end.record()
                    end.synchronize()
                    print(kind,mode,block,warps,sorted(call.shared),f"err={delta:.2g}",f"ms={start.elapsed_time(end)/10:.3f}", "PASS" if delta < 1e-4 else "FAIL",flush=True)
                except Exception as exc:
                    print(kind,mode,block,warps,type(exc).__name__,str(exc).strip().splitlines()[-1],flush=True)
