"""Run a tiny upstream split fixture with RTR output buckets placed on Pascal."""
from pathlib import Path
import tempfile

import torch

from probe_slice import row_offsets, run_gpu
from runtime_cuda.format_metadata import PERIODIC_RTR_KSEQ
from runtime_cuda.inkling.formats import rht_in
from runtime_cuda.qwen4.model import Qwen4CUDAModel, _packed_matvec_or_matmul, stream_qwen4_cuda
from tests.test_qwen4_runtime import _make_mini_qwen4_fixture


class HybridHead:
    def __init__(self, head):
        self.head = head
        self.gpu_buckets = {}
        for bucket in head.buckets:
            fmt = bucket["fmt"]
            if fmt in PERIODIC_RTR_KSEQ:
                self.gpu_buckets[id(bucket)] = (
                    bucket["codes"].to("cuda").contiguous(),
                    row_offsets(head.D, fmt, "cuda"),
                    bucket["scales"].to("cuda", dtype=torch.float32).contiguous(),
                    bucket["lut"].to("cuda", dtype=torch.float32).contiguous(),
                )
        assert self.gpu_buckets
        self.calls = 0

    def __call__(self, x):
        x2 = x.reshape(-1, self.head.D)
        if x2.shape[0] != 1:
            return self.head(x)
        result = torch.empty(self.head.V, dtype=torch.float32)
        for bucket in self.head.buckets:
            buffers = self.gpu_buckets.get(id(bucket))
            if buffers is not None:
                rotated = rht_in(x2, bucket["s_in"]).to("cuda").contiguous()
                output = torch.empty(bucket["m"], dtype=torch.float32, device="cuda")
                values = run_gpu(*buffers, rotated, output).to("cpu", dtype=x.dtype).float()
                self.calls += 1
            else:
                fmt = bucket["fmt"]
                values = _packed_matvec_or_matmul(
                    x2, fmt, bucket["dense"] if fmt == "fp16" else bucket["codes"],
                    bucket.get("scales"), bucket.get("lut"), bucket["m"], self.head.D,
                    s_in=bucket.get("s_in"),
                ).reshape(-1).float()
            result[bucket["rows"]] = values
        return result.reshape(*x.shape[:-1], self.head.V)


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    with tempfile.TemporaryDirectory() as directory:
        _, split, _ = _make_mini_qwen4_fixture(Path(directory), v4_layout=True)
        model = Qwen4CUDAModel(split, device="cpu", router_mode="stock")
        try:
            head = model.lm_head
            hybrid = HybridHead(head)
            x = torch.randn(1, 1, head.D).to(torch.bfloat16)
            a, b = head(x), hybrid(x)
            torch.testing.assert_close(a, b, atol=1e-4, rtol=0.01)
            ids = [10, 42, 7, 2, 19, 88]
            options = dict(max_tokens=12, temp=0.0, eos_ids={999})
            expected = [n for batch in stream_qwen4_cuda(model, ids, **options) for n in batch]
            model.lm_head = hybrid
            actual = [n for batch in stream_qwen4_cuda(model, ids, **options) for n in batch]
            assert expected == actual and len(actual) == options["max_tokens"]
            assert model.cold_store.misses > 0
            print(f"Identical greedy token IDs: {actual}")
            print(f"Native CUDA calls: {hybrid.calls}; cold expert cache misses: {model.cold_store.misses}; test max logit error: {(a-b).abs().max().item()}")
        finally:
            model.close()


if __name__ == "__main__":
    main()
