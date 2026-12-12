"""Check the upstream optional NVCC FWHT path on Pascal."""
import torch

from runtime_cuda.inkling import rht
from runtime_cuda.inkling.formats import rht_in

torch.set_num_threads(6)
torch.manual_seed(219)
assert rht._get_cuda_fwht() is not None, "native extension unavailable"
for width in (2048, 4096, 8192):
    x = torch.randn(4, width)
    s = torch.where(torch.randn(width) < 0, -1.0, 1.0)
    y = rht.rht(x.cuda(), s.cuda(), False).cpu()
    expected = rht_in(x, s)
    torch.testing.assert_close(y, expected, atol=3e-6, rtol=1e-5)
    print(f"Native upstream CUDA FWHT {width}: PASS, max_abs={(y-expected).abs().max().item():.7g}", flush=True)
