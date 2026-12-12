"""Read-only SSD comparison with cache bypass on a downloaded sample."""
import mmap
import os
from pathlib import Path
import random
import sys
import time

root = Path(__file__).parent / "hf-metadata" / "3.5-10.6GB"
source = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "head_packed.safetensors"


def measure(label, flags, block, pattern):
    count = source.stat().st_size // block
    indices = range(count)
    if pattern == "random":
        indices = random.Random(42).sample(indices, min(count, 4096))
    with mmap.mmap(-1, block) as dest:
        fd = os.open(source, os.O_RDONLY | flags)
        try:
            if not flags:
                for i in indices:
                    os.preadv(fd, [dest], i * block)
            start = time.perf_counter()
            for i in indices:
                assert os.preadv(fd, [dest], i * block) == block
            elapsed = time.perf_counter() - start
        finally:
            os.close(fd)
    print(f"{label}: {len(indices)} x {block} B, {len(indices)*block/elapsed/1e9:.3f} GB/s, {1e6*elapsed/len(indices):.1f} us/read")


measure("O_DIRECT sequential", os.O_DIRECT, 1024**2, "sequential")
measure("O_DIRECT random QD1", os.O_DIRECT, 1024**2, "random")
measure("O_DIRECT random QD1", os.O_DIRECT, 4096, "random")
measure("page cache warm random QD1", 0, 1024**2, "random")
