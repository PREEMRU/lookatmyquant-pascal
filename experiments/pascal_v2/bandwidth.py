"""Read-only local measurements. GB/s is decimal; files and OS cache remain under OS policy."""
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import random
import statistics
import time

import torch
from bench_qwen4 import process_io


def rates(label, nbytes, run, sync=lambda:None):
    for _ in range(2):
        run()
    sync()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(6):
            run()
        sync()
        samples.append(6*nbytes/1e9/(time.perf_counter()-start))
    print(json.dumps(dict(case=label,GBs=statistics.median(samples),samples=samples)),flush=True)


def storage():
    paths = sorted(Path("../models/qwen4-5.3-13.5gb").glob("layer_*_cold.bin"))
    size = 1 << 20
    rng = random.Random(2612)
    offsets = [(p,rng.randrange((p.stat().st_size-size)//4096)*4096)
               for _ in range(4) for p in paths]
    for label,flags in [("direct",os.O_DIRECT),("buffered-first",0),("buffered-repeat",0)]:
        with ExitStack() as stack:
            fds = {p:os.open(p,os.O_RDONLY|flags) for p in paths}
            for fd in fds.values():
                stack.callback(os.close,fd)
            buf = stack.enter_context(mmap.mmap(-1,size))
            before = process_io()["read_bytes"]
            start = time.perf_counter()
            for p,offset in offsets:
                assert os.preadv(fds[p],[buf],offset) == size
            dt = time.perf_counter()-start
            print(json.dumps(dict(case=label,physical=process_io()["read_bytes"]-before,
                                  logical=size*len(offsets),GBs=size*len(offsets)/dt/1e9)),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    src = torch.ones(128<<20,dtype=torch.float32)
    rates("DRAM six-thread FP32 sum 512 MiB",src.nbytes,lambda:src.sum())
    del src
    for mib in (1,4,64):
        cpu = torch.ones(mib<<20,dtype=torch.uint8,pin_memory=True)
        gpu = torch.empty_like(cpu,device="cuda")
        rates(f"pinned H2D {mib} MiB",cpu.nbytes,lambda:gpu.copy_(cpu,non_blocking=True),
              torch.cuda.synchronize)
    dst = torch.empty_like(gpu)
    rates("D2D 64 MiB one-way payload",gpu.nbytes,lambda:dst.copy_(gpu),torch.cuda.synchronize)
    storage()
