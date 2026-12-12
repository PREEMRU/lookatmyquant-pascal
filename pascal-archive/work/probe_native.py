"""CUDA-driver and NumPy check of the actual layer-0 projection, independent of Torch."""
import ctypes as C
import json
from pathlib import Path
import time

import numpy as np

sample = Path(__file__).parent / "hf-metadata" / "3.5-10.6GB"
library = C.CDLL(str(Path(__file__).with_name("pascal_rtr.so")))
driver = C.CDLL("libcuda.so.1")
ptr = C.c_void_p
intp = C.POINTER(C.c_int)
voidp = C.POINTER(ptr)
size = C.c_size_t
bindings = {
    "cuInit": [C.c_uint],
    "cuDeviceGet": [intp, C.c_int],
    "cuDevicePrimaryCtxRetain": [voidp, C.c_int],
    "cuDevicePrimaryCtxRelease_v2": [C.c_int],
    "cuCtxSetCurrent": [ptr],
    "cuCtxSynchronize": [],
    "cuMemAlloc_v2": [voidp, size],
    "cuMemFree_v2": [ptr],
    "cuMemcpyHtoD_v2": [ptr, ptr, size],
    "cuMemcpyDtoH_v2": [ptr, ptr, size],
}
for function, arguments in bindings.items():
    getattr(driver, function).argtypes = arguments
launch = library.lamq_pascal_rtr_gemv
launch.argtypes = [ptr] * 6 + [C.c_int] * 3 + [ptr]

def call(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__}: CUDA error {status}")

def load_safetensors(path):
    with path.open("rb") as f:
        nbytes = int.from_bytes(f.read(8), "little")
        metadata = json.loads(f.read(nbytes))
    types = dict(I32="<i4", F16="<f2", F32="<f4", I8="i1", U8="u1", BF16="<u2")
    return {
        key: np.memmap(path, dtype=types[value["dtype"]], mode="r",
                       offset=8 + nbytes + value["data_offsets"][0], shape=tuple(value["shape"]))
        for key, value in metadata.items() if key != "__metadata__" and value["dtype"] in types
    }

def main():
    tensors = load_safetensors(sample / "layer_00_packed.safetensors")
    tables = load_safetensors(sample / "luts.safetensors")
    key = "lin.linear_attn.in_proj_qkv."
    codes = tensors[key + "codes"]
    scales = tensors[key + "scales"].astype("float32")
    lut = tensors.get(key + "lut", tables["rtr3"]).astype("float32")
    signs = tensors[key + "s_in"].astype("float32")
    rows, words_per_row = codes.shape
    columns = signs.size
    rng = np.random.default_rng(42)
    x = rng.standard_normal(columns, dtype=np.float32) * signs / np.sqrt(np.float32(columns))
    k = 1
    while k < columns:
        view = x.reshape(-1, 2 * k)
        a, b = view[:, :k].copy(), view[:, k:].copy()
        view[:, :k], view[:, k:] = a + b, a - b
        k *= 2
    x /= np.sqrt(np.float32(columns))
    offsets = (np.arange(columns - 1, -1, -1, dtype=np.int32) * 3).copy()
    output = np.empty(rows, dtype=np.float32)

    device, context = C.c_int(), ptr()
    call(driver.cuInit, 0)
    call(driver.cuDeviceGet, C.byref(device), 0)
    call(driver.cuDevicePrimaryCtxRetain, C.byref(context), device)
    call(driver.cuCtxSetCurrent, context)
    pointers = []
    try:
        for array in (codes, offsets, scales, lut, x, output):
            gpu = ptr()
            call(driver.cuMemAlloc_v2, C.byref(gpu), array.nbytes)
            pointers.append(gpu)
            if array is not output:
                call(driver.cuMemcpyHtoD_v2, gpu, array.ctypes.data, array.nbytes)
        call(launch, *pointers, rows, columns, words_per_row, None)
        call(driver.cuCtxSynchronize)
        start = time.perf_counter()
        for _ in range(60):
            call(launch, *pointers, rows, columns, words_per_row, None)
        call(driver.cuCtxSynchronize)
        ms = (time.perf_counter()-start)*1000/60
        call(driver.cuMemcpyDtoH_v2, output.ctypes.data, pointers[-1], output.nbytes)
    finally:
        for gpu in reversed(pointers):
            call(driver.cuMemFree_v2, gpu)
        call(driver.cuCtxSetCurrent, None)
        call(driver.cuDevicePrimaryCtxRelease_v2, device)

    idx, shift = offsets // 32, offsets % 32
    for start in range(0, rows, 128):
        part = slice(start, start + 128)
        words = np.pad(codes[part].view(np.uint32), ((0, 0), (0, 1))).astype(np.uint64)
        states = ((words[:, idx] | (words[:, idx + 1] << np.uint64(32))) >> shift.astype(np.uint64)) & 4095
        weights = lut[states] * scales[part, None]
        expected = weights @ x
        np.testing.assert_allclose(output[part], expected, atol=2e-6, rtol=2e-4)
    print(f"PASS CUDA 12.4 sm_61, actual layer_00 in_proj_qkv {rows}x{columns}, NumPy parity; {ms:.2f} ms/projection")
    print(f"Device allocations for this projection only: {sum(a.nbytes for a in (codes, offsets, scales, lut, x, output))/2**20:.2f} MiB")

if __name__ == "__main__":
    main()
