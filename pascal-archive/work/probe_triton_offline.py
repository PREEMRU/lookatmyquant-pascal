"""Isolate Triton sm_61 compilation and launch from PyTorch."""
import ctypes as C
import sys
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from probe_native import call, driver, np, ptr, voidp


@triton.jit
def vector_add(x, y, out, N: tl.constexpr):
    index = tl.arange(0, N)
    tl.store(out + index, tl.load(x + index) + tl.load(y + index))


@triton.jit
def matrix_dot(x, y, out, N: tl.constexpr):
    rows = tl.arange(0, N)
    x_val = tl.load(x + rows[:, None]*N + rows[None, :])
    y_val = tl.load(y + rows[:, None]*N + rows[None, :])
    z = tl.dot(x_val, y_val, input_precision="ieee", out_dtype=tl.float32)
    tl.store(out + rows[:, None]*N + rows[None, :], z)


def run(compiled, x, y, result):
    driver.cuModuleLoadData.argtypes = [voidp, ptr]
    driver.cuModuleGetFunction.argtypes = [voidp, ptr, C.c_char_p]
    driver.cuModuleUnload.argtypes = [ptr]
    driver.cuLaunchKernel.argtypes = [ptr] + [C.c_uint] * 7 + [ptr, voidp, ptr]
    device, context = C.c_int(), ptr()
    call(driver.cuInit, 0)
    call(driver.cuDeviceGet, C.byref(device), 0)
    call(driver.cuDevicePrimaryCtxRetain, C.byref(context), device)
    call(driver.cuCtxSetCurrent, context)
    pointers = []
    module, function = ptr(), ptr()
    try:
        cubin = C.create_string_buffer(compiled.asm["cubin"])
        call(driver.cuModuleLoadData, C.byref(module), cubin)
        call(driver.cuModuleGetFunction, C.byref(function), module, compiled.metadata.name.encode())
        for array in (x, y, result):
            gpu = ptr()
            call(driver.cuMemAlloc_v2, C.byref(gpu), array.nbytes)
            pointers.append(gpu)
            if array is not result:
                call(driver.cuMemcpyHtoD_v2, gpu, array.ctypes.data, array.nbytes)
        params = (ptr * len(pointers))(*(C.cast(C.byref(gpu), ptr) for gpu in pointers))
        call(driver.cuLaunchKernel, function, 1, 1, 1, 128, 1, 1, compiled.metadata.shared, None, params, None)
        call(driver.cuCtxSynchronize)
        call(driver.cuMemcpyDtoH_v2, result.ctypes.data, pointers[-1], result.nbytes)
    finally:
        for gpu in reversed(pointers):
            call(driver.cuMemFree_v2, gpu)
        if module:
            call(driver.cuModuleUnload, module)
        call(driver.cuCtxSetCurrent, None)
        call(driver.cuDevicePrimaryCtxRelease_v2, device)


case = sys.argv[1]
fn = vector_add if case == "vector" else matrix_dot
typ = "fp32" if case == "vector" else case
length = 256 if case == "vector" else 32
gpu_target = GPUTarget("cuda", 61, 32)
kernel = triton.compile(
    ASTSource(fn, {"x": "*" + typ, "y": "*" + typ, "out": "*fp32", "N": "constexpr"}, {"N": length}),
    target=gpu_target,
    options={"num_warps": 4},
)
print(f"Compiled {case} with Triton {triton.__version__} for {gpu_target}, {len(kernel.asm['cubin'])} bytes")
seed = np.random.default_rng(42)
shape = (length,) if case == "vector" else (length, length)
x, y = [seed.uniform(-1, 1, size=shape).astype(np.float32) for _ in range(2)]
result = np.empty_like(x)
if typ == "bf16":
    x, y = [(a.view(np.uint32) >> 16).astype(np.uint16) for a in (x, y)]
    a, b = [(t.astype(np.uint32) << 16).view(np.float32) for t in (x, y)]
elif typ == "fp16":
    x, y = x.astype(np.float16), y.astype(np.float16)
    a, b = x.astype(np.float32), y.astype(np.float32)
else:
    a, b = x, y
run(kernel, x, y, result)
expected = a + b if case == "vector" else a @ b
np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)
print(f"Actual GTX 1070 launch and result: PASS, max_abs={np.max(abs(result - expected)):.7g}")
