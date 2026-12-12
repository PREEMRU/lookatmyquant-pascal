"""Verify actual upstream Qwen4 RMSNorm compilation and native launch on sm_61."""
import ctypes as C
import sys
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from extracted_qwen4_kernels import _q4_rmsnorm_kernel
from probe_native import call, driver, np, ptr, voidp

driver.cuModuleLoadData.argtypes = [voidp, ptr]
driver.cuModuleGetFunction.argtypes = [voidp, ptr, C.c_char_p]
driver.cuModuleUnload.argtypes = [ptr]
driver.cuLaunchKernel.argtypes = [ptr] + [C.c_uint] * 7 + [ptr, voidp, ptr]

width = 2048
eps = C.c_float(1e-6)
kernel = triton.compile(
    ASTSource(_q4_rmsnorm_kernel,
              {"X_ptr": "*bf16", "W_ptr": "*bf16", "Y_ptr": "*bf16", "eps": "fp32",
               "G_SIZE": "constexpr", "W_MOD": "constexpr", "BLOCK_D": "constexpr"},
              {"G_SIZE": width, "W_MOD": 1, "BLOCK_D": width}),
    target=GPUTarget("cuda", 61, 32),
    options={"num_warps": 8},
)
print(f"Compiled upstream RMSNorm for sm_61, {len(kernel.asm['cubin'])} bytes")
x = np.linspace(-4.0, 5.0, width, dtype=np.float32)
w = np.linspace(-0.2, 0.3, width, dtype=np.float32)
x, w = [(value.view(np.uint32) >> 16).astype(np.uint16) for value in (x, w)]
out = np.empty_like(x)

device, context, module, function = C.c_int(), ptr(), ptr(), ptr()
call(driver.cuInit, 0)
call(driver.cuDeviceGet, C.byref(device), 0)
call(driver.cuDevicePrimaryCtxRetain, C.byref(context), device)
call(driver.cuCtxSetCurrent, context)
pointers = []
try:
    cubin = C.create_string_buffer(kernel.asm["cubin"])
    call(driver.cuModuleLoadData, C.byref(module), cubin)
    call(driver.cuModuleGetFunction, C.byref(function), module, kernel.metadata.name.encode())
    for array in (x, w, out):
        gpu = ptr()
        call(driver.cuMemAlloc_v2, C.byref(gpu), array.nbytes)
        pointers.append(gpu)
        if array is not out:
            call(driver.cuMemcpyHtoD_v2, gpu, array.ctypes.data, array.nbytes)
    scratch = ptr()
    args = [*pointers, eps, scratch, scratch]
    params = (ptr * len(args))(*(C.cast(C.byref(argument), ptr) for argument in args))
    call(driver.cuLaunchKernel, function, 1, 1, 1, 256, 1, 1, kernel.metadata.shared, None, params, None)
    call(driver.cuCtxSynchronize)
    call(driver.cuMemcpyDtoH_v2, out.ctypes.data, pointers[-1], out.nbytes)
finally:
    for gpu in reversed(pointers):
        call(driver.cuMemFree_v2, gpu)
    if module:
        call(driver.cuModuleUnload, module)
    call(driver.cuCtxSetCurrent, None)
    call(driver.cuDevicePrimaryCtxRelease_v2, device)

x, w, out = [(value.astype(np.uint32) << 16).view(np.float32) for value in (x, w, out)]
expected = x * (1.0 / np.sqrt(np.mean(x * x) + eps.value)) * (1.0 + w)
np.testing.assert_allclose(out, expected, atol=1e-5, rtol=0.005)
print(f"Upstream CUDA RMSNorm, BF16 hidden width {width}: PASS, max_abs={np.max(abs(out-expected)):.7g}")
