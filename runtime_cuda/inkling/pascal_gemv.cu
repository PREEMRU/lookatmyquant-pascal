#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <numeric>
#include <vector>

template<int Bits, int RowsPerWarp>
__global__ void fixed_lut_gemv(const float* x, const uint32_t* codes, const __half* scales,
                               const float* lut, float* out, int m, int n) {
    constexpr int chunk = Bits == 8 ? 8 : (Bits == 5 ? 32 : 16);
    constexpr int words = (chunk * Bits) / 32;
    constexpr int table_size = 1 << Bits;
    __shared__ float table[table_size];
    for (int i = threadIdx.x; i < table_size; i += blockDim.x) {
        table[i] = lut[i];
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_count = blockDim.x >> 5;
    const int first = blockIdx.x * (RowsPerWarp * warp_count) + warp * RowsPerWarp;
    const int nch = n / chunk;
    __syncthreads();
    float partial[RowsPerWarp] = {};
    for (int c = lane; c < nch; c += 32) {
        float xv[chunk];
        #pragma unroll
        for (int p = 0; p < chunk; ++p) {
            xv[p] = __ldg(x + c * chunk + p);
        }
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int row = first + r;
            if (row >= m) {
                continue;
            }
            const uint32_t* ptr = codes + (row * nch + c) * words;
            uint32_t w[words];
            #pragma unroll
            for (int k = 0; k < words; ++k) {
                w[k] = __ldg(ptr + k);
            }
            #pragma unroll
            for (int p = 0; p < chunk; ++p) {
                const int start = p * Bits;
                uint32_t index = w[start / 32] >> (start % 32);
                if (start % 32 + Bits > 32) {
                    index |= w[start / 32 + 1] << (32 - start % 32);
                }
                partial[r] = __fmaf_rn(table[index & (table_size - 1)], xv[p], partial[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        float acc = partial[r];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, offset));
        }
        if (lane == 0 && first + r < m) {
            out[first + r] = __fmul_rn(acc, __half2float(scales[first + r]));
        }
    }
}

template<int Bits>
void launch_projection(const float* x, const torch::Tensor& codes, const torch::Tensor& scales,
                       const torch::Tensor& lut, float* out, int m, int n, cudaStream_t stream) {
    constexpr int rows_per_warp = 8;
    constexpr int warps = 4;
    int blocks = (m + rows_per_warp * warps - 1) / (rows_per_warp * warps);
    fixed_lut_gemv<Bits, rows_per_warp><<<blocks, 32 * warps, 0, stream>>>(
        x, static_cast<const uint32_t*>(codes.data_ptr()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        lut.data_ptr<float>(), out, m, n);
}

torch::Tensor launch_pascal_gemv(torch::Tensor x, std::vector<int64_t> bits,
                                 std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scales,
                                 std::vector<torch::Tensor> luts, std::vector<int64_t> rows) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    auto y = torch::empty({std::accumulate(rows.begin(), rows.end(), int64_t{0})}, x.options());
    float* dest = y.data_ptr<float>();
    int n = x.size(1);
    for (size_t i = 0; i < rows.size(); ++i) {
        const float* input = x.data_ptr<float>() + i * n;
        switch (bits[i]) {
            case 4: launch_projection<4>(input, codes[i], scales[i], luts[i], dest, rows[i], n, stream); break;
            case 5: launch_projection<5>(input, codes[i], scales[i], luts[i], dest, rows[i], n, stream); break;
            case 6: launch_projection<6>(input, codes[i], scales[i], luts[i], dest, rows[i], n, stream); break;
            case 8: launch_projection<8>(input, codes[i], scales[i], luts[i], dest, rows[i], n, stream); break;
            default: TORCH_CHECK(false, "unsupported fixed-rate LUT format");
        }
        dest += rows[i];
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
