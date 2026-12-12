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

template<int Bits, int Chunk>
__global__ void rtr_gemv(const float* x, const uint32_t* codes, const __half* scales,
                    const float* lut, float* out, int rows, int width) {
    constexpr int rows_per_warp = 4;
    constexpr int words = Chunk * Bits / 32;
    __shared__ float levels[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x)
        levels[i] = lut[i];
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * rows_per_warp;
    const int chunks = width / Chunk;
    float sums[rows_per_warp] = {};
    // The row stores chunks in reverse order. A state may span into the next word.
    for (int c = lane; c < chunks; c += 32) {
        #pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            if (first + r >= rows) continue;
            const uint32_t* src = codes + (first + r) * (width * Bits / 32) + (chunks - c - 1) * words;
            uint32_t data[words + 1];
            #pragma unroll
            for (int i = 0; i < words; ++i) data[i] = __ldg(src + i);
            data[words] = c > 0 ? __ldg(src + words) : 0;
            #pragma unroll
            for (int p = 0; p < Chunk; ++p) {
                const int bit = (Chunk - 1 - p) * Bits;
                uint32_t state = data[bit / 32] >> (bit % 32);
                if (bit % 32 > 20) state |= data[bit / 32 + 1] << (32 - bit % 32);
                sums[r] = __fmaf_rn(levels[state & 4095], __ldg(x + c * Chunk + p), sums[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        float total = sums[r];
        #pragma unroll
        for (int i = 16; i; i /= 2) total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, i));
        if (lane == 0 && first + r < rows)
            out[first + r] = __fmul_rn(total, __half2float(scales[first + r]));
    }
}

template<int Bits, int Chunk>
void launch_rtr_projection(const float* x, const torch::Tensor& codes, const torch::Tensor& scales,
                           const torch::Tensor& levels, float* out, int rows, int width, cudaStream_t stream) {
    rtr_gemv<Bits, Chunk><<<(rows + 31) / 32, 256, 0, stream>>>(
        x, static_cast<const uint32_t*>(codes.data_ptr()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        levels.data_ptr<float>(), out, rows, width);
}

torch::Tensor launch_pascal_rtr(torch::Tensor x, std::vector<int64_t> bits,
                               std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scales,
                               std::vector<torch::Tensor> luts, std::vector<int64_t> rows) {
    const auto count = rows.size();
    TORCH_CHECK(count > 0 && count <= 8 && bits.size() == count && codes.size() == count &&
                scales.size() == count && luts.size() == count, "invalid Pascal RTR group");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() &&
                x.dim() == 2 && x.size(0) == static_cast<int64_t>(count), "invalid Pascal RTR input");
    const int64_t width = x.size(1);
    for (size_t i = 0; i < count; ++i) {
        const auto k = bits[i];
        const auto m = rows[i];
        const int chunk = k == 2 ? 16 : k == 3 ? 32 : k == 4 ? 8 : 0;
        TORCH_CHECK(chunk && width > 0 && width <= INT32_MAX / k && width % chunk == 0 &&
                    m > 0 && m <= INT32_MAX - 31 && m * (width * k / 32) <= INT32_MAX,
                    "invalid Pascal RTR dimensions");
        const auto& c = codes[i];
        const auto& s = scales[i];
        const auto& lut = luts[i];
        TORCH_CHECK(c.device() == x.device() && c.is_contiguous() &&
                    (c.scalar_type() == at::kByte || c.scalar_type() == at::kInt ||
                     c.scalar_type() == at::kUInt32) &&
                    c.nbytes() == m * width * k / 8 &&
                    reinterpret_cast<uintptr_t>(c.data_ptr()) % alignof(uint32_t) == 0,
                    "invalid Pascal RTR codes");
        TORCH_CHECK(s.device() == x.device() && s.is_contiguous() &&
                    s.scalar_type() == at::kHalf && s.dim() == 1 && s.size(0) == m,
                    "invalid Pascal RTR scales");
        TORCH_CHECK(lut.device() == x.device() && lut.is_contiguous() &&
                    lut.scalar_type() == at::kFloat && lut.dim() == 1 && lut.size(0) == 4096,
                    "invalid Pascal RTR LUT");
    }

    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    auto y = torch::empty({std::accumulate(rows.begin(), rows.end(), int64_t{0})}, x.options());
    float* dest = y.data_ptr<float>();
    for (size_t i = 0; i < count; ++i) {
        const float* input = x.data_ptr<float>() + i * width;
        switch (bits[i]) {
            case 2: launch_rtr_projection<2, 16>(input, codes[i], scales[i], luts[i], dest, rows[i], width, stream); break;
            case 3: launch_rtr_projection<3, 32>(input, codes[i], scales[i], luts[i], dest, rows[i], width, stream); break;
            case 4: launch_rtr_projection<4, 8>(input, codes[i], scales[i], luts[i], dest, rows[i], width, stream); break;
        }
        dest += rows[i];
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
