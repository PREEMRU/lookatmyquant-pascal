// Lab only: scalar fixed-step RTR2/3/4, single matrix, original row bitstream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

template<int Bits, int Chunk>
__global__ void rtr(const float* x, const uint32_t* codes, const __half* scales,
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

extern "C" int project(int bits, const float* x, const uint32_t* codes, const __half* scales,
                       const float* levels, float* out, int rows, int width, cudaStream_t stream) {
    int blocks = (rows + 31) / 32;
    switch (bits) {
        case 2: rtr<2,16><<<blocks,256,0,stream>>>(x,codes,scales,levels,out,rows,width); break;
        case 3: rtr<3,32><<<blocks,256,0,stream>>>(x,codes,scales,levels,out,rows,width); break;
        case 4: rtr<4,8><<<blocks,256,0,stream>>>(x,codes,scales,levels,out,rows,width); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
