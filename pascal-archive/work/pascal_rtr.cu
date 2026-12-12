#include <cuda_runtime.h>
#include <cstdint>

// One warp per row. Bit offsets are computed from the checkpoint's format.
__global__ void rtr_gemv(
    const uint32_t* codes, const int32_t* offsets, const float* scales,
    const float* lut, const float* activation, float* output,
    int rows, int columns, int words_per_row) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const uint32_t* packed = codes + row * words_per_row;
    float sum = 0.0f;
    for (int col = lane; col < columns; col += 32) {
        const int bit = offsets[col];
        const int word = bit / 32;
        const int shift = bit % 32;
        uint32_t state = packed[word] >> shift;
        if (shift > 20 && word + 1 < words_per_row) {
            state |= packed[word + 1] << (32 - shift);
        }
        const float weight = lut[state & 4095u] * scales[row];
        sum = fmaf(weight, activation[col], sum);
    }
    for (int distance = 16; distance > 0; distance /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, distance);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}

extern "C" int lamq_pascal_rtr_gemv(
    const uint32_t* codes, const int32_t* offsets, const float* scales,
    const float* lut, const float* activation, float* output,
    int rows, int columns, int words_per_row, cudaStream_t stream) {
    constexpr int threads = 128;
    constexpr int rows_per_block = threads / 32;
    const int blocks = (rows + rows_per_block - 1) / rows_per_block;
    rtr_gemv<<<blocks, threads, 0, stream>>>(
        codes, offsets, scales, lut, activation, output, rows, columns, words_per_row);
    return static_cast<int>(cudaGetLastError());
}

// Lloyd–Max codes progress from the least significant bits of each byte.
__global__ void lm_gemv(
    const uint8_t* codes, const float* scales, const float* lut,
    const float* activation, float* output, int rows, int columns, int bits) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const uint8_t* packed = codes + row * (columns * bits / 8);
    const int mask = (1 << bits) - 1;
    float sum = 0.0f;
    for (int col = lane; col < columns; col += 32) {
        const int offset = col * bits;
        const int index = offset / 8;
        const int shift = offset % 8;
        int code = packed[index] >> shift;
        if (shift + bits > 8) {
            code |= static_cast<int>(packed[index + 1]) << (8 - shift);
        }
        const float weight = lut[code & mask] * scales[row];
        sum = fmaf(weight, activation[col], sum);
    }
    for (int distance = 16; distance > 0; distance /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, distance);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}

extern "C" int lamq_pascal_lm_gemv(
    const uint8_t* codes, const float* scales, const float* lut,
    const float* activation, float* output, int rows, int columns,
    int bits, cudaStream_t stream) {
    constexpr int threads = 128;
    constexpr int rows_per_block = threads / 32;
    const int blocks = (rows + rows_per_block - 1) / rows_per_block;
    lm_gemv<<<blocks, threads, 0, stream>>>(
        codes, scales, lut, activation, output, rows, columns, bits);
    return static_cast<int>(cudaGetLastError());
}
