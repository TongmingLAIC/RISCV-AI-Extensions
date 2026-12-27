// Dense counterpart of ptx/ampere_dense.ptx, using logical matrices as input.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

constexpr int M = 16, N = 8, K = 16;

struct Inputs {
    __half a[M][K];
    __half b[K][N];
    float c[M][N];
};

__device__ unsigned pack_pair(__half low, __half high) {
    return __half_as_ushort(low) | (static_cast<unsigned>(__half_as_ushort(high)) << 16);
}

// One complete warp computes one tile. The arrays are row-major in memory.
__global__ void dense_mma(const Inputs *in, float *out) {
    const int group = threadIdx.x / 4;
    const int pair = 2 * (threadIdx.x % 4);

    // PTX m16n8k16 fragments: four A registers span two rows and both K halves.
    const unsigned a0 = pack_pair(in->a[group][pair], in->a[group][pair + 1]);
    const unsigned a1 = pack_pair(in->a[group + 8][pair], in->a[group + 8][pair + 1]);
    const unsigned a2 = pack_pair(in->a[group][pair + 8], in->a[group][pair + 9]);
    const unsigned a3 = pack_pair(in->a[group + 8][pair + 8], in->a[group + 8][pair + 9]);
    // Gather pairs down a column of B for the .col operand.
    const unsigned b0 = pack_pair(in->b[pair][group], in->b[pair + 1][group]);
    const unsigned b1 = pack_pair(in->b[pair + 8][group], in->b[pair + 9][group]);

    float d0 = in->c[group][pair];
    float d1 = in->c[group][pair + 1];
    float d2 = in->c[group + 8][pair];
    float d3 = in->c[group + 8][pair + 1];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

    const int offset = group * N + pair;
    out[offset] = d0;
    out[offset + 1] = d1;
    out[offset + 8 * N] = d2;
    out[offset + 8 * N + 1] = d3;
}

void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) check_cuda((call), #call)

Inputs uniform(float a, float b, float c) {
    Inputs in;
    for (auto &row : in.a)
        for (auto &x : row) x = __float2half(a);
    for (auto &row : in.b)
        for (auto &x : row) x = __float2half(b);
    for (auto &row : in.c)
        for (auto &x : row) x = c;
    return in;
}

Inputs layout_case() {
    // Small binary fractions keep every partial sum exact in FP32. Distinct
    // accumulator offsets make misplaced outputs visible even for equal dots.
    Inputs in;
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k)
            in.a[i][k] = __float2half(((3 * i + 5 * k) % 17 - 8) * 0.25f);
        for (int j = 0; j < N; ++j)
            in.c[i][j] = (i * N + j + 1) / 1024.0f;
    }
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j)
            in.b[k][j] = __float2half(((7 * k + 3 * j) % 19 - 9) * 0.5f);
    return in;
}

bool run_case(const char *name, const Inputs &in, Inputs *device_in, float *device_out) {
    float actual[M][N];
    CUDA_CHECK(cudaMemcpy(device_in, &in, sizeof(in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(device_out, 0xff, sizeof(actual)));  // Unwritten outputs stay NaN.
    dense_mma<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(actual, device_out, sizeof(actual), cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float expected = in.c[i][j];
            for (int k = 0; k < K; ++k)
                expected += __half2float(in.a[i][k]) * __half2float(in.b[k][j]);
            if (actual[i][j] != expected) {
                if (errors == 0)
                    std::fprintf(stderr, "%s D[%d][%d]: GPU %.9g, CPU %.9g\n",
                                 name, i, j, actual[i][j], expected);
                ++errors;
            }
        }
    }
    std::printf("%s: %d/%d outputs match\n", name, M * N - errors, M * N);
    return errors == 0;
}

int main() {
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::printf("%s (sm_%d%d)\n", device.name, device.major, device.minor);
    if (device.major < 8) {
        std::fprintf(stderr, "This MMA shape requires compute capability 8.0 or newer.\n");
        return EXIT_FAILURE;
    }

    Inputs *device_in;
    float *device_out;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(Inputs)));
    CUDA_CHECK(cudaMalloc(&device_out, M * N * sizeof(float)));
    // The first two cases use the dense sm86 values from gpu_check.py.
    const bool unit = run_case("unit", uniform(1, 1, 3), device_in, device_out);
    const bool signed_case = run_case("signed", uniform(-1, 2, -2), device_in, device_out);
    const bool layout = run_case("layout", layout_case(), device_in, device_out);
    CUDA_CHECK(cudaFree(device_out));
    CUDA_CHECK(cudaFree(device_in));
    return unit && signed_case && layout ? EXIT_SUCCESS : EXIT_FAILURE;
}
