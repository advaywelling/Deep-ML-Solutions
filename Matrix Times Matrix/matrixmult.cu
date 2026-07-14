#include <cuda_runtime.h>
#include <iostream>
#include <vector>

__global__ void matmul_kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    // Implement the kernel for matrix multiplication C = A * B
    // A is M x K, B is K x N, C is M x N
    __shared__ float share_a[16][16];
    __shared__ float share_b[16][16];
    int by = blockIdx.y;
    int bx = blockIdx.x;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row = by * blockDim.y + ty;
    int col = bx * blockDim.x + tx;

    float sum = 0;
    for(int i{}; i < ((K + 15) / 16); i++) {
        share_a[ty][tx] = (row < M && ((i * 16 + tx) < K)) ? A[(row * K) + (i * 16 + tx)] : 0.0f;
        share_b[ty][tx] = (col < N && (i * 16 + ty) < K) ? B[(i * 16 + ty) * N + col] : 0.0f;

        __syncthreads();
        for(int j{}; j < 16; j++) {
            sum += share_a[ty][j] * share_b[j][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

std::vector<std::vector<float>> matrixmul(
    const std::vector<std::vector<float>>& a,
    const std::vector<std::vector<float>>& b
) {
    // Return {-1} if dimensions don't align
    int M = a.size();
    int K = a[0].size();
    int K2 = b.size();
    int N = b[0].size();
    if (K != K2) return {{-1}};
    // 1. Allocate device memory
    std::vector<float> flat_a(M*K);
    std::vector<float> flat_b(K*N);
    for (int i{}; i < M; i++) {
        std::copy(a[i].begin(), a[i].end(), flat_a.begin() + i*K);
    }
    for (int i{}; i < K; i++) {
        std::copy(b[i].begin(), b[i].end(), flat_b.begin() + i*N);
    }
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, M * K * sizeof(float));
    cudaMalloc(&d_b, K * N * sizeof(float));
    cudaMalloc(&d_c, M * N * sizeof(float));
    // 2. Copy data to device
    cudaMemcpy(d_a, flat_a.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, flat_b.data(), K * N * sizeof(float), cudaMemcpyHostToDevice);
    // 3. Launch kernel
    dim3 block_size(16,16);
    dim3 grid_size((N + block_size.x - 1) / block_size.x, (M + block_size.y - 1) / block_size.y);
    matmul_kernel<<<grid_size,block_size>>>(d_a, d_b, d_c, M, K, N);
    // 4. Copy result back
    std::vector<float> flat_c(M * N);
    cudaMemcpy(flat_c.data(), d_c, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    // 5. Free memory and return result
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    std::vector<std::vector<float>> result(M, std::vector<float>(N));
    for(int i{}; i < M; i++) {
        std::copy(flat_c.begin() + i * N, flat_c.begin() + (i+1)*N, result[i].begin());
    }
    return result;
}
