#include <cuda_runtime.h>
#include <iostream>
#include <vector>

__global__ void matrix_vector_dot_kernel(
    const float* matrix,
    const float* vector,
    float* result,
    int rows,
    int cols
) {
    // Implement the kernel to compute matrix-vector dot product
    // Each thread computes one element of the result vector
    int ty = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    if (ty >= rows) return;
    for(int i{}; i < cols; i++) {
        sum += matrix[ty * cols + i] * vector[i];
    }
    result[ty] = sum;
}

std::vector<float> matrix_dot_vector(const std::vector<std::vector<float>>& matrix, const std::vector<float>& vec) {
    // Return empty vector if dimensions don't match
    int M = matrix.size();
    int N = matrix[0].size();
    int N2 = vec.size();
    if (N != N2) {
        return {-1};
    }
    // 1. Allocate device memory
    std::vector<float> flat_matrix(M * N);
    for(int i{}; i < M; i++) {
        std::copy(matrix[i].begin(), matrix[i].end(), flat_matrix.begin() + (i * N));
    }
    float *d_mat, *d_list, *result;
    cudaMalloc(&d_mat, sizeof(float) * M * N);
    cudaMalloc(&d_list, sizeof(float) * N);
    cudaMalloc(&result, sizeof(float) * M);
    // 2. Copy data to device
    cudaMemcpy(d_mat, flat_matrix.data(), sizeof(float) * M * N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_list, vec.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    // 3. Launch kernel
    dim3 dimBlock(16);
    dim3 dimGrid((M  + dimBlock.x - 1) / dimBlock.x);
    matrix_vector_dot_kernel<<<dimGrid,dimBlock>>>(d_mat, d_list, result, M, N);
    // 4. Copy result back
    std::vector<float> fin_res(M);
    cudaMemcpy(fin_res.data(), result, sizeof(float) * M, cudaMemcpyDeviceToHost);
    // 5. Free memory and return result
    cudaFree(d_list);
    cudaFree(d_mat);
    cudaFree(result);
    return fin_res;
}
