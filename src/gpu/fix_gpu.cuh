#pragma once
#include <nvtx3/nvtx3.hpp>
#include <cuda/std/span>
#include <cuda/buffer>
#include <cuda/atomic>

cuda::device_buffer<int> fix_image_gpu(cuda::std::span<const int> buffer, cuda::stream& stream,
                                       cuda::device_memory_pool_ref& mr, int image_size);
void compute_total_gpu(cuda::std::span<const int> pixels, cuda::std::span<int> scratch,
                       int& host_total, cuda::stream& stream, cuda::device_memory_pool_ref& mr);
