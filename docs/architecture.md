# Architecture
Host launches HIP grids; workgroups map to GPU execution resources. RDNA workgroup processors contain compute units; wavefronts execute SIMD instructions. gfx1201 commonly uses wave32. LDS is workgroup-local scratchpad, not a cache. Registers hold accumulators. Global memory is backed by VRAM and caches.
Naive GEMM repeats operand loads. Tiled GEMM cooperatively loads two 16x16 tiles into LDS and synchronizes before reuse. Register GEMM computes two output columns per thread, sharing A loads.
