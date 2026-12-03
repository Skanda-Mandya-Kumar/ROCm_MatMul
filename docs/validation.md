Run CPU test, CMake build and CTest first. Optional examples (requires installed headers and libraries):

```sh
hipcc --offload-arch=gfx1201 -Iinclude examples/rocblas.hip -lrocblas -o build/rocblas_demo
hipcc --offload-arch=gfx1201 -Iinclude examples/wmma.hip -o build/wmma_demo
./build/rocblas_demo
./build/wmma_demo
```
The WMMA example computes one aligned 16x16 tile with FP16 inputs and FP32 accumulation. It is not a general GEMM. Neither optional example has been compiled on target hardware. hipBLASLt and full Transformer execution remain future work.