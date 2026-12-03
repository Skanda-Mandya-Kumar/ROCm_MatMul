# ROCm MatMul — AMD GPU AI acceleration

A progressive HIP GEMM implementation targeting AMD Radeon AI PRO R9700 (gfx1201), with Transformer prefill projection workloads. This is an educational GPU kernel project, not a complete LLM inference engine.

## Architecture

```mermaid
flowchart TD
 A[CPU host and reference] --> B[HIP runtime]
 B --> C[GPU global memory]
 C --> D[LDS operand tiles]
 D --> E[SIMD wavefronts and registers]
 E --> F[Output matrix]
 C --> G[rocWMMA matrix example]
 G --> F
 C --> H[rocBLAS baseline]
 H --> F
```

| Implementation | Strategy |
|---|---|
| CPU | Double accumulation reference |
| Naive HIP | One output per thread |
| LDS tiled | 16x16 cooperative tiles |
| Register tiled | Two output columns per thread |
| rocBLAS | Standalone FP32 library comparison |
| rocWMMA | Standalone FP16 16x16 tile, FP32 accumulation |

The custom kernels use row-major A[M,K], B[K,N], C[M,N]. LDS tiles reduce repeated global loads; register tiling reuses A operands. RDNA wavefronts execute SIMD operations, while WMMA exposes cooperative matrix instructions. See [architecture](docs/architecture.md) and [optimization](docs/optimization.md).

## Build and run

Install a ROCm release supporting your GPU, HIP compiler, CMake 3.21+, C++ compiler and Python 3. Verify your device using rocminfo. Optional examples require rocBLAS and rocWMMA development packages.

```bash
git clone https://github.com/Skanda-Mandya-Kumar/ROCm_MatMul.git
cd ROCm_MatMul
bash scripts/test_cpu.sh
GPU_ARCH=gfx1201 bash scripts/build.sh
ctest --test-dir build --output-on-failure
./build/matmul 128 768 768
python3 scripts/benchmark.py > benchmark.csv
python3 scripts/prefill_shapes.py
```

If CMake cannot locate ROCm, configure with its installation prefix and HIP Clang compiler. Use the architecture reported by rocminfo for other GPUs.

## AI prefill motivation

Transformer Q/K/V, output and FFN projections are GEMMs. Processing many prompt tokens together creates opportunities for reuse and matrix acceleration. Decode typically has smaller batch dimensions and may be limited by memory traffic. This project generates representative projection shapes; attention, KV-cache runtime and complete model inference are not implemented.

## Performance methodology

Each custom kernel performs a warmup and ten timed launches using HIP events. Timing excludes host transfers and CPU reference. Every output is compared with the reference using absolute and relative tolerances. TFLOPS = 2MNK / (milliseconds * 1e9). Report hardware and software versions with results.

```bash
python3 scripts/roofline.py 128 768 768 --peak 10 --bandwidth 100
rocprofv3 --kernel-trace -- ./build/matmul 128 768 768
```

The roofline inputs above are illustrative, not R9700 specifications.

## Documentation

- [Architecture](docs/architecture.md)
- [Prefill workloads](docs/prefill.md)
- [Numerics](docs/numerics.md)
- [Profiling](docs/profiling.md)
- [Roofline](docs/roofline.md)
- [Optional rocBLAS and rocWMMA examples](docs/validation.md)
- [Results policy](results/README.md)

## Status

Source implementation supplied; GPU compilation, execution and hardware measurements are pending. No speedup or throughput claims are made. General mixed-precision WMMA GEMM, hipBLASLt, vectorized loads, autotuning and full Transformer integration are future work.
