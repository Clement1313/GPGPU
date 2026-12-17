# IRGPUA — CUDA image repair

## Dependencies

- **CMake 3.26.4 or newer** and **Git** to configure the build and fetch libraries.
- **NVIDIA CUDA Toolkit** (`nvcc`) and an **NVIDIA GPU** with a compatible driver. Even `cpu` mode uses CUDA to allocate pinned host memory.
- **CUDA-compatible C++ compiler** with **OpenMP** support.

CMake uses CPM to fetch **CCCL** (`v3.5.0.dev`, including CUB and Thrust) and **NVTX** (`v3.3.0-c-cpp`) on first configuration.

## Build and run

Place the course images in `dataset/`, then run from the repository root.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/main --input dataset/ --mode gpu --stats
```

`--input` takes a `Broken#<id>.pgm` file or scans a directory of dataset images recursively. The program writes `Image#<id>.pgm` files in the current directory and prints their pixel sums in ascending order. `--stats` shows the total and average processing time, excluding file loading and output writing.

## Modes

| Mode | Purpose |
| --- | --- |
| `cpu` (default) | CPU reference implementation |
| `gpu` | Handwritten CUDA kernels with a grid-wide scan and up to eight streams for batch processing |
| `industrial` | GPU implementation based on CUB and Thrust |
| `check` / `check-industrial` | Compare the handwritten or industrial GPU implementation against the CPU reference |

## Validate the GPU results

```bash
./build/main --input dataset/ --mode check
./build/main --input dataset/ --mode check-industrial
```

Both modes compare every pixel and each image's sum. Look for `[CHECK] OK` in the output, since a mismatch can still return exit status `0`.

The handwritten GPU mode includes NVTX markers for profiling in Nsight Systems.
