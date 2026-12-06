# GPU kernels 101: laptop versus Tesla T4

A set of GPU microbenchmarks compares latency, memory access, matrix multiplication and kernel launches on a MacBook Air and a Tesla T4.

**Write-up:** [GPU Kernels 101: what a GPU actually does, measured on a Tesla T4 and a MacBook](https://nandigamharikrishna.substack.com/p/gpu-kernels-101-what-a-gpu-actually).

## Question

How do launch overhead, memory access patterns, threadgroup size, divergence and fusion affect small GPU workloads on these machines?

## Setup

The laptop is a fanless MacBook Air M2 with an 8-core GPU and 16 GB unified memory, using MLX, PyTorch MPS and NumPy. The other machine is a Kaggle Tesla T4 using PyTorch CUDA, Numba CUDA and NumPy. Inputs are generated random arrays, not a dataset or model. Vector addition uses float32 arrays from 1,024 to 67,108,864 elements; matrix multiplication uses square matrices and includes T4 float16 tests. The main timings take the best of repeated runs after warmup; the charts also show a second run. The sustained T4 follow-up samples clock and power during 25 seconds of float32 matrix multiplication per size. See `blog.md` and the scripts for settings and timing methods.

## Results

These are recorded run-two values, copied directly from the named JSON files. Times and rates use the fields and units shown; CUDA wall time includes synchronization, while event bandwidth is device-timed.

| Measurement | Result | Source |
| --- | ---: | --- |
| M2 vector add, 67,108,864 elements, NumPy CPU | 57.979331975216645 GB/s | `results_run2_best.json`, `e1_vector_add` |
| M2 vector add, same size, MLX GPU | 87.86837553764957 GB/s | `results_run2_best.json`, `e1_vector_add` |
| T4 vector add, same size, CUDA events | 246.37593281989064 GB/s | `results_cuda_run2.json`, `e1_vector_add` |
| M2 matrix multiply, size 4,096, MLX | 616.9861156165989 GFLOPS | `results_run2_best.json`, `e2_matmul` |
| T4 matrix multiply, size 8,192, float32 | 3612.178533094141 GFLOPS | `results_cuda_run2.json`, `e2_matmul` |
| T4 matrix multiply, size 8,192, float16 | 22702.278562234882 GFLOPS | `results_cuda_run2.json`, `e2_matmul` |

## Reproduce

From a fresh clone, install Python dependencies in an environment appropriate for your platform. GPU benchmarks require platform-specific PyTorch and CUDA/Metal installations; use the PyTorch installation instructions for your hardware. MLX requires Apple silicon. No paid API is used; Kaggle accelerator availability and account restrictions are external to this repository.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
# CPU-only: rebuild the comparison charts, sustained chart, diagrams and HTML
python make_figures.py
python make_figure_sustained.py
python make_diagrams.py
python build_html.py
```

The chart scripts read the committed JSON and produce figures; they do not rebuild JSON tables or run benchmarks. The sustained chart also contains annotations from the write-up. To collect new data, run the following on the respective GPU. These commands overwrite their output files; preserve the committed results before running them. The CUDA follow-up also requires `nvidia-smi` and a CUDA-capable environment. Set `RESULTS_DIR` to redirect CUDA output; it defaults to the current directory.

```sh
# Apple silicon with Metal (omit --quick for the full sweep)
python experiments.py --quick
# NVIDIA CUDA GPU
RESULTS_DIR=output python kaggle_cuda/kernel.py
RESULTS_DIR=output python kaggle_devquery/kernel.py
```

The Kaggle metadata files describe the original hosted jobs; configure your own account and accelerator to use them. The benchmarks can take substantial time and memory. Figure generation is CPU-only and does not require the benchmark dependencies to be imported.

## Repository layout

- `experiments.py`, `kaggle_cuda/`, `kaggle_devquery/`: benchmark and follow-up scripts.
- `results*.json`, `stride_e4*.json`, `kaggle_out*/`, `results/`: recorded measurements.
- `make_figures.py`, `make_figure_sustained.py`, `make_diagrams.py`: chart and diagram generators; `figures/` contains their outputs.
- `blog.md`, `blog.html`: write-up and rendered copy; older drafts are retained for context.

## Licences

Code is MIT licensed; see `LICENSE`. No models or datasets were used or are redistributed. The experiments generate their input arrays locally. GPU drivers, SDKs and Python dependencies are separately licensed and are not bundled.

## Caveats

These are teaching microbenchmarks on two specific machines, with limited runs, not a general hardware comparison. The fanless Mac varied substantially between runs; matrix multiplication results are especially noisy. The original Mac stride sweep used powers of two and revisited a shrinking subset of the array; the comparison chart uses the corrected odd-stride runs. The earlier T4 short-burst matrix throughput was not reproduced in the separate sustained test, and clocks were not recorded during the main runs. Sustained clock sample times in the chart are estimates because timestamps were not saved. The memory transaction and fusion explanations were not verified with a profiler or generated-code inspection. No TPU experiment was run. See `blog.md` for further limitations.
