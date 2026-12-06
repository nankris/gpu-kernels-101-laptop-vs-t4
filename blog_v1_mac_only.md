# GPU Kernels 101: what a GPU actually does, measured on a laptop

Most explanations of GPUs start with "thousands of cores" and stop there. That tells you nothing about why your code is slow. This post starts from zero, explains CPUs, GPUs and TPUs, and then runs seven small experiments on a fanless MacBook Air M2 so you can see each idea show up as a number. Every figure in this post comes from a script you can rerun. Where my first attempt was wrong, I say so.

## Part 1. What is a kernel?

Not the operating system kernel. In GPU programming, a kernel is a small function that you launch on the GPU, and the GPU runs that same function many times at once on different data. NVIDIA's CUDA guide defines it plainly: a function invoked for execution on the GPU is, for historical reasons, called a kernel, and launching it starts many threads running that code in parallel.

Here is a complete kernel. It adds two arrays. This is the one I actually ran, written for Apple's Metal language through MLX:

```
uint i = thread_position_in_grid.x;
if (i < N) { out[i] = a[i] + b[i]; }
```

Each thread gets its own `i`, adds one pair of numbers and writes one result. If you launch 67 million threads, you add 67 million pairs. There is no loop. The loop is the hardware.

For comparison, the same idea in CUDA looks like this. I did not run this snippet in this post, it is here to show how close the two languages are:

```
__global__ void vadd(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
// launch: vadd<<<(n + 255) / 256, 256>>>(a, b, out, n);
```

## Part 2. CPU versus GPU: latency versus throughput

A CPU has a few big, clever cores. Each one is built to finish a single task as fast as possible, with big caches to hide the delay of reaching main memory. A GPU has a very large number of simple execution units and is built to finish millions of small tasks per second. The usual textbook explanation is that it hides slow memory by switching to other threads while one waits. I did not test that here.

![CPU versus GPU](figures/d1_cpu_vs_gpu.png)

The consequence matters more than the diagram. A GPU is not a faster CPU. It is a different trade. If your job is one long chain of dependent steps, the CPU wins. If your job is the same simple operation over a huge pile of data, the GPU can win. Experiment 1 shows both sides of that.

## Part 3. Inside a GPU, using the Tesla T4 as the example

I use the NVIDIA T4 because it is the free GPU in Google Colab and the one I am running another experiment on this week. NVIDIA's datasheet lists 2,560 CUDA cores, 320 Tensor Cores, 8.1 TFLOPS of single precision, 65 TFLOPS of mixed precision FP16, and 16 GB of GDDR6 memory at 300 GB/s, in a 70 watt card.

Those cores are not independent. They are grouped into streaming multiprocessors, or SMs. The CUDA guide describes a GPU as a collection of SMs, and each SM has its own register file, a unified data cache and functional units. The Turing whitepaper puts 64 FP32 cores in each SM. Dividing 2,560 by 64 gives 40 SMs on a T4. That 40 is my arithmetic from two sources, not a number printed in the datasheet.

### The thread hierarchy

When you launch a kernel you launch a grid. The grid is split into blocks. Each block goes to one SM. Inside a block, threads are grouped into warps of 32. The CUDA guide says a warp executes in a Single Instruction Multiple Threads style: all 32 threads run the same code at the same moment, though each may follow a different branch.

![Thread hierarchy](figures/d2_thread_hierarchy.png)

Two things follow from this and both show up in the experiments below. First, if the 32 threads of a warp disagree on an `if`, the hardware runs both paths one after the other. Second, if the 32 threads of a warp read neighbouring memory addresses, the hardware can serve them together. If they read scattered addresses, it cannot.

### The memory ladder

A GPU has several kinds of memory. Registers are private to one thread and fastest. Shared memory and L1 cache sit in the SM and are shared by the threads of a block. Global memory is the GPU's DRAM, visible to every SM, and it is the biggest and slowest. The CUDA guide notes that the exact sizes differ between GPU generations, so I give no sizes here.

![Memory ladder](figures/d3_memory_ladder.png)

Most GPU performance work is moving data up this ladder and reusing it before it goes back down.

## Part 4. What a TPU does differently

A TPU is built around one idea: matrix multiplication is most of what a neural network does, so build a chip around a matrix multiplier. Google's first TPU paper describes a Matrix Multiply Unit with 256 by 256 multiply and accumulate cells working on 8 bit integers, feeding 4 MiB of 32 bit accumulators. It uses systolic execution: data flows through the grid cell to cell at regular intervals, so the big memory is read and written far less often. The paper says this saves energy because reading a large memory costs more power than the arithmetic.

![Systolic array](figures/d4_systolic.png)

Newer chips keep the idea. Google's documentation for Cloud TPU v5e says each chip has one TensorCore, and each TensorCore has four matrix multiply units, a vector unit and a scalar unit. Listed per chip: 197 TFLOPs peak in bf16, 16 GB of HBM at 800 GiBps. Chips connect in a 2D torus, up to 256 chips in one pod.

So the three designs compare like this:

* CPU: few fast cores, deep caches, best at branchy, sequential work.
* GPU: many simple cores in SMs, runs 32 threads in lockstep, best at the same operation over lots of data, and general enough to run almost anything.
* TPU: a fixed grid built for matrix multiply, very efficient at that one job, less flexible.

## Part 5. The lab: an Apple M2

I do not own an NVIDIA GPU, so the experiments run on what I have: a MacBook Air with an M2, 8 CPU cores and 8 GPU cores. Apple's launch material gives the M2 100 GB/s of unified memory bandwidth. Unified means the CPU and GPU share one pool of memory, which is different from a PC where the GPU has its own. The ideas transfer. Apple calls a warp a SIMD group, a block a threadgroup, and an SM roughly a GPU core.

Tools: MLX and PyTorch's MPS backend for ordinary operations, and MLX's `metal_kernel` to write the kernels by hand. Timing is best of 15 to 25 runs after warmup.

One honest warning before the numbers. This laptop has no fan. I ran everything twice, and the large effects repeat while small ones do not. I show both runs in the charts (solid and hollow markers) and I put a size on the disagreement instead of picking the nicer run.

## Experiment 1. The GPU loses on small work

Add two arrays of float32 numbers, from 1,024 elements up to 67 million.

![Vector add time](figures/01_vector_add_time.png)

At 1,024 elements the CPU takes about 0.6 to 0.8 microseconds. The GPU takes about 140 to 170 microseconds, through both MLX and PyTorch. That is over 150 times slower, and the GPU time barely moves from 1,024 up to about 16,000 elements. That flat floor is a fixed cost per call: dispatching the work and waiting for it to finish. I did not separate those two pieces.

The lines cross around 4 million elements. At 67 million, the CPU takes about 13.9 milliseconds and the GPU about 9.2, so the GPU wins by roughly 1.5 times. That is the best case for a pure add, and it is not the "100x faster" figure you see in headlines.

Lesson: launching a GPU kernel has a price. Work smaller than that price should stay on the CPU.

## Experiment 2. The limit is memory, not math

![Vector add bandwidth](figures/02_vector_add_bandwidth.png)

Adding two arrays moves 12 bytes per element (read 4, read 4, write 4) and does one addition. At the largest size the GPU moves about 87 to 88 GB/s in run 2 and 80 to 82 in run 1. Apple's stated peak is 100 GB/s, so the GPU reaches roughly 80 to 88 percent of it. The CPU, through NumPy, plateaus near 58 GB/s. I believe NumPy's add runs on one core, but I did not verify that.

Now the arithmetic that explains the whole field. The T4 datasheet gives 8.1 TFLOPS and 300 GB/s. At 12 bytes per addition, 300 GB/s allows at most 25 billion additions per second, which is 25 GFLOPS. That is about 0.3 percent of the T4's 8.1 TFLOPS. The math units sit idle waiting for memory. An operation with this ratio of math to memory traffic is called memory bound. The T4 needs about 27 operations per byte moved (8.1 trillion divided by 300 billion) before the math units become the limit.

## Experiment 3. Matrix multiply reuses data, so it can use the chip

Multiplying two n by n matrices does 2 n cubed operations on only 3 n squared numbers. As n grows, each loaded number is used many times.

![Matmul](figures/06_matmul.png)

On the same M2, matrix multiply reaches about 1,400 to 2,300 GFLOPS on the GPU at its best, depending on the library and the run, against about 400 to 870 on the CPU. Compare that with the 7 or so GFLOPS the GPU manages on the vector add. The same chip does roughly 200 to 300 times more arithmetic per second, because matrix multiply reuses data.

This chart is also where my results are least trustworthy. At n = 1,024 the GPU gave 680 and 1,385 in one run and 1,900 in another. At n = 4,096 it fell back to about 600 to 750, close to the CPU. I did not find out why. Thermal throttling on a fanless laptop is my guess and I did not test it. Treat the peak as an order of magnitude, not a benchmark.

At n = 128 the CPU does 320 to 470 GFLOPS and the GPU does 13 to 24. Small problems belong on the CPU, same lesson as Experiment 1.

## Experiment 4. Threadgroup size

How many threads should you put in a block? I swept it from 1 to 1,024 on two kernels: the memory bound add, and a compute bound loop of 400 dependent multiply and adds per thread.

![Threadgroup size](figures/07_threadgroup.png)

For the add, every size from 1 to 1,024 lands between 5.0 and 5.7 milliseconds in the cleaner run. My first run had random spikes up to 13.8 milliseconds, with no pattern, which I read as noise. For the compute loop, only size 1 is clearly worse: about 7 milliseconds against 3.3 to 3.7 for sizes 2 to 16, in both runs.

Here is something I cannot explain. If 32 threads share a SIMD group, a threadgroup of 1 or 2 should leave most lanes empty, and I expected something close to a 16 or 32 times penalty. I measured about 2 times, and size 2 was already fine. I do not know whether the hardware packs threads from different groups or something else is going on. If you know, tell me. The safe rule from this data: avoid a threadgroup of 1, and anywhere from 2 to 1,024 made little difference on this chip for these two kernels. That is not a claim about NVIDIA hardware.

## Experiment 5. Strided memory reads

This tests the second consequence of lockstep threads. Thread i reads `a[(i * stride) mod N]`, and writes sequentially. All strides here are odd, so every element is read exactly once and the total footprint stays the same. Only the pattern changes.

![Stride](figures/03_stride.png)

Stride 1, where neighbouring threads read neighbouring numbers, is fastest at about 3.1 to 3.4 milliseconds. By stride 9, time is about 5 times higher in both runs. From stride 17 on, it stops rising smoothly. In run A it sits flat at about 8 times slower. In run B it bounces between about 8 and 16 times slower. So the safe statement is: scattered reads cost between 8 and 16 times here, and the shape up to stride 17 is the same in both runs.

A mistake worth telling you about. My first version used strides that were powers of two, and the array length is a power of two too. That makes `(i * stride) mod N` revisit a shrinking subset of the array, so the working set got smaller as the stride grew, and stride 1,024 came out faster than stride 256. It looked like a mystery. It was a bug in my experiment. The chart above is the fixed version, and the earlier results are kept in the folder.

I think the plateau starts where neighbouring threads land in different cache lines. The step at stride 17 is 68 bytes between neighbours, but I never measured Apple's GPU cache line size, so that remains a hypothesis.

## Experiment 6. Branch divergence

Half the threads do a heavy loop of 2,000 dependent steps and half do nothing. In one version, the heavy threads are the even lanes, so every group of 32 contains both kinds. In the other, whole groups are heavy or idle together. The total work is identical.

![Divergence](figures/04_divergence.png)

The split version is 1.66 times slower in one run and 2.04 times in the other. The simple prediction is 2 times: if every group has to run the loop with half its lanes switched off, then every group pays full price, while in the other version half the groups pay nothing. The measurement is consistent with that. One caveat: I assumed Apple's SIMD group is 32 threads wide and did not query the hardware to confirm.

This is the cost of an `if` inside a warp, and it is why GPU code prefers branches that whole groups agree on.

## Experiment 7. Why kernel fusion exists

Apply the same simple math step 200 times to an array of 1,024 numbers. Three ways: 200 separate GPU operations, the same math fused by `mx.compile`, and NumPy on the CPU.

![Launch overhead](figures/05_launch_overhead.png)

Separate operations took 2.6 to 3.9 milliseconds. The fused version took 0.39 to 0.64, about 6 times faster for identical math. NumPy on the CPU was 0.6 to 0.7. Each separate GPU operation costs about 13 to 19 microseconds. That is far below the 150 microsecond floor in Experiment 1, because this code queues all 200 operations first and waits once at the end. Fusing should remove most of the launches and the trips to memory in between, but I did not inspect the generated code to confirm it.

This is the idea behind fused kernels, the kind that tools like `torch.compile` and FlashAttention are built around: fewer launches and fewer round trips through slow memory. I did not measure those tools here.

## The cheat sheet

* A kernel is a function the GPU runs on many threads at once. A launch has a fixed cost, so small work stays on the CPU.
* Threads run in groups of 32 in lockstep. Branches that split a group make both paths run.
* Neighbouring threads should touch neighbouring memory. Scattering costs several times over.
* Most simple operations are limited by memory bandwidth, not math. Data reuse, like matrix multiply, is what lets the math units work.
* Combine small operations into one kernel.
* A TPU is the same story taken to the extreme for matrix multiply: a fixed grid that streams data through instead of going back to memory.

## What I did not verify

* None of the measurements ran on an NVIDIA GPU or a TPU. The T4 and TPU numbers are from the datasheet and Google's documentation, not measured. The CUDA snippet was not run.
* The M2 results are from one machine, two runs each, on a fanless laptop. Matmul and the stride plateau varied the most between runs.
* I did not explain the matmul drop at 4,096, the weak penalty for tiny threadgroups, or the exact stride threshold.
* The SM count of 40 for the T4 is my own division, and Apple's SIMD width of 32 is assumed.
* The CPU versus GPU description in Part 2 is the standard textbook picture. I did not measure it.

## Run it yourself

Code, raw results and the figure scripts are in the repository root. Run `uv run python experiments.py`, then `make_figures.py`.

## Sources

* NVIDIA CUDA Programming Guide, programming model: https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
* NVIDIA T4 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf
* NVIDIA Turing architecture whitepaper (64 FP32 cores per SM): https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf
* Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, 2017: https://arxiv.org/pdf/1704.04760
* Google Cloud TPU v5e documentation: https://docs.cloud.google.com/tpu/docs/v5e
* Apple M2 announcement, 100 GB/s unified memory bandwidth: https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
