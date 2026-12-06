# GPU Kernels 101: what a GPU actually does, measured on a laptop and a Tesla T4

Most explanations of GPUs start with "thousands of cores" and stop there. That tells you nothing about why your code is slow. This post starts from zero, explains CPUs, GPUs and TPUs, and then runs seven small experiments twice: on a fanless MacBook Air M2, and on a real NVIDIA Tesla T4 rented for free on Kaggle. Every number in this post comes from a script you can rerun, and each experiment was run two times. Where my first attempt was wrong, or where the two machines disagree, I say so.

## Part 1. What is a kernel?

Not the operating system kernel. In GPU programming, a kernel is a small function that you launch on the GPU, and the GPU runs that same function many times at once on different data. NVIDIA's CUDA guide defines it plainly: a function invoked for execution on the GPU is, for historical reasons, called a kernel, and launching it starts many threads running that code in parallel.

Here is a complete kernel. It adds two arrays. This is the version I ran on the T4, written in Python with numba's CUDA support:

```
@cuda.jit
def k_add(a, b, o, n):
    i = cuda.grid(1)
    if i < n:
        o[i] = a[i] + b[i]
```

Each thread gets its own `i`, adds one pair of numbers and writes one result. If you launch 67 million threads, you add 67 million pairs. There is no loop. The loop is the hardware. On the Mac I wrote the same kernel in Apple's Metal language through MLX.

For comparison, the same idea in CUDA C looks like this. I did not run this snippet, it is here to show how close the languages are:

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

I use the NVIDIA T4 because it is the free GPU in Google Colab and Kaggle. NVIDIA's datasheet lists 2,560 CUDA cores, 320 Tensor Cores, 8.1 TFLOPS of single precision, 65 TFLOPS of mixed precision FP16, and 16 GB of GDDR6 memory at 300 GB/s, in a 70 watt card.

Those cores are not independent. They are grouped into streaming multiprocessors, or SMs. The CUDA guide describes a GPU as a collection of SMs, and each SM has its own register file, a unified data cache and functional units. The Turing whitepaper puts 64 FP32 cores in each SM, and 2,560 divided by 64 is 40. I then asked the actual card. The device query on the Kaggle machine reported a Tesla T4 with 40 SMs, compute capability 7.5 and 15,360 MiB of memory (14.56 GiB usable). The 40 was not just my arithmetic, it is what the hardware reports. A second query in a separate Kaggle session reported a warp size of 32 through both numba and PyTorch, this time without a fallback, plus a 4 MiB L2 cache and 48 KiB of shared memory per block. The 32 agrees with NVIDIA's CUDA guide. `nvidia-smi` on the same machine showed a 70 W power limit, a maximum SM clock of 1,590 MHz and a maximum memory clock of 5,001 MHz.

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

Newer chips keep the idea. Google's documentation for Cloud TPU v5e says each chip has one TensorCore, and each TensorCore has four matrix multiply units, a vector unit and a scalar unit. Listed per chip: 197 TFLOPs peak in bf16, 16 GB of HBM at 800 GiBps. Chips connect in a 2D torus, up to 256 chips in one pod. I have not run anything on a TPU, so this section is documentation, not measurement.

So the three designs compare like this:

* CPU: few fast cores, deep caches, best at branchy, sequential work.
* GPU: many simple cores in SMs, runs 32 threads in lockstep, best at the same operation over lots of data, and general enough to run almost anything.
* TPU: a fixed grid built for matrix multiply, very efficient at that one job, less flexible.

## Part 5. The two labs

**Lab A, local:** a MacBook Air with an M2, 8 CPU cores and 8 GPU cores, no fan. Apple's launch material gives the M2 100 GB/s of unified memory bandwidth. Unified means the CPU and GPU share one pool of memory. Apple calls a warp a SIMD group, a block a threadgroup, and an SM roughly a GPU core. Tools: MLX and PyTorch's MPS backend, plus MLX's `metal_kernel` for hand written kernels.

**Lab B, NVIDIA:** a Kaggle notebook with a Tesla T4, PyTorch 2.11 on CUDA, and hand written kernels in numba CUDA. The machine's CPU in the second run was an Intel Xeon at 2.0 GHz with 4 logical CPUs. The first run did not log the CPU model. I never use this CPU's numbers to judge the Mac's CPU. They are different machines.

Timing is the best of 15 to 25 runs after warmup. I ran every experiment twice on each lab and the charts show both: solid markers are run 2 and hollow markers are run 1. The fanless Mac was noisy between runs. The T4 repeated almost exactly, with most numbers within a few percent. Keeping all raw files, including the Mac's first run and the first, flawed stride test, is part of the point.

## Experiment 1. The GPU loses on small work

Add two arrays of float32 numbers, from 1,024 elements up to 67 million.

![Vector add time](figures/01_vector_add_time.png)

On the T4, adding 1,024 elements takes the CPU about 0.9 microseconds and the GPU 14.7 to 15.8 microseconds. The GPU is about 16 times slower. The GPU time is flat at 14.6 to 19.1 microseconds all the way up to 65,536 elements, which is a fixed cost per call: dispatching the work and waiting for it to finish. I did not separate those two pieces. On the M2, through MLX and PyTorch, the same floor was about 140 to 170 microseconds, ten times higher than the T4, so the GPU was over 150 times slower there at 1,024 elements.

On the T4 the lines cross near 65,000 elements, where the run 1 ratio was 0.8 and the run 2 ratio was 1.2. By 262,144 elements the GPU is about 7 times faster than the CPU. At 67 million elements, the CPU takes 72 to 74 milliseconds and the GPU takes 3.27 milliseconds, a factor of about 22 in both runs. On the M2 the crossover is near 4 million elements and the gain at the top is about 1.5 times. That is a very different story. Likely reasons are that the T4 has dedicated memory with far more bandwidth than a single NumPy thread on the Xeon can use, and that the Mac's CPU and GPU share one memory pool. I did not test either explanation.

Lesson: launching a GPU kernel has a price. Work smaller than that price should stay on the CPU. How big the price is depends on the machine.

## Experiment 2. The limit is memory, not math

![Vector add bandwidth](figures/02_vector_add_bandwidth.png)

Adding two arrays moves 12 bytes per element (read 4, read 4, write 4) and does one addition. On the T4, the largest add moves 246 GB/s, in both runs. NVIDIA's datasheet says 300 GB/s, so a plain add reaches 82 percent of the stated peak. On the M2 the GPU reached about 80 to 88 GB/s of Apple's stated 100. The CPU in NumPy plateaued near 58 GB/s on the Mac and at about 11 GB/s on the Kaggle Xeon. I believe NumPy's add runs on one core, but I did not verify that.

Now the arithmetic that explains the whole field. At 246 GB/s and 12 bytes per addition, the T4 does about 20.5 billion additions per second. That is 0.25 percent of its 8.1 TFLOPS peak. The math units sit idle waiting for memory. An operation with this ratio of math to memory traffic is called memory bound. The datasheet numbers say the T4 needs about 27 operations per byte moved (8.1 trillion divided by 300 billion) before the math units become the limit, and a vector add does one operation per 12 bytes.

## Experiment 3. Matrix multiply reuses data, so it can use the chip

Multiplying two n by n matrices does 2 n cubed operations on only 3 n squared numbers. As n grows, each loaded number is used many times. I ran it in plain 32 bit floats and, on the T4, also in 16 bit floats, which can use the Tensor Cores.

![Matmul](figures/06_matmul.png)

On the T4, 32 bit matrix multiply peaks at 6.8 TFLOPS at n = 2,048 in the best of 15 to 25 short timings, in both runs. That is 84 percent of the 8.1 TFLOPS datasheet figure, and about 330 times the arithmetic rate of the vector add on the same card. The only change is data reuse. In 16 bit with Tensor Cores it reaches 22 to 27 TFLOPS for n from 1,024 up, about 3 to 7 times the 32 bit result at the same size. That is 34 to 42 percent of the 65 TFLOPS in the datasheet, so I did not reach the quoted peak. I did not investigate why. For comparison, the Kaggle CPU managed 230 to 250 GFLOPS.

One thing here I can now partly explain, and one I cannot. On the T4 the 32 bit result falls from 6.8 TFLOPS at n = 2,048 to 3.6 to 4.2 TFLOPS at n = 4,096 and 8,192, in both runs, so it is not noise. My first guess was a clock or power limit under sustained load on a 70 W card. I tested that in a separate Kaggle session by running 32 bit matmul for 25 seconds at each of n = 2,048 and n = 4,096 while sampling `nvidia-smi` about every 0.66 seconds. The card ran at 750 to 900 MHz, with means of 825 and 780, about half of its 1,590 MHz maximum. It drew 67.7 W on average against the 70 W limit, the software power cap flag was active in 75 of 76 samples, and the thermal slowdown flags were never active. Throughput averaged 4.03 TFLOPS at n = 2,048 and 3.87 at n = 4,096. That is 95 and 97 percent of what 2,560 cores can do at those clocks, counting 2 operations per core per cycle. So in sustained work the T4 behaves like a power limited card, and the 3.6 to 4.2 TFLOPS I saw earlier at large sizes sits at that level.

![Sustained matmul and clock](figures/08_sustained.png)

What the test does not explain is the 6.8. In the 25 second run, n = 2,048 never went above 4.5 TFLOPS, so I did not reproduce my earlier best of N figure. That figure came from a different Kaggle machine and I did not log its clocks. My guess is that short timings catch the card before the power cap settles, but I have no data for that. Treat 6.8 TFLOPS as a short burst I could not reproduce, and about 4 TFLOPS as what the T4 sustained in this test.

Separately, on the M2 the GPU peaked near 1,400 to 2,300 GFLOPS in the middle sizes and dropped back at n = 4,096, and the Mac runs disagreed with each other a lot. At n = 1,024 the MLX result was 680 in one run and 1,900 in the other. Treat the Mac numbers as an order of magnitude.

At n = 128 the GPU has no advantage on either machine: on the T4 it only ties the CPU (106 to 131 GFLOPS against 93 to 106), and on the M2 the CPU is far ahead (320 to 470 against 13 to 24). Small problems belong on the CPU, same lesson as Experiment 1.

## Experiment 4. Threadgroup size, where the two machines disagree

How many threads should you put in a block? I swept it from 1 to 1,024 on two kernels: the memory bound add, and a compute bound loop of 400 dependent multiply and adds per thread.

![Threadgroup size](figures/07_threadgroup.png)

On the T4 this is a cliff. For the add, one thread per block takes 39.3 milliseconds and 32 threads per block takes 1.70, a factor of 23 in both runs. Each halving of block size from 32 down to 1 roughly doubles the time: 3.0 ms at 16, 5.3 at 8, 9.5 at 4, 18.7 at 2, 39.3 at 1. The compute bound loop shows the same shape, 27 times slower at one thread than at 32. Past 32 the curve is flat, within about 10 percent, from 64 to 1,024. This is what the warp model predicts: a warp is 32 threads, so a block with fewer than 32 threads still occupies a whole warp, and most lanes sit idle. I did not profile the hardware to confirm this was the cause, but the pattern matches the model closely. The model predicts up to 32 times, and the measured loss at one thread is 23 to 27 times.

On the M2 the same experiment is nearly flat. For the compute loop, one thread is about 2 times slower than the rest, and for the add there is no consistent effect at all, apart from random spikes in my first run. Here is something I cannot explain. If Apple's SIMD groups are 32 wide, I expected a penalty like the T4's, and I measured about 2 times at most. I do not know whether Apple's hardware or MLX's dispatch packs threads differently. The lesson I take from the T4 is the safe one: use block sizes that are multiples of the warp size, 32 or larger. The lesson from the Mac is that this rule is not universal, and I would not trust it without measuring.

## Experiment 5. Strided memory reads

This tests the second consequence of lockstep threads. Thread i reads `a[(i * stride) mod N]`, and writes sequentially. All strides here are odd, so every element is read exactly once and the total footprint stays the same. Only the pattern changes.

![Stride](figures/03_stride.png)

On the T4, stride 1 takes 1.14 milliseconds and moves 236 GB/s. Stride 3 is 1.8 times slower, stride 9 is 4.5 times slower, stride 17 is 7.9 times, and stride 1,025 is 14.6 times slower. The two runs agree to within 0.1 times at every stride. On the M2 the curve rises the same way up to stride 17 and then bounces between about 8 and 16 times slower across runs.

Here is a hypothesis that fits the T4 numbers, with a flag on it. I believe NVIDIA GPUs serve global memory in 32 byte sectors, but I did not verify that in this session. If it is true, then 32 threads reading neighbouring 4 byte floats touch 128 contiguous bytes, which is 4 sectors. Once the stride is wide enough that every thread lands in its own sector, the warp touches 32 sectors, 8 times as many for the same useful data. The measured slowdown at stride 17 is 7.9 times. That is close to the prediction, but it is one matching number, not a proof.

A mistake worth telling you about. My first version of this test on the Mac used strides that were powers of two, and the array length is a power of two too. That makes `(i * stride) mod N` revisit a shrinking subset of the array, so the working set got smaller as the stride grew, and stride 1,024 came out faster than stride 256. It looked like a mystery. It was a bug in my experiment. The charts show the fixed version, and the first results are kept in the folder.

## Experiment 6. Branch divergence

Half the threads do a heavy loop of 2,000 dependent steps and half do nothing. In one version, the heavy threads are the even lanes, so every group of 32 contains both kinds. In the other, whole groups are heavy or idle together. The total work is identical.

![Divergence](figures/04_divergence.png)

On the T4 the split version is 1.68 times slower in run 1 and 1.72 times in run 2. On the M2 it was 2.04 and 1.66. The simple prediction is 2 times: if every group has to run the loop with half its lanes switched off, then every group pays full price, while in the other version half the groups pay nothing. Three of the four measurements are below 2 times and the fourth is 2.04. I did not find out why the T4 penalty is under 2. One caveat for the Mac: I assumed Apple's SIMD group is 32 threads wide and did not query it. On the T4 I am relying on the CUDA guide for the warp size of 32.

This is the cost of an `if` inside a warp, and it is why GPU code prefers branches that whole groups agree on.

## Experiment 7. Why kernel fusion exists

Apply the same simple math step 200 times to an array of 1,024 numbers. On the T4 I tried four ways: 200 separate operations, the same 200 captured in a CUDA graph and replayed, the same math fused into one kernel by `torch.compile`, and NumPy on the CPU.

![Launch overhead](figures/05_launch_overhead.png)

On the T4, 200 separate operations took 3.75 to 3.85 milliseconds, about 19 microseconds each. Replaying them as a CUDA graph took 0.54 milliseconds, about 7 times faster, which removes the launch overhead from the CPU side but still runs 200 kernels, so it costs roughly 2.7 microseconds per kernel on the GPU. Fusing them with `torch.compile` took 0.072 to 0.076 milliseconds, about 51 times faster than the separate version. NumPy on the CPU took 0.51 milliseconds, so for this small array the CPU beat 200 separate GPU operations by a factor of 7 and lost to the fused kernel by a factor of 7. I assume `torch.compile` produced one fused kernel and I did not inspect the generated code.

On the M2 the same experiment with `mx.compile` went from 2.6 to 3.9 milliseconds down to 0.39 to 0.64, about 6 times.

This is the idea behind fused kernels, the kind that tools like `torch.compile` and FlashAttention are built around: fewer launches and fewer round trips through slow memory. I measured `torch.compile` only on this one toy function. I did not measure FlashAttention.

## The cheat sheet

* A kernel is a function the GPU runs on many threads at once. A launch has a fixed cost, about 15 microseconds on the T4 and about 150 on the M2 through MLX and PyTorch, so small work stays on the CPU.
* Threads run in groups of 32 in lockstep. On the T4, blocks smaller than 32 threads cost up to 23 to 27 times. Branches that split a group make both paths run.
* Neighbouring threads should touch neighbouring memory. On the T4, scattering costs up to 14.6 times.
* Most simple operations are limited by memory bandwidth, not math. A plain add reached 0.25 percent of the T4's math peak. Data reuse, like matrix multiply, is what lets the math units work: 84 percent in 32 bit in a short timing, about half the datasheet figure when sustained on a 70 W card, 34 to 42 percent in 16 bit with Tensor Cores.
* Combine small operations into one kernel: up to 51 times on the T4 in the toy test.
* A TPU is the same story taken to the extreme for matrix multiply: a fixed grid that streams data through instead of going back to memory.

## What I did not verify

* Nothing ran on a TPU. The TPU section is the paper and Google's documentation.
* The T4 data is from one Kaggle machine, two runs, with one kind of CPU. I did not test other NVIDIA GPUs. Results on a larger GPU may differ.
* I did not explain why my earlier 6.8 TFLOPS at n = 2,048 could not be reproduced in the 25 second test, the gap between my 16 bit result and the 65 TFLOPS datasheet figure, the Mac's weak threadgroup penalty, or why the divergence cost is under 2 times.
* The 32 byte sector explanation of the stride result is a hypothesis. I did not profile memory transactions.
* The Mac numbers are from a fanless laptop and varied the most between runs. Matmul in particular is an order of magnitude only.
* The clock and power data is one 25 second test per size on one Kaggle machine, in a different session from the main T4 runs. I did not log clocks during those runs. The sample times in the clock chart are evenly spaced estimates, because the script saved the samples without timestamps. `nvidia-smi` printed two rows per sample and I read the busy one, which was at 69 W. The other stayed at 300 MHz.
* The CUDA C snippet was not run. The T4 kernels ran as numba Python. The CPU versus GPU description in Part 2 is the standard textbook picture, I did not measure it.
* I did not inspect the code `torch.compile` or `mx.compile` generated.

## Run it yourself

Code, raw results and the figure scripts are in the experiment folder. The Mac script is `experiments.py`. The T4 script is `kaggle_cuda/kernel.py`, which you can paste into a Kaggle notebook with the T4 accelerator on. Raw T4 results for both runs are `results_cuda_run1.json` and `results_cuda_run2.json`. `make_figures.py` builds the main comparison charts from those files and the Mac stride runs. The clock and power test is `kaggle_devquery/kernel.py`, its raw output is `results/devquery/results_devquery.json`, and `make_figure_sustained.py` draws the last chart.

## Sources

* NVIDIA CUDA Programming Guide, programming model: https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
* NVIDIA T4 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf
* NVIDIA Turing architecture whitepaper (64 FP32 cores per SM): https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf
* Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, 2017: https://arxiv.org/pdf/1704.04760
* Google Cloud TPU v5e documentation: https://docs.cloud.google.com/tpu/docs/v5e
* Apple M2 announcement, 100 GB/s unified memory bandwidth: https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
