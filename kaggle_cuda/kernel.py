#!/usr/bin/env python3
"""GPU kernels 101, NVIDIA edition. Runs on a Kaggle Tesla T4. Same experiments as the Apple M2 script.
Custom kernels are written with numba.cuda. Every timing records min and median of N runs after warmup.
Writes results_cuda.json in the output directory and prints every line."""
import json, os, subprocess, time, math, sys
import numpy as np
import torch

OUT = os.environ.get("RESULTS_DIR", ".")
os.makedirs(OUT, exist_ok=True)
R = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "torch": torch.__version__}}
assert torch.cuda.is_available(), "no CUDA device"
p = torch.cuda.get_device_properties(0)
R["device"] = {"name": p.name, "sm_count": p.multi_processor_count, "total_mem_GiB": round(p.total_memory / 2**30, 2),
               "cc": f"{p.major}.{p.minor}", "warp_size": 32 if not hasattr(p, "warp_size") else p.warp_size}
try:
    R["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit",
                                      "--format=csv"], capture_output=True, text=True).stdout.strip()
except Exception as e:
    R["nvidia_smi"] = repr(e)
try:
    R["cpu"] = {"model": [l.split(":",1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0], "logical_cpus": os.cpu_count()}
except Exception as e:
    R["cpu"] = repr(e)
print("CPU", R["cpu"], flush=True)
print("DEVICE", R["device"], flush=True); print(R["nvidia_smi"], flush=True)

def stat(ts): return {"min": float(np.min(ts)), "median": float(np.median(ts)), "max": float(np.max(ts))}

def bench_cpu(fn, reps=25, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return stat(ts)

def bench_gpu(fn, reps=25, warm=5):
    """Wall clock around the call with a device synchronize, so launch cost and completion are both included,
    the same way the Mac benchmark measured (eval = launch + wait)."""
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return stat(ts)

def bench_events(fn, reps=25, warm=5):
    """Pure GPU execution time with CUDA events (no Python launch overhead)."""
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / 1e3)
    return stat(ts)

# ---------------- E1 vector add
def e1():
    out = []
    for e in range(10, 27, 2):
        n = 2 ** e
        a = np.random.rand(n).astype(np.float32); b = np.random.rand(n).astype(np.float32); o = np.empty_like(a)
        ag, bg = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda(); og = torch.empty_like(ag)
        c = bench_cpu(lambda: np.add(a, b, out=o))
        g = bench_gpu(lambda: torch.add(ag, bg, out=og))
        ge = bench_events(lambda: torch.add(ag, bg, out=og))
        byt = 12 * n
        row = {"n": n, "cpu_s": c, "gpu_wall_s": g, "gpu_event_s": ge,
               "cpu_GBs": byt / c["min"] / 1e9, "gpu_wall_GBs": byt / g["min"] / 1e9, "gpu_event_GBs": byt / ge["min"] / 1e9}
        out.append(row); print("E1", n, f"cpu {c['min']*1e6:.1f}us gpu_wall {g['min']*1e6:.1f}us gpu_event {ge['min']*1e6:.1f}us  event {row['gpu_event_GBs']:.1f} GB/s", flush=True)
    return out

# ---------------- E2 matmul
def e2():
    out = []
    for n in [128, 256, 512, 1024, 2048, 4096, 8192]:
        a = np.random.rand(n, n).astype(np.float32); b = np.random.rand(n, n).astype(np.float32)
        fl = 2 * n ** 3
        c = bench_cpu(lambda: a @ b, reps=5 if n >= 2048 else 15) if n <= 4096 else None
        ag, bg = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
        torch.backends.cuda.matmul.allow_tf32 = False
        g32 = bench_events(lambda: ag @ bg, reps=15)
        ah, bh = ag.half(), bg.half()
        g16 = bench_events(lambda: ah @ bh, reps=15)
        row = {"n": n, "cpu_GFLOPS": (fl / c["min"] / 1e9) if c else None, "gpu_fp32_GFLOPS": fl / g32["min"] / 1e9,
               "gpu_fp16_tensorcore_GFLOPS": fl / g16["min"] / 1e9}
        out.append(row); print("E2", n, {k: (round(v) if v else v) for k, v in row.items() if k != "n"}, flush=True)
    return out

# ---------------- numba kernels
from numba import cuda
@cuda.jit
def k_add(a, b, o, n):
    i = cuda.grid(1)
    if i < n: o[i] = a[i] + b[i]

@cuda.jit
def k_comp(a, o, iters):
    i = cuda.grid(1)
    if i < a.size:
        x = a[i]
        for _ in range(iters): x = x * np.float32(1.0001) + np.float32(0.0001)
        o[i] = x

@cuda.jit
def k_stride(a, o, n, s):
    i = cuda.grid(1)
    if i < n: o[i] = a[(i * s) % n]

@cuda.jit
def k_div(a, o, mode, iters):
    i = cuda.grid(1)
    if i < a.size:
        lane = i & 31; grp = i >> 5
        heavy = ((lane & 1) == 0) if mode == 0 else ((grp & 1) == 0)
        x = a[i]
        if heavy:
            for _ in range(iters): x = x * np.float32(1.0001) + np.float32(0.0001)
        o[i] = x

def launch(kernel, n, tg, *args):
    kernel[(n + tg - 1) // tg, tg](*args)

def timed_k(fn, reps=15):
    return bench_events_numba(fn, reps)

def bench_events_numba(fn, reps=15, warm=3):
    for _ in range(warm): fn()
    cuda.synchronize()
    ts = []
    for _ in range(reps):
        cuda.synchronize(); t = time.perf_counter(); fn(); cuda.synchronize(); ts.append(time.perf_counter() - t)
    return stat(ts)

def e3():
    n = 2 ** 25
    a = cuda.to_device(np.random.rand(n).astype(np.float32)); b = cuda.to_device(np.random.rand(n).astype(np.float32)); o = cuda.device_array(n, np.float32)
    ref = a.copy_to_host() + b.copy_to_host(); out = []
    for tg in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        launch(k_add, n, tg, a, b, o, n); cuda.synchronize()
        ok = bool(np.allclose(o.copy_to_host(), ref))
        t = bench_events_numba(lambda: launch(k_add, n, tg, a, b, o, n), reps=10 if tg <= 4 else 15)
        out.append({"threadgroup": tg, "time_ms": t["min"] * 1e3, "median_ms": t["median"] * 1e3, "GBs": 12 * n / t["min"] / 1e9, "correct": ok})
        print("E3", tg, f"{t['min']*1e3:.2f} ms {12*n/t['min']/1e9:.1f} GB/s ok={ok}", flush=True)
    return out

def e3b():
    n = 2 ** 20
    a = cuda.to_device(np.random.rand(n).astype(np.float32)); o = cuda.device_array(n, np.float32); out = []
    for tg in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        t = bench_events_numba(lambda: launch(k_comp, n, tg, a, o, 400), reps=10 if tg <= 4 else 15)
        out.append({"threadgroup": tg, "time_ms": t["min"] * 1e3, "median_ms": t["median"] * 1e3}); print("E3b", tg, f"{t['min']*1e3:.2f} ms", flush=True)
    return out

def e4():
    n = 2 ** 25
    a = cuda.to_device(np.random.rand(n).astype(np.float32)); o = cuda.device_array(n, np.float32); out = []
    for s in [1, 3, 5, 9, 17, 33, 65, 129, 257, 1025]:
        t = bench_events_numba(lambda: launch(k_stride, n, 256, a, o, n, s), reps=15)
        out.append({"stride": s, "time_ms": t["min"] * 1e3, "median_ms": t["median"] * 1e3, "useful_GBs": 8 * n / t["min"] / 1e9})
        print("E4", s, f"{t['min']*1e3:.2f} ms {8*n/t['min']/1e9:.1f} GB/s", flush=True)
    return out

def e5():
    n = 2 ** 22; a = cuda.to_device(np.random.rand(n).astype(np.float32)); o = cuda.device_array(n, np.float32); out = {}
    for mode, name in [(0, "divergent_within_warp"), (1, "uniform_per_warp")]:
        t = bench_events_numba(lambda: launch(k_div, n, 256, a, o, mode, 2000), reps=15)
        out[name] = t["min"] * 1e3; out[name + "_median"] = t["median"] * 1e3; print("E5", name, f"{t['min']*1e3:.2f} ms", flush=True)
    out["slowdown_x"] = out["divergent_within_warp"] / out["uniform_per_warp"]
    return out

def e6():
    n = 1024; k = 200; x0 = torch.rand(n, device="cuda"); out = {}
    def many():
        x = x0
        for _ in range(k): x = x * 1.0001 + 0.0001
        return x
    out["200_separate_ops_ms"] = bench_gpu(many, reps=25)["min"] * 1e3
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        many(); s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): y = many()
    out["cuda_graph_ms"] = bench_gpu(lambda: g.replay(), reps=25)["min"] * 1e3
    xs = np.random.rand(n).astype(np.float32)
    def cpu():
        x = xs
        for _ in range(k): x = x * 1.0001 + 0.0001
    out["numpy_200_ops_ms"] = bench_cpu(cpu)["min"] * 1e3
    try:
        f = torch.compile(lambda x: _loop(x, k)); f(x0); torch.cuda.synchronize()
        out["torch_compile_ms"] = bench_gpu(lambda: f(x0), reps=25)["min"] * 1e3
    except Exception as ex:
        out["torch_compile_error"] = repr(ex)[:200]
    print("E6", out, flush=True); return out

def _loop(x, k):
    for _ in range(k): x = x * 1.0001 + 0.0001
    return x

if __name__ == "__main__":
    for name, fn in [("e1_vector_add", e1), ("e2_matmul", e2), ("e3_threadgroup", e3), ("e3b_threadgroup_compute", e3b),
                     ("e4_stride", e4), ("e5_divergence", e5), ("e6_launch_overhead", e6)]:
        try: R[name] = fn()
        except Exception as ex:
            R[name] = {"error": repr(ex)}; print("FAILED", name, repr(ex), flush=True)
        json.dump(R, open(os.path.join(OUT, "results_cuda.json"), "w"), indent=1)
    print("ALL DONE", flush=True)
