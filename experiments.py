#!/usr/bin/env python3
"""GPU kernels 101: local experiments on an Apple M2 (8 core GPU, 16 GB unified memory).
Run: python experiments.py [--quick]
Writes results.json next to this file. The write-up also uses other recorded runs.
"""
import json, time, sys, os, platform
import numpy as np
import mlx.core as mx
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
R = {"meta": {"machine": platform.platform(), "torch": torch.__version__, "mlx": mx.__version__ if hasattr(mx, "__version__") else "?",
              "quick": QUICK, "stat": "best (min) of N runs after warmup", "date": time.strftime("%Y-%m-%d %H:%M")}}

def bench(fn, reps=25, warm=5):
    """Best of `reps` runs after warmup. Min is the standard for microbenchmarks: it is the run least disturbed
    by throttling and other processes. This laptop (MacBook Air M2) has no fan."""
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    BENCH_LOG.append({"min": float(np.min(ts)), "median": float(np.median(ts)), "max": float(np.max(ts))})
    return float(np.min(ts))
BENCH_LOG = []

# ---------------------------------------------------------------- E1: vector add, size sweep
def e1():
    out = []
    exps = range(10, 25 if QUICK else 27, 2)
    for e in exps:
        n = 2 ** e
        a_np = np.random.rand(n).astype(np.float32); b_np = np.random.rand(n).astype(np.float32); o_np = np.empty_like(a_np)
        a_m, b_m = mx.array(a_np), mx.array(b_np); mx.eval(a_m, b_m)
        a_t = torch.from_numpy(a_np).to("mps"); b_t = torch.from_numpy(b_np).to("mps")
        t_cpu = bench(lambda: np.add(a_np, b_np, out=o_np))
        t_mlx = bench(lambda: mx.eval(a_m + b_m))
        def tm():
            c = a_t + b_t; torch.mps.synchronize()
        t_mps = bench(tm)
        byt = 3 * 4 * n
        out.append({"n": n, "cpu_s": t_cpu, "mlx_s": t_mlx, "mps_s": t_mps,
                    "cpu_GBs": byt / t_cpu / 1e9, "mlx_GBs": byt / t_mlx / 1e9, "mps_GBs": byt / t_mps / 1e9})
        print("E1", n, f"cpu {t_cpu*1e6:.1f}us mlx {t_mlx*1e6:.1f}us mps {t_mps*1e6:.1f}us", flush=True)
    return out

# ---------------------------------------------------------------- E2: matmul sweep
def e2():
    out = []
    for n in ([256, 1024, 2048] if QUICK else [128, 256, 512, 1024, 2048, 4096]):
        a = np.random.rand(n, n).astype(np.float32); b = np.random.rand(n, n).astype(np.float32)
        fl = 2 * n ** 3
        t_cpu = bench(lambda: a @ b, reps=8 if n >= 2048 else 25)
        am, bm = mx.array(a), mx.array(b); mx.eval(am, bm)
        t_mlx = bench(lambda: mx.eval(am @ bm), reps=10)
        at, bt = torch.from_numpy(a).to("mps"), torch.from_numpy(b).to("mps")
        def tm():
            c = at @ bt; torch.mps.synchronize()
        t_mps = bench(tm, reps=10)
        out.append({"n": n, "cpu_GFLOPS": fl / t_cpu / 1e9, "mlx_GFLOPS": fl / t_mlx / 1e9, "mps_GFLOPS": fl / t_mps / 1e9})
        print("E2", n, {k: round(v) for k, v in out[-1].items() if k != "n"}, flush=True)
    return out

# ---------------------------------------------------------------- custom Metal kernels
ADD_SRC = """
    uint i = thread_position_in_grid.x;
    if (i < N) { out[i] = a[i] + b[i]; }
"""
add_kernel = mx.fast.metal_kernel(name="vadd", input_names=["a", "b"], output_names=["out"], source=ADD_SRC)

def run_add(a, b, n, tg):
    g = ((n + tg - 1) // tg) * tg
    return add_kernel(inputs=[a, b], template=[("N", n)], grid=(g, 1, 1), threadgroup=(tg, 1, 1),
                      output_shapes=[(n,)], output_dtypes=[mx.float32])[0]

def e3():
    """Threadgroup size sweep for a hand written vector add."""
    n = 2 ** (22 if QUICK else 25)
    a = mx.random.uniform(shape=(n,)); b = mx.random.uniform(shape=(n,)); mx.eval(a, b)
    ref = a + b; mx.eval(ref)
    out = []
    for tg in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        r = run_add(a, b, n, tg); mx.eval(r)
        ok = bool(mx.allclose(r, ref).item())
        t = bench(lambda: mx.eval(run_add(a, b, n, tg)), reps=15)
        out.append({"threadgroup": tg, "time_ms": t * 1e3, "GBs": 12 * n / t / 1e9, "correct": ok})
        print("E3", tg, f"{t*1e3:.2f} ms  {12*n/t/1e9:.1f} GB/s ok={ok}", flush=True)
    return out

COMP_SRC = """
    uint i = thread_position_in_grid.x;
    float x = a[i];
    for (uint k = 0; k < ITERS; k++) { x = x * 1.0001f + 0.0001f; }
    out[i] = x;
"""
comp_kernel = mx.fast.metal_kernel(name="compute_bound", input_names=["a"], output_names=["out"], source=COMP_SRC)

def e3b():
    """Same sweep, but compute bound (400 dependent multiply adds per thread) so wasted SIMD lanes would show."""
    n = 2 ** (18 if QUICK else 20)
    a = mx.random.uniform(shape=(n,)); mx.eval(a)
    out = []
    for tg in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        f = lambda: mx.eval(comp_kernel(inputs=[a], template=[("ITERS", 400)], grid=(n, 1, 1), threadgroup=(tg, 1, 1),
                                        output_shapes=[(n,)], output_dtypes=[mx.float32])[0])
        t = bench(f, reps=15)
        out.append({"threadgroup": tg, "time_ms": t * 1e3})
        print("E3b", tg, f"{t*1e3:.2f} ms", flush=True)
    return out

STRIDE_SRC = """
    uint i = thread_position_in_grid.x;
    if (i < N) { uint j = (i * S) % N; out[i] = a[j]; }
"""
stride_kernel = mx.fast.metal_kernel(name="strided_read", input_names=["a"], output_names=["out"], source=STRIDE_SRC)

def e4():
    """Memory coalescing: thread i reads a[(i*stride) % N]. N is a power of two and every stride is ODD, so the map is a
    bijection: each element is read exactly once and the footprint is constant. (Version 1 used power of two strides,
    which revisit a shrinking subset of the array and confounded the result. Those runs are kept as results_run*.json.)"""
    n = 2 ** (22 if QUICK else 25)
    a = mx.random.uniform(shape=(n,)); mx.eval(a)
    out = []
    for s in [1, 3, 5, 9, 17, 33, 65, 129, 257, 1025]:
        f = lambda: mx.eval(stride_kernel(inputs=[a], template=[("N", n), ("S", s)], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                                          output_shapes=[(n,)], output_dtypes=[mx.float32])[0])
        t = bench(f, reps=15)
        out.append({"stride": s, "time_ms": t * 1e3, "useful_GBs": 8 * n / t / 1e9})
        print("E4", s, f"{t*1e3:.2f} ms  {8*n/t/1e9:.1f} GB/s", flush=True)
    return out

DIV_SRC = """
    uint i = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint grp = i / 32;
    bool heavy = (MODE == 0) ? ((lane & 1) == 0) : ((grp & 1) == 0);
    float x = a[i];
    if (heavy) { for (uint k = 0; k < ITERS; k++) { x = x * 1.0001f + 0.0001f; } }
    out[i] = x;
"""
div_kernel = mx.fast.metal_kernel(name="divergence", input_names=["a"], output_names=["out"], source=DIV_SRC)

def e5():
    """Branch divergence. Half of all threads do ITERS loop steps in both modes.
    MODE 0: heavy threads are even lanes, so every SIMD group of 32 contains both kinds.
    MODE 1: heavy threads are whole SIMD groups, so no group is split."""
    n = 2 ** (20 if QUICK else 22)
    iters = 2000
    a = mx.random.uniform(shape=(n,)); mx.eval(a)
    out = {}
    for mode, name in [(0, "divergent_within_simd_group"), (1, "uniform_per_simd_group")]:
        f = lambda: mx.eval(div_kernel(inputs=[a], template=[("MODE", mode), ("ITERS", iters)], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                                       output_shapes=[(n,)], output_dtypes=[mx.float32])[0])
        out[name] = bench(f, reps=15) * 1e3
        print("E5", name, f"{out[name]:.2f} ms", flush=True)
    out["slowdown_x"] = out["divergent_within_simd_group"] / out["uniform_per_simd_group"]
    return out

# ---------------------------------------------------------------- E6: launch overhead, many tiny kernels vs one fused
def e6():
    n = 1024
    a = mx.random.uniform(shape=(n,)); mx.eval(a)
    out = {}
    k = 200
    def many():
        x = a
        for _ in range(k): x = x * 1.0001 + 0.0001
        mx.eval(x)
    out["200_separate_ops_ms"] = bench(many, reps=10) * 1e3
    fused = mx.compile(lambda x: _loop(x, k))
    mx.eval(fused(a))
    out["compiled_ms"] = bench(lambda: mx.eval(fused(a)), reps=10) * 1e3
    xs = np.random.rand(n).astype(np.float32)
    def cpu():
        x = xs
        for _ in range(k): x = x * 1.0001 + 0.0001
    out["numpy_200_ops_ms"] = bench(cpu, reps=10) * 1e3
    print("E6", out, flush=True)
    return out

def _loop(x, k):
    for _ in range(k): x = x * 1.0001 + 0.0001
    return x

if __name__ == "__main__":
    ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "results"
    for name, fn in [("e1_vector_add", e1), ("e2_matmul", e2), ("e3_threadgroup", e3), ("e3b_threadgroup_compute", e3b), ("e4_stride", e4), ("e5_divergence", e5), ("e6_launch_overhead", e6)]:
        if ONLY and not name.startswith(ONLY): continue
        try:
            R[name] = fn()
        except Exception as ex:
            R[name] = {"error": repr(ex)}
            print("FAILED", name, repr(ex), flush=True)
        R["bench_spread"] = {"timed_cases": len(BENCH_LOG), "median_over_min_typical": float(np.median([b["median"]/b["min"] for b in BENCH_LOG]))}
        json.dump(R, open(os.path.join(HERE, TAG + ".json"), "w"), indent=1)
    print("done")
