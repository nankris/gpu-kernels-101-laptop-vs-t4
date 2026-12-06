#!/usr/bin/env python3
"""Blog figures, two panels each: Apple M2 (local) and Tesla T4 (Kaggle). Solid = run 2, hollow = run 1.
Sources: results_run2_best.json, results_run1_median.json, stride_e4a/b.json (M2); results_cuda_run1/2.json (T4)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); F = f"{H}/figures"; os.makedirs(F, exist_ok=True)
L = lambda n: json.load(open(f"{H}/{n}"))
M2, M1 = L("results_run2_best.json"), L("results_run1_median.json")
SA, SB = L("stride_e4a.json")["e4_stride"], L("stride_e4b.json")["e4_stride"]
T2, T1 = L("results_cuda_run2.json"), L("results_cuda_run1.json")
BG, FG, GRID = "#fbfaf7", "#1c1c1c", "#dcd8cf"
C = {"cpu": "#2b6cb0", "gpu": "#d9480f", "gpu2": "#c2255c", "ok": "#2f9e44", "mute": "#868e96", "tc": "#6741d9"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG,
                     "ytick.color": FG, "text.color": FG, "font.size": 12, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7,
                     "axes.spines.top": False, "axes.spines.right": False})
NOTE = "Left: MacBook Air M2 (8 GPU cores, no fan). Right: Tesla T4 on Kaggle (40 SMs). Solid and hollow = two separate runs."
def save(fig, name, title, ytop=1.0):
    fig.suptitle(title, x=0.01, y=ytop + 0.04, ha="left", fontweight="bold", fontsize=15)
    fig.text(0.01, -0.03, NOTE, fontsize=9, color=C["mute"])
    fig.savefig(f"{F}/{name}.png", dpi=160, bbox_inches="tight"); plt.close(fig); print("wrote", name)
def two(w=13, h=5):
    fig, ax = plt.subplots(1, 2, figsize=(w, h)); ax[0].set_title("Apple M2", loc="left", color=C["mute"]); ax[1].set_title("Tesla T4", loc="left", color=C["mute"]); return fig, ax

# 01 vector add time
fig, ax = two()
for k, lab, col in [("cpu_s", "CPU (NumPy)", C["cpu"]), ("mlx_s", "GPU (MLX)", C["gpu"]), ("mps_s", "GPU (PyTorch MPS)", C["gpu2"])]:
    ax[0].plot([x["n"] for x in M2["e1_vector_add"]], [x[k] * 1e6 for x in M2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
    ax[0].plot([x["n"] for x in M1["e1_vector_add"]], [x[k] * 1e6 for x in M1["e1_vector_add"]], "o", mfc="none", color=col, alpha=.6)
for key, lab, col in [("cpu_s", "CPU (NumPy, Xeon)", C["cpu"]), ("gpu_wall_s", "GPU (PyTorch CUDA)", C["gpu"])]:
    ax[1].plot([x["n"] for x in T2["e1_vector_add"]], [x[key]["min"] * 1e6 for x in T2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
    ax[1].plot([x["n"] for x in T1["e1_vector_add"]], [x[key]["min"] * 1e6 for x in T1["e1_vector_add"]], "o", mfc="none", color=col, alpha=.6)
for a in ax: a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("Elements added (float32)"); a.legend(frameon=False)
ax[0].set_ylabel("Time per add, microseconds"); save(fig, "01_vector_add_time", "Adding two arrays: a fixed launch cost, then the GPU pulls away")

# 02 bandwidth
fig, ax = two()
for k, lab, col in [("cpu_GBs", "CPU (NumPy)", C["cpu"]), ("mlx_GBs", "GPU (MLX)", C["gpu"])]:
    ax[0].plot([x["n"] for x in M2["e1_vector_add"]], [x[k] for x in M2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
ax[0].axhline(100, color=C["mute"], ls="--"); ax[0].text(2 ** 10, 104, "Apple's stated peak: 100 GB/s", color=C["mute"], fontsize=10); ax[0].set_ylim(0, 125)
for k, lab, col in [("cpu_GBs", "CPU (NumPy, Xeon)", C["cpu"]), ("gpu_event_GBs", "GPU (CUDA, event timed)", C["gpu"])]:
    ax[1].plot([x["n"] for x in T2["e1_vector_add"]], [x[k] for x in T2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
ax[1].axhline(300, color=C["mute"], ls="--"); ax[1].text(2 ** 10, 309, "NVIDIA datasheet: 300 GB/s", color=C["mute"], fontsize=10); ax[1].set_ylim(0, 370)
for a in ax: a.set_xscale("log", base=2); a.set_xlabel("Elements added (float32)"); a.legend(frameon=False, loc="center left")
ax[0].set_ylabel("Memory traffic moved, GB/s"); save(fig, "02_vector_add_bandwidth", "A vector add is limited by memory, not math")

# 06 matmul
fig, ax = two()
for k, lab, col in [("cpu_GFLOPS", "CPU (NumPy)", C["cpu"]), ("mlx_GFLOPS", "GPU (MLX)", C["gpu"]), ("mps_GFLOPS", "GPU (PyTorch MPS)", C["gpu2"])]:
    ax[0].plot([x["n"] for x in M2["e2_matmul"]], [x[k] for x in M2["e2_matmul"]], "o-", color=col, lw=2, label=lab)
    ax[0].plot([x["n"] for x in M1["e2_matmul"]], [x[k] for x in M1["e2_matmul"]], "o", mfc="none", color=col, alpha=.6)
for k, lab, col in [("cpu_GFLOPS", "CPU (NumPy)", C["cpu"]), ("gpu_fp32_GFLOPS", "GPU fp32 (CUDA cores)", C["gpu"]), ("gpu_fp16_tensorcore_GFLOPS", "GPU fp16 (Tensor Cores)", C["tc"])]:
    pts = [(x["n"], x[k]) for x in T2["e2_matmul"] if x[k]]; ax[1].plot(*zip(*pts), "o-", color=col, lw=2, label=lab)
    pts = [(x["n"], x[k]) for x in T1["e2_matmul"] if x[k]]; ax[1].plot(*zip(*pts), "o", mfc="none", color=col, alpha=.6)
ax[1].axhline(8100, color=C["mute"], ls="--"); ax[1].text(130, 8700, "datasheet fp32 peak 8.1 TFLOPS", color=C["mute"], fontsize=10)
for a in ax: a.set_xscale("log", base=2); a.set_xlabel("Matrix size n (n x n times n x n)")
ax[0].legend(frameon=False, loc="upper left"); ax[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.62))
ax[0].set_ylabel("GFLOPS"); save(fig, "06_matmul", "Matrix multiply reuses data, so the GPU finally gets to work")

# 07 threadgroup (rows: memory bound / compute bound)
fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for r, (mk, lab) in enumerate([("e3_threadgroup", "Memory bound add"), ("e3b_threadgroup_compute", "Compute bound loop")]):
    for c, (A, B, name) in enumerate([(M2, M1, "Apple M2"), (T2, T1, "Tesla T4")]):
        ax = axs[r][c]; a, b = A[mk], B[mk]; xs = [str(x["threadgroup"]) for x in a]
        ax.plot(xs, [x["time_ms"] for x in a], "o-", color=C["gpu"], lw=2); ax.plot(xs, [x["time_ms"] for x in b], "o", mfc="none", color=FG)
        ax.set_title(f"{lab}, {name}", loc="left", color=C["mute"]); ax.set_ylim(0, None)
        if r == 1: ax.set_xlabel("Threads per block (threadgroup)")
        if c == 0: ax.set_ylabel("Time, ms")
save(fig, "07_threadgroup", "Threads per block: a shrug on the M2, a 25x cliff on the T4")

# 03 stride
fig, ax = two()
xs = [str(x["stride"]) for x in SB]
ax[0].bar(xs, [x["time_ms"] / SB[0]["time_ms"] for x in SB], color=C["gpu"], alpha=.9); ax[0].plot(xs, [x["time_ms"] / SA[0]["time_ms"] for x in SA], "D", mfc="none", color=FG)
t2, t1 = T2["e4_stride"], T1["e4_stride"]
ax[1].bar(xs, [x["time_ms"] / t2[0]["time_ms"] for x in t2], color=C["gpu"], alpha=.9); ax[1].plot(xs, [x["time_ms"] / t1[0]["time_ms"] for x in t1], "D", mfc="none", color=FG)
for a in ax: a.set_xlabel("Stride: thread i reads element (i x stride) mod N"); a.tick_params(axis="x", labelsize=9)
ax[0].set_ylabel("Time relative to stride 1"); save(fig, "03_stride", "Same bytes, scattered addresses: 8x to 16x slower on the M2, 14.6x on the T4")

# 04 divergence
fig, ax = two(11, 4.8)
for a, (u, d, u1, d1) in zip(ax, [(M2["e5_divergence"]["uniform_per_simd_group"], M2["e5_divergence"]["divergent_within_simd_group"], M1["e5_divergence"]["uniform_per_simd_group"], M1["e5_divergence"]["divergent_within_simd_group"]),
                                   (T2["e5_divergence"]["uniform_per_warp"], T2["e5_divergence"]["divergent_within_warp"], T1["e5_divergence"]["uniform_per_warp"], T1["e5_divergence"]["divergent_within_warp"])]):
    b = a.bar(["Whole groups of 32\nagree", "Every group of 32\nsplits"], [u, d], color=[C["ok"], C["gpu"]], width=.55)
    a.plot([0, 1], [u1, d1], "D", mfc="none", color=FG)
    for r, v in zip(b, [u, d]): a.text(r.get_x() + r.get_width() / 2, v * 1.02, f"{v:.1f} ms", ha="center", fontweight="bold")
    a.set_ylim(0, d * 1.25)
ax[0].set_ylabel("Kernel time, ms"); save(fig, "04_divergence", "Branch divergence: the same work takes about 1.7x to 2x longer")

# 05 launch overhead
fig, ax = two(13, 5)
e, e1 = M2["e6_launch_overhead"], M1["e6_launch_overhead"]
ax[0].bar(["200 separate\nGPU ops", "Fused\n(mx.compile)", "CPU\n(NumPy)"], [e["200_separate_ops_ms"], e["compiled_ms"], e["numpy_200_ops_ms"]], color=[C["gpu"], C["ok"], C["cpu"]], width=.55)
ax[0].plot([0, 1, 2], [e1["200_separate_ops_ms"], e1["compiled_ms"], e1["numpy_200_ops_ms"]], "D", mfc="none", color=FG)
for i, (v, w) in enumerate(zip([e["200_separate_ops_ms"], e["compiled_ms"], e["numpy_200_ops_ms"]], [e1["200_separate_ops_ms"], e1["compiled_ms"], e1["numpy_200_ops_ms"]])): ax[0].text(i + .3, max(v, w) * .98, f"{v:.2f}", ha="left", va="top", fontweight="bold")
t, t1_ = T2["e6_launch_overhead"], T1["e6_launch_overhead"]
vals = [t["200_separate_ops_ms"], t["cuda_graph_ms"], t["torch_compile_ms"], t["numpy_200_ops_ms"]]
ax[1].bar(["200 separate\nGPU ops", "CUDA graph\n(replay)", "torch.compile\n(fused)", "CPU\n(NumPy)"], vals, color=[C["gpu"], C["tc"], C["ok"], C["cpu"]], width=.55)
ax[1].plot([0, 1, 2, 3], [t1_["200_separate_ops_ms"], t1_["cuda_graph_ms"], t1_["torch_compile_ms"], t1_["numpy_200_ops_ms"]], "D", mfc="none", color=FG)
for i, v in enumerate(vals): ax[1].text(i + .3, max(v, [t1_["200_separate_ops_ms"], t1_["cuda_graph_ms"], t1_["torch_compile_ms"], t1_["numpy_200_ops_ms"]][i]) + .12, f"{v:.3f}" if v < .1 else f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
ax[0].set_ylabel("Time for 200 small steps, ms"); save(fig, "05_launch_overhead", "Many tiny kernels: launch cost dominates, fusing removes it")
