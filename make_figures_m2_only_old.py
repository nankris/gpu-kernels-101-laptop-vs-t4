#!/usr/bin/env python3
"""Make blog figures from results.json (run 2, solid) and results_run1_median.json (run 1, hollow) so noise is visible."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
R2 = json.load(open(f"{H}/results_run2_best.json")); R1 = json.load(open(f"{H}/results_run1_median.json"))
F = f"{H}/figures"; os.makedirs(F, exist_ok=True)
BG, FG, GRID = "#fbfaf7", "#1c1c1c", "#dcd8cf"
C = {"cpu": "#2b6cb0", "gpu": "#d9480f", "gpu2": "#c2255c", "ok": "#2f9e44", "mute": "#868e96"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 13, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False})
NOTE = "MacBook Air M2, 8 GPU cores. Solid and hollow = two separate runs. Source: results_*.json"

def save(fig, name):
    fig.text(0.01, -0.045, NOTE, fontsize=9, color=C["mute"])
    fig.savefig(f"{F}/{name}.png", dpi=160, bbox_inches="tight"); plt.close(fig); print("wrote", name)

# 1 vector add time vs size
fig, ax = plt.subplots(figsize=(9.5, 5.4))
for k, lab, col in [("cpu_s", "CPU (NumPy)", C["cpu"]), ("mlx_s", "GPU (MLX)", C["gpu"]), ("mps_s", "GPU (PyTorch MPS)", C["gpu2"])]:
    ax.plot([x["n"] for x in R2["e1_vector_add"]], [x[k] * 1e6 for x in R2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
    ax.plot([x["n"] for x in R1["e1_vector_add"]], [x[k] * 1e6 for x in R1["e1_vector_add"]], "o", mfc="none", color=col, alpha=.6)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("Elements added (float32)"); ax.set_ylabel("Time per add, microseconds")
ax.set_title("Adding two arrays: the GPU loses small and wins by about 1.5x at large sizes", loc="left", fontweight="bold")
ax.legend(frameon=False); save(fig, "01_vector_add_time")

# 2 bandwidth
fig, ax = plt.subplots(figsize=(9.5, 5.4))
for k, lab, col in [("cpu_GBs", "CPU (NumPy)", C["cpu"]), ("mlx_GBs", "GPU (MLX)", C["gpu"])]:
    ax.plot([x["n"] for x in R2["e1_vector_add"]], [x[k] for x in R2["e1_vector_add"]], "o-", color=col, label=lab, lw=2)
ax.axhline(100, color=C["mute"], ls="--"); ax.text(2 ** 10, 103, "Apple's stated M2 peak: 100 GB/s", color=C["mute"], fontsize=11)
ax.set_xscale("log", base=2); ax.set_ylim(0, 115)
ax.set_xlabel("Elements added (float32)"); ax.set_ylabel("Memory traffic moved, GB/s")
ax.set_title("Vector add is limited by memory, not math", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="center left"); save(fig, "02_vector_add_bandwidth")

# 3 stride (odd strides, bijective map, constant footprint)
SA = json.load(open(f"{H}/stride_e4a.json"))["e4_stride"]; SB = json.load(open(f"{H}/stride_e4b.json"))["e4_stride"]
fig, ax = plt.subplots(figsize=(9.5, 5.4))
xs = [str(x["stride"]) for x in SB]
rb = [x["time_ms"] / SB[0]["time_ms"] for x in SB]; ra = [x["time_ms"] / SA[0]["time_ms"] for x in SA]
ax.bar(xs, rb, color=C["gpu"], alpha=.9, label="run B")
ax.plot(xs, ra, "D", mfc="none", color=FG, label="run A")
ax.set_xlabel("Stride in elements: thread i reads element (i x stride) mod N, every element read once"); ax.set_ylabel("Time relative to stride 1")
ax.set_title(f"Same bytes, scattered addresses: {max(ra):.0f}x to {max(rb):.0f}x slower", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left"); save(fig, "03_stride")

# 4 divergence
fig, ax = plt.subplots(figsize=(8, 5.2))
d2, d1 = R2["e5_divergence"], R1["e5_divergence"]
vals = [d2["uniform_per_simd_group"], d2["divergent_within_simd_group"]]
b = ax.bar(["Whole groups of 32\nagree on the branch", "Every group of 32\nsplits on the branch"], vals, color=[C["ok"], C["gpu"]], width=.55)
ax.plot([0, 1], [d1["uniform_per_simd_group"], d1["divergent_within_simd_group"]], "D", mfc="none", color=FG, label="run 1")
for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f} ms", ha="center", fontweight="bold")
ax.set_ylabel("Kernel time, ms"); ax.set_ylim(0, max(vals) * 1.25)
ax.set_title(f"Branch divergence: same work, {d1['slowdown_x']:.1f}x and {d2['slowdown_x']:.1f}x slower", loc="left", fontweight="bold")
ax.legend(frameon=False); save(fig, "04_divergence")

# 5 launch overhead
fig, ax = plt.subplots(figsize=(8.6, 5.2))
e2, e1_ = R2["e6_launch_overhead"], R1["e6_launch_overhead"]
labs = ["200 separate GPU ops", "Same math, fused\nby mx.compile", "Same math, CPU\n(NumPy)"]
v2 = [e2["200_separate_ops_ms"], e2["compiled_ms"], e2["numpy_200_ops_ms"]]
v1 = [e1_["200_separate_ops_ms"], e1_["compiled_ms"], e1_["numpy_200_ops_ms"]]
b = ax.bar(labs, v2, color=[C["gpu"], C["ok"], C["cpu"]], width=.55); ax.plot([0, 1, 2], v1, "D", mfc="none", color=FG, label="run 1")
for r, v in zip(b, v2): ax.text(r.get_x() + r.get_width() / 2, v + .05, f"{v:.2f} ms", ha="center", fontweight="bold")
ax.set_ylabel("Time, ms (1024 element array)"); ax.set_ylim(0, max(v2 + v1) * 1.2)
ax.set_title("Many tiny kernels: launch cost dominates", loc="left", fontweight="bold")
ax.legend(frameon=False); save(fig, "05_launch_overhead")

# 6 matmul
fig, ax = plt.subplots(figsize=(9.5, 5.4))
for k, lab, col in [("cpu_GFLOPS", "CPU (NumPy)", C["cpu"]), ("mlx_GFLOPS", "GPU (MLX)", C["gpu"]), ("mps_GFLOPS", "GPU (PyTorch MPS)", C["gpu2"])]:
    ax.plot([x["n"] for x in R2["e2_matmul"]], [x[k] for x in R2["e2_matmul"]], "o-", color=col, lw=2, label=lab)
    ax.plot([x["n"] for x in R1["e2_matmul"]], [x[k] for x in R1["e2_matmul"]], "o", mfc="none", color=col, alpha=.6)
ax.set_xscale("log", base=2); ax.set_xlabel("Matrix size n (n x n times n x n, float32)"); ax.set_ylabel("GFLOPS")
ax.set_title("Matrix multiply: GPU wins at mid sizes, and runs disagree", loc="left", fontweight="bold")
ax.legend(frameon=False); save(fig, "06_matmul")

# 7 threadgroup
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
for ax, key, ttl, y in [(axs[0], "e3_threadgroup", "Memory bound add", "time_ms"), (axs[1], "e3b_threadgroup_compute", "Compute bound loop", "time_ms")]:
    a2, a1 = R2[key], R1[key]; xs = [str(x["threadgroup"]) for x in a2]
    ax.plot(xs, [x[y] for x in a2], "o-", color=C["gpu"], lw=2); ax.plot(xs, [x[y] for x in a1], "o", mfc="none", color=FG)
    ax.set_title(ttl, loc="left", fontweight="bold"); ax.set_xlabel("Threads per threadgroup"); ax.set_ylim(0, None)
axs[0].set_ylabel("Time, ms"); fig.suptitle("Threadgroup size barely matters, except at 1", x=0.01, ha="left", fontweight="bold")
save(fig, "07_threadgroup")
