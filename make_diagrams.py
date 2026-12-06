#!/usr/bin/env python3
"""Schematic diagrams for the GPU kernels 101 post. All are conceptual drawings, labelled as such."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

H = os.path.dirname(os.path.abspath(__file__)); F = f"{H}/figures"; os.makedirs(F, exist_ok=True)
BG, FG = "#fbfaf7", "#1c1c1c"
BLUE, ORG, GRN, GRY, PINK = "#2b6cb0", "#d9480f", "#2f9e44", "#adb5bd", "#c2255c"
plt.rcParams.update({"font.size": 13, "figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG})

def box(ax, x, y, w, h, fc, ec=FG, lw=1.2, text=None, fs=12, tc=FG, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text: ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

def canvas(w, h, title, sub="Schematic, not to scale"):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(0, 103, title, fontsize=17, fontweight="bold", va="bottom")
    ax.text(100, -3, sub, fontsize=10, color="#868e96", ha="right", va="top")
    return fig, ax

# 1 CPU vs GPU
fig, ax = canvas(11, 5.6, "A CPU is built for speed on one task. A GPU is built for width.")
ax.text(25, 92, "CPU: a few big cores", ha="center", fontsize=14, fontweight="bold", color=BLUE)
for i in range(4):
    box(ax, 4 + (i % 2) * 22, 48 + (i // 2) * 21, 20, 18, "#dbe7f5", BLUE, text="Core\n(big, fast,\nclever)", fs=10)
box(ax, 4, 30, 42, 14, "#eef2f7", BLUE, text="Large cache (hides memory delay)", fs=11)
box(ax, 4, 12, 42, 14, "#e9ecef", GRY, text="Main memory", fs=11)
ax.text(75, 92, "GPU: many small cores", ha="center", fontsize=14, fontweight="bold", color=ORG)
for r in range(6):
    for c in range(8):
        box(ax, 54 + c * 5.2, 48 + r * 7.1, 4.2, 5.6, "#fbd9c9", ORG, lw=.8, r=.01)
ax.text(75, 43.5, "many simple execution units, drawn as tiles", ha="center", fontsize=9, color="#6c757d")
box(ax, 54, 30, 42, 10, "#fdeee6", ORG, text="Small caches, shared", fs=11)
box(ax, 54, 12, 42, 14, "#e9ecef", GRY, text="High bandwidth memory", fs=11)
ax.text(25, 4, "Goal: finish ONE task as fast as possible", ha="center", fontsize=12, color=BLUE)
ax.text(75, 4, "Goal: finish MILLIONS of tasks per second", ha="center", fontsize=12, color=ORG)
fig.savefig(f"{F}/d1_cpu_vs_gpu.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 2 thread hierarchy
fig, ax = canvas(11, 5.8, "One kernel launch: grid, blocks, warps, threads")
box(ax, 0, 8, 100, 82, "#f4f1ea", GRY, text=None)
ax.text(2, 86, "GRID  =  one kernel launch", fontsize=13, fontweight="bold")
for i in range(4):
    x = 3 + i * 24
    box(ax, x, 42, 22, 38, "#ffffff", FG, lw=1.2)
    ax.text(x + 11, 76.5, f"Block {i}", ha="center", fontsize=11, fontweight="bold")
    for w in range(3):
        box(ax, x + 2, 48 + w * 8.6, 18, 7, "#fbd9c9", ORG, lw=.9, text=f"warp {w}: 32 threads", fs=8.5, r=.01)
ax.text(51, 37, "Every block is handed to ONE streaming multiprocessor (SM). A GPU has many SMs, so many blocks run side by side.",
        ha="center", fontsize=10.5)
box(ax, 3, 10, 94, 24, "#ffffff", FG, lw=1)
for t in range(32):
    box(ax, 5 + t * 2.7, 24, 2.2, 6, ORG if t % 2 == 0 else "#f0a37f", ORG, lw=.4, r=.005)
ax.text(50, 17, "One warp: 32 threads run the SAME instruction at the same moment (SIMT).\nIf they disagree on a branch, the two paths run one after the other.",
        ha="center", va="center", fontsize=10)
fig.savefig(f"{F}/d2_thread_hierarchy.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 3 memory ladder
fig, ax = canvas(11, 5.4, "The memory ladder: the closer to the math, the smaller and faster")
levels = [("Registers", "private to one thread, fastest", GRN, 58),
          ("Shared memory and L1 cache", "one SM, shared by the threads of a block", "#74b816", 70),
          ("Global memory (GPU DRAM)", "visible to every SM, biggest and slowest", ORG, 92)]
for i, (n, d, col, wd) in enumerate(levels):
    y = 66 - i * 28
    box(ax, 50 - wd / 2 * .9, y, wd * .9, 22, col, FG, text=None, lw=1)
    ax.text(50, y + 14, n, ha="center", fontsize=14, fontweight="bold", color="white")
    ax.text(50, y + 6, d, ha="center", fontsize=11, color="white")
ax.annotate("", xy=(4, 12), xytext=(4, 88), arrowprops=dict(arrowstyle="<->", color=FG, lw=1.5))
ax.text(7, 50, "faster, smaller\n\n\nslower, larger", fontsize=10, va="center")
fig.savefig(f"{F}/d3_memory_ladder.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 4 systolic array
fig, ax = canvas(11, 5.8, "A TPU matrix unit: data flows through a grid of multiply and add cells")
n = 4; x0, y0, cs = 30, 14, 14
for r in range(n):
    for c in range(n):
        box(ax, x0 + c * cs, y0 + (n - 1 - r) * cs, cs - 2, cs - 2, "#fbd9c9", PINK, lw=1, text="multiply\nand add", fs=8.5, r=.01)
for r in range(n):
    ax.add_patch(FancyArrowPatch((x0 - 14, y0 + (n - 1 - r) * cs + 5), (x0 - 1, y0 + (n - 1 - r) * cs + 5), arrowstyle="-|>", mutation_scale=14, color=BLUE, lw=2))
    ax.text(x0 - 15.5, y0 + (n - 1 - r) * cs + 5, f"x{r}", ha="right", va="center", fontsize=11, color=BLUE)
for c in range(n):
    ax.add_patch(FancyArrowPatch((x0 + c * cs + 5, y0 + n * cs + 6), (x0 + c * cs + 5, y0 + n * cs - 1), arrowstyle="-|>", mutation_scale=14, color=GRN, lw=2))
    ax.text(x0 + c * cs + 5, y0 + n * cs + 8, f"w{c}", ha="center", fontsize=11, color=GRN)
ax.text(0, 74, "Inputs stream in\nfrom the left", fontsize=11, color=BLUE, va="center")
ax.text(0, 88, "Weights are loaded\nand held from the top", fontsize=11, color=GRN, va="center")
ax.text(88, 38, "Partial sums\nmove cell to cell,\nthen collect in\naccumulators", fontsize=11, ha="left", va="center")
ax.text(50, 4, "A real TPU v1 matrix unit is 256 x 256 cells (Jouppi et al., 2017). Drawn here as 4 x 4.", ha="center", fontsize=10.5, color="#495057")
fig.savefig(f"{F}/d4_systolic.png", dpi=160, bbox_inches="tight"); plt.close(fig)
print("diagrams done")
