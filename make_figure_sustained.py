"""08_sustained.png: T4 sustained fp32 matmul over 25 s per size, with SM clock from nvidia-smi.
Input: results/devquery/results_devquery.json (Kaggle kernel gpu-kernels-101-devquery)."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figures", exist_ok=True)
import matplotlib.pyplot as plt
BG, FG, GRID = "#fbfaf7", "#1c1c1c", "#dcd8cf"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 10, "axes.grid": True, "grid.color": GRID})
d = json.load(open("results/devquery/results_devquery.json"))
col = {2048: "#2f6fdb", 4096: "#d9532b"}
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
for s in d["sustained"]:
    n = s["n"]; t = np.array([x["t"] for x in s["perf"]]); g = np.array([x["GFLOPS"] for x in s["perf"]]) / 1000
    k = 15 if n == 2048 else 1
    gs = np.convolve(g, np.ones(k) / k, mode="valid") if k > 1 else g
    a.plot(t[k - 1:], gs, color=col[n], lw=1.8, label=f"n = {n:,}  (mean {g.mean():.2f})")
    rows = [e.split("\n")[0].split(", ") for e in s["smi"]]       # first line is the busy GPU
    clk = np.array([int(r[0]) for r in rows]); tt = np.linspace(0, t[-1], len(clk))
    b.plot(tt, clk, color=col[n], lw=1.8, marker="o", ms=3, label=f"n = {n:,}  (mean {clk.mean():.0f} MHz)")
a.axhline(8.1, color=FG, ls="--", lw=1); a.text(0.3, 8.2, "datasheet 8.1", fontsize=9)
a.axhline(6.8, color="#7a7a7a", ls=":", lw=1.2); a.text(0.3, 6.9, "my earlier best of N, n = 2,048: 6.8", fontsize=9, color="#555")
a.set_ylim(0, 9.2); a.set_xlabel("seconds into the run"); a.set_ylabel("TFLOPS, 32 bit matmul")
a.set_title("Sustained throughput stays near 4 TFLOPS", loc="left", fontweight="bold"); a.legend(loc="lower right")
b.axhline(1590, color=FG, ls="--", lw=1); b.text(0.3, 1620, "maximum SM clock 1,590 MHz", fontsize=9)
b.set_ylim(0, 1800); b.set_xlabel("seconds into the run (sample times evenly spaced, estimated)"); b.set_ylabel("SM clock, MHz")
b.set_title("The clock sits at about half of its maximum", loc="left", fontweight="bold"); b.legend(loc="lower right")
fig.text(0.01, -0.02, "One Kaggle Tesla T4, 25 seconds per size. Power draw averaged 67.7 W against a 70 W limit; the software power cap was active in 75 of 76 samples, thermal slowdown in none.", fontsize=9, color="#555")
fig.tight_layout(); fig.savefig("figures/08_sustained.png", dpi=160, bbox_inches="tight"); print("wrote 08_sustained")
