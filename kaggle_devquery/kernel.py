#!/usr/bin/env python3
"""T4 follow up: (1) real device attribute queries via numba (warp size, SMs, L2, max threads), and via torch if present,
(2) test the throttling guess: sample SM clock, power, temperature and throttle reasons with nvidia-smi while running
sustained fp32 matmul at n=2048 and n=4096. Writes results_devquery.json in the output directory"""
import json, subprocess, threading, time, os
import numpy as np, torch
from numba import cuda

OUT = os.environ.get("RESULTS_DIR", ".")
os.makedirs(OUT, exist_ok=True)
R = {}
dev = cuda.get_current_device()
R["numba"] = {"name": dev.name.decode() if isinstance(dev.name, bytes) else dev.name, "WARP_SIZE": dev.WARP_SIZE,
              "MULTIPROCESSOR_COUNT": dev.MULTIPROCESSOR_COUNT, "MAX_THREADS_PER_BLOCK": dev.MAX_THREADS_PER_BLOCK,
              "MAX_THREADS_PER_MULTIPROCESSOR": dev.MAX_THREADS_PER_MULTIPROCESSOR, "COMPUTE_CAPABILITY": dev.compute_capability,
              "L2_CACHE_SIZE": getattr(dev, "L2_CACHE_SIZE", None), "MAX_SHARED_MEMORY_PER_BLOCK": dev.MAX_SHARED_MEMORY_PER_BLOCK,
              "CLOCK_RATE_kHz": dev.CLOCK_RATE, "MEMORY_CLOCK_RATE_kHz": getattr(dev, "MEMORY_CLOCK_RATE", None),
              "GLOBAL_MEMORY_BUS_WIDTH_bits": getattr(dev, "GLOBAL_MEMORY_BUS_WIDTH", None)}
p = torch.cuda.get_device_properties(0)
R["torch_has_warp_size_attr"] = hasattr(p, "warp_size")
R["torch_warp_size"] = getattr(p, "warp_size", None)
R["torch_L2_cache_size"] = getattr(p, "L2_cache_size", None)
print("DEVQUERY", json.dumps(R), flush=True)

Q = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_slowdown,clocks_throttle_reasons.sw_thermal_slowdown"
def sample(stop, rows):
    while not stop.is_set():
        o = subprocess.run(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        rows.append({"t": time.time(), "raw": o}); time.sleep(0.5)

def sustained(n, seconds=25):
    a = torch.rand(n, n, device="cuda"); b = torch.rand(n, n, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    for _ in range(3): a @ b
    torch.cuda.synchronize()
    rows, stop = [], threading.Event(); th = threading.Thread(target=sample, args=(stop, rows)); th.start()
    fl = 2 * n ** 3; log = []; t0 = time.time()
    while time.time() - t0 < seconds:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(5): a @ b
        e.record(); torch.cuda.synchronize()
        log.append({"t": round(time.time() - t0, 2), "GFLOPS": fl * 5 / (s.elapsed_time(e) / 1e3) / 1e9})
    stop.set(); th.join()
    return {"n": n, "perf": log, "smi_columns": Q, "smi": [r["raw"] for r in rows]}

R["sustained"] = [sustained(2048), sustained(4096)]
for s in R["sustained"]:
    g = [x["GFLOPS"] for x in s["perf"]]
    print("SUSTAINED n", s["n"], "first", round(g[0]), "last", round(g[-1]), "min", round(min(g)), "max", round(max(g)), flush=True)
    print("  smi first/mid/last:", s["smi"][0], "|", s["smi"][len(s["smi"]) // 2], "|", s["smi"][-1], flush=True)
json.dump(R, open(os.path.join(OUT, "results_devquery.json"), "w"), indent=1)
print("ALL DONE", flush=True)
