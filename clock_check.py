#!/usr/bin/env python3
"""
clock_check.py — quickly tell whether a GB10 (DGX Spark) is stuck in the
low-power state (GPU clock pegged at ~600-700 MHz instead of ~2400 MHz).

Usage:
    python3 clock_check.py            # 8 s bf16 matmul + nvidia-smi sampling
    python3 clock_check.py --seconds 20

It is read-only: it only runs a matmul on the GPU and reads nvidia-smi.
No network, no files written.

How to read it:
  * healthy : SM clock >= ~2000 MHz under load (typical ~2400 MHz), util ~96%
  * STUCK   : SM clock ~600-700 MHz under load, all throttle reasons Not Active
              -> need an AC power drain (see README)
"""
import argparse
import subprocess
import sys
import threading
import time


def sample(stop, rows):
    while time.time() < stop:
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=clocks.sm,power.draw,utilization.gpu,gpu_name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            line = (r.stdout or "").strip().splitlines()
            if line:
                rows.append(line[0])
        except Exception:
            pass
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=8)
    ap.add_argument("--size", type=int, default=4096)
    args = ap.parse_args()

    try:
        import torch
    except Exception as e:
        print("torch not importable:", e)
        sys.exit(2)
    if not torch.cuda.is_available():
        print("CUDA not available")
        sys.exit(2)

    stop = time.time() + args.seconds
    rows = []
    t = threading.Thread(target=sample, args=(stop, rows), daemon=True)
    t.start()

    a = torch.randn(args.size, args.size, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(args.size, args.size, device="cuda", dtype=torch.bfloat16)
    n = 0
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        c = a @ b
        n += 1
    torch.cuda.synchronize()
    print("matmuls in %ds: %d" % (args.seconds, n))
    t.join(timeout=3)

    print("\n#  clock   power   util%")
    for r in rows:
        parts = [p.strip() for p in r.split(",")]
        if len(parts) >= 3:
            print(" %6s  %7s  %5s" % (parts[0], parts[1], parts[2]))

    clocks = []
    for r in rows:
        p = [x.strip() for x in r.split(",")]
        try:
            clocks.append(float(p[0]))
        except Exception:
            pass
    if clocks:
        mx = max(clocks)
        print("\npeak SM clock: %.0f MHz" % mx)
        if mx < 1400:
            print("VERDICT: LIKELY STUCK in low-power state.")
            print(" -> do an AC power drain (unplug wall -> brick -> machine, wait >=5 min,")
            print("    reconnect wall -> brick -> machine). A reboot will NOT fix it.")
        else:
            print("VERDICT: looks healthy (clock ramps up under load).")


if __name__ == "__main__":
    main()
