#!/usr/bin/env python3
"""Put a moderate, adjustable load on the CPU and print temperatures.

usage: python3 cpuload.py [workers=6] [seconds=60]

Each worker is a separate process running a busy loop (one core each), so
6 workers on a 12-core CPU is about a quarter of the hardware threads.
Temperatures are read from /sys/class/hwmon every 2 s; if the CPU value
(k10temp Tctl) never changes while the board sensors do, the CPU sensor
reading is frozen. Ctrl-C stops everything.
"""
import glob
import multiprocessing as mp
import os
import sys
import time


def burn(stop):
    x = 0.0001
    while not stop.is_set():
        for _ in range(100_000):
            x = x * 1.0000001 + 0.0000001


def read_temps():
    out = []
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            name = open(os.path.join(d, "name")).read().strip()
        except OSError:
            continue
        for f in sorted(glob.glob(os.path.join(d, "temp*_input"))):
            label_file = f.replace("_input", "_label")
            label = open(label_file).read().strip() if os.path.exists(label_file) else os.path.basename(f)[:-6]
            try:
                out.append(f"{name}/{label}={int(open(f).read()) / 1000:.1f}")
            except (OSError, ValueError):
                pass
    return out


def avg_mhz():
    vals = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return sum(vals) / len(vals)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    print(f"{workers} busy workers for {seconds} s (Ctrl-C to stop)")
    print("idle:", " ".join(read_temps()), f"avgMHz={avg_mhz():.0f}")
    stop = mp.Event()
    procs = [mp.Process(target=burn, args=(stop,), daemon=True) for _ in range(workers)]
    for p in procs:
        p.start()
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            time.sleep(2)
            print(f"{time.time() - t0:5.0f}s", " ".join(read_temps()), f"avgMHz={avg_mhz():.0f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for p in procs:
            p.join(timeout=2)
    print("stopped; cooling down:")
    for _ in range(5):
        time.sleep(2)
        print("      ", " ".join(read_temps()), flush=True)


if __name__ == "__main__":
    main()
