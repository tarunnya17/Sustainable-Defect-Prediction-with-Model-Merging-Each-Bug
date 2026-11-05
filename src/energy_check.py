"""Stage 0 of a run: write down the machine and measure its idle power.

Writes <run>/results/machine.json with
  - host, OS, GPU (name, driver, power limit, whether NVML's energy counter works, bf16), CPU, RAM;
  - how CodeCarbon gets each part: GPU measured (NVML energy counter); CPU measured (RAPL) only if
    the RAPL files are readable, otherwise estimated from the CPU's rated power (TDP) and the load;
    RAM always estimated from the number of memory modules;
  - location, the carbon intensity CodeCarbon uses for it, PUE 1;
  - library versions; the git commit and whether src/ or requirements*.txt had uncommitted changes;
  - who else is on the machine now (logged-in users, load, processes of others on our GPU).
and one energy row, task "idle": the machine doing nothing for --idle-secs (5 min; 30 s for smoke
runs). Its power is the baseline, and its foreign_cpu_cores is what check E1 compares against.

Usage:  .venv/bin/python src/energy_check.py --run-dir runs/<time> [--seed 42] [--smoke]
"""
import argparse
import getpass
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import psutil
import pynvml
import torch

from common import ROOT, SEED, energy_tracker, foreign_gpu_procs, gpu_indices, log_wall, measured, pick_gpu, write_json

RAPL = Path("/sys/class/powercap")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def rapl_readable() -> bool:
    """True if CodeCarbon could read the CPU energy counters (on most servers only root can)."""
    files = list(RAPL.glob("intel-rapl:*/energy_uj"))
    try:
        return bool(files) and all(f.read_text() for f in files)
    except PermissionError:
        return False


def gpu_info(i: int) -> dict:
    h = pynvml.nvmlDeviceGetHandleByIndex(i)
    try:
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        counter = True
    except pynvml.NVMLError:
        counter = False
    return {"index": i, "name": pynvml.nvmlDeviceGetName(h),
            "memory_mib": pynvml.nvmlDeviceGetMemoryInfo(h).total // 2**20,
            "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
            "nvml_energy_counter": counter}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--idle-secs", type=float, default=300)
    ap.add_argument("--smoke", action="store_true", help="30 s idle instead of 5 min")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    idle_secs = 30 if args.smoke else args.idle_secs
    pick_gpu()

    tracker = energy_tracker("check")
    with measured(tracker, run, "check", "idle", args.seed):
        time.sleep(idle_secs)
    idle = pd.read_csv(run / "results" / "energy.csv").query("stage == 'check'").iloc[-1]

    # What CodeCarbon found (private attributes of CodeCarbon 3.3.2's hardware objects; pinned version).
    cpu = next(h for h in tracker._hardware if type(h).__name__ == "CPU")
    cpu_mode = getattr(cpu, "_mode", "?")
    me = getpass.getuser()
    machine = {
        "host": platform.node(), "os": platform.platform(),
        "gpus": [gpu_info(i) for i in gpu_indices()],
        "driver": pynvml.nvmlSystemGetDriverVersion(), "bf16": torch.cuda.is_bf16_supported(),
        "cpu": {"model": getattr(cpu, "_model", "?"), "threads": psutil.cpu_count(),
                "cores": psutil.cpu_count(logical=False)},
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "rapl_readable": rapl_readable(),
        "codecarbon": {
            "version": version("codecarbon"), "tracking_mode": "machine",
            "gpu": "measured (NVML energy counter)",
            "cpu": "measured (RAPL)" if cpu_mode == "intel_rapl" else
                   f"estimated ({cpu_mode}): TDP {getattr(cpu, '_tdp', '?')} W x (0.1 + 0.9 x load^3)",
            "cpu_mode": cpu_mode, "cpu_tdp_w": getattr(cpu, "_tdp", None),
            "cpu_tdp_generic": getattr(cpu, "_is_generic_tdp", None),
            "ram": f"estimated from the number of memory modules: {idle.ram_power:.1f} W",
            "ram_w": float(idle.ram_power)},
        "location": {"country": idle.country_iso_code, "region": idle.region,
                     "carbon_intensity_g_per_kwh": round(1000 * idle.emissions / idle.energy_consumed, 1)},
        "pue": 1.0,
        "idle": {"seconds": round(float(idle.duration), 1), "total_w": round(3.6e6 * idle.energy_consumed / idle.duration, 1),
                 "gpu_w": round(float(idle.gpu_power), 1), "cpu_w": round(float(idle.cpu_power), 1),
                 "ram_w": round(float(idle.ram_power), 1), "foreign_cpu_cores": float(idle.foreign_cpu_cores)},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     **{p: version(p) for p in ["transformers", "mergekit", "scikit-learn", "datasets"]}},
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "requirements.txt", "requirements-lock.txt"))},
        "others_now": {"users": sorted({u.name for u in psutil.users()} - {me}), "load_1min": os.getloadavg()[0],
                       "foreign_gpu_procs": foreign_gpu_procs()},
        "seed": args.seed, "smoke": args.smoke,
    }
    write_json(run / "results" / "machine.json", machine)
    log_wall(run, "check", args.seed)

    cc = machine["codecarbon"]
    print(f"{machine['host']}: {', '.join(g['name'] for g in machine['gpus'])} (driver {machine['driver']}), "
          f"{machine['cpu']['model']} ({machine['cpu']['threads']} threads), {machine['ram_gib']} GiB RAM")
    print(f"  GPU {cc['gpu']}; NVML energy counter works: {all(g['nvml_energy_counter'] for g in machine['gpus'])}")
    print(f"  CPU {cc['cpu']}  (RAPL readable: {machine['rapl_readable']})")
    print(f"  RAM {cc['ram']}")
    print(f"  idle {machine['idle']}")
    print(f"  location {machine['location']}, PUE 1")
    print(f"  git {machine['git']}")
    print(f"  others now {machine['others_now']}")


if __name__ == "__main__":
    main()
