"""The paper's energy tables over the measured runs (one run per seed), and checks E1-E3.

Reads each run's results/energy.csv, wall.csv, machine.json and test_metrics.json (pandas and scipy only)
and prints Markdown.

Tables
  1 Setup: machine, versions, what is measured and what is estimated, location, carbon intensity, PUE, idle power
  2 Stages: minutes, GPU / CPU / RAM / total kWh, mean GPU power, training FLOPs; mean ± SD over the runs
  3 Routes, the energy to obtain each 3-class model, next to its test macro-F1:
      joint     = the joint model's training stage
      merge     = Specialist A + Specialist B + the whole merge stage (all four methods' grids, because the
                  method is chosen on validation); "headline method only" = the merge stage's setup, checks,
                  and the headline method's grid and final merge (a lower bound)
      ensemble  = Specialist A + Specialist B
    with each run's ratio to joint and the mean ratio (n = 3 runs: no p-values)
  4 Inference (runs with a benchmark, energy_bench.py): J per 1,000 predictions, total and minus the idle power;
    Mann-Whitney U and Cliff's delta for each pair; break-even number of predictions between routes
  Headline (user, 2026-11-05): total energy = GPU (measured) + CPU and RAM (CodeCarbon estimates), always with the
  split; tables 3-5 also give GPU energy alone (measured; a lower bound, as in Dodge et al. 2022) and its ratios.
  5 Adding a class (a projection, labelled as such): one more specialist + one merge stage vs retraining joint
  6 CO2e: kWh x carbon intensity (CodeCarbon's for the location, and fixed values), and x PUE 1.56

Checks (fixed before the first measured run)
  E1 clean measurement: in every block of the run no foreign process on the GPU, and foreign CPU cores at most
     the run's idle value + 1; no CodeCarbon warning about the GPU in the logs. A run that fails is rerun.
  E2 bookkeeping: the measured blocks of every stage (except the benchmark) cover at least 90% of the
     stage's wall time (the rest is Python start-up). Smoke runs fail it: their stages are only seconds long.
  E3 sanity (benchmark): joint and merge use the same energy per prediction within 5% (same architecture,
     one pass); the ensemble uses 2x within 15% (two passes).

Usage:  .venv/bin/python src/energy_report.py --runs runs/<seed 42> runs/<seed 43> runs/<seed 44>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import ROOT, energy_rows, headline_merge

STAGES = ["check", "spec_a", "spec_b", "joint", "merge", "evaluate"]
ROUTES = {"joint": "Joint model", "merge": "Specialists + merge (all 4 methods' grids)",
          "merge_headline": "Specialists + merge (headline method only, lower bound)",
          "ensemble": "Specialists, run as an ensemble"}
CONFIGS = {"joint": "Joint model", "merge": "Headline merge", "ensemble": "Ensemble (2 passes)", "tfidf": "TF-IDF (CPU)"}
INTENSITY = {"World average": 475, "Canada": 170, "Saskatchewan": 660}   # g CO2e / kWh, sensitivity rows
PUE_TYPICAL = 1.56                                                       # Uptime Institute, 2024 survey average
E1_CPU_MARGIN, E2_MIN_COVER, E3_SAME, E3_ENSEMBLE = 1.0, 0.90, 0.05, (1.7, 2.3)
J_PER_KWH = 3.6e6


def pm(values, d: int = 4) -> str:
    """mean ± SD (sample SD; just the value for one run)."""
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.{d}f}" + (f" ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else "")


def sci(values) -> str:
    """mean ± SD in scientific notation (FLOPs)."""
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.3e}" + (f" ± {v.std(ddof=1):.1e}" if len(v) > 1 else "")


def md(rows) -> str:
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def load(run: Path) -> dict:
    read = lambda name: json.loads((run / "results" / name).read_text())
    return {"name": run.name, "dir": run, "e": energy_rows(run), "wall": energy_rows(run, "wall.csv"),
            "machine": read("machine.json"), "test": read("test_metrics.json")["models"],
            "headline": headline_merge(run)}


def stage_sum(r: dict, col: str) -> pd.Series:
    return r["e"][r["e"].stage != "bench"].groupby("stage")[col].sum()


def routes(r: dict, col: str = "energy_consumed") -> dict:
    s, m = stage_sum(r, col), r["e"][r["e"].stage == "merge"]
    h = r["headline"].removeprefix("merged_")
    head_only = m[m.task.isin(["setup", "checks", f"grid_{h}", f"final_{h}"])][col].sum()
    return {"joint": s["joint"], "merge": s["spec_a"] + s["spec_b"] + s["merge"],
            "merge_headline": s["spec_a"] + s["spec_b"] + head_only, "ensemble": s["spec_a"] + s["spec_b"]}


def route_f1(r: dict) -> dict:
    t = r["test"]
    return {"joint": t["joint"]["macro_f1"], "merge": t[r["headline"]]["macro_f1"],
            "merge_headline": t[r["headline"]]["macro_f1"], "ensemble": t["ensemble"]["macro_f1"]}


def break_even(cheap_train: str, E: dict, e: dict, other: str) -> str:
    """Predictions after which `other` (dearer to train, cheaper per prediction) has used less energy in total."""
    dE, de = E[other] - E[cheap_train], e[cheap_train] - e[other]
    if dE <= 0:
        return f"never: {other} is not dearer to train"
    if de <= 0:
        return f"never: {cheap_train} is not dearer per prediction"
    return f"{dE / de:,.0f} predictions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    args = ap.parse_args()
    runs = [load(p if p.is_absolute() else ROOT / p) for p in args.runs]
    m0 = runs[0]["machine"]
    out = [f"# Energy: {len(runs)} run(s), seeds {', '.join(str(r['machine']['seed']) for r in runs)}", ""]

    # 1 Setup -----------------------------------------------------------------------------------------
    same = all((r["machine"]["host"], r["machine"]["gpus"][0]["name"]) == (m0["host"], m0["gpus"][0]["name"]) for r in runs)
    cc, g, v = m0["codecarbon"], m0["gpus"][0], m0["versions"]
    rows = [("Host", m0["host"] + ("" if same else " (WARNING: the runs differ in host or GPU)")),
            ("GPU", f"{g['name']}, {g['memory_mib']:,} MiB, power limit {g['power_limit_w']:.0f} W, driver {m0['driver']}"),
            ("CPU", f"{m0['cpu']['model']}, {m0['cpu']['threads']} threads"), ("RAM", f"{m0['ram_gib']} GiB"),
            ("OS", m0["os"]), ("Software", ", ".join(f"{k} {x}" for k, x in v.items())),
            ("CodeCarbon", f"{cc['version']}, whole machine (tracking_mode {cc['tracking_mode']})"),
            ("GPU energy", cc["gpu"]), ("CPU energy", cc["cpu"]), ("RAM energy", cc["ram"]),
            ("Location", f"{m0['location']['country']} / {m0['location']['region']}, "
                         f"{m0['location']['carbon_intensity_g_per_kwh']} g CO₂e/kWh (CodeCarbon)"),
            ("PUE", "1 (IT energy only); × 1.56 in table 6"),
            ("Idle power", "; ".join(f"{r['machine']['seed']}: {r['machine']['idle']['total_w']} W "
                                     f"(GPU {r['machine']['idle']['gpu_w']}, CPU {r['machine']['idle']['cpu_w']}, "
                                     f"RAM {r['machine']['idle']['ram_w']})" for r in runs)),
            ("Code", "; ".join(f"{r['machine']['seed']}: {r['machine']['git']['commit'][:10]}"
                               + (" + UNCOMMITTED CHANGES" if r["machine"]["git"]["uncommitted_code"] else "")
                               for r in runs))]
    out += ["## 1 Setup", "", md([{"": a, "value": b} for a, b in rows]), ""]

    # 2 Stages ----------------------------------------------------------------------------------------
    rows = []
    for st in STAGES:
        per = [r["e"][r["e"].stage == st] for r in runs]
        if any(p.empty for p in per):
            continue
        hours = [p.duration.sum() / 3600 for p in per]
        flos = [p.flos.sum() for p in per]
        rows.append({"stage": st, "minutes": pm([60 * h for h in hours], 1),
                     **{f"{c} kWh": pm([p[f"{c.lower()}_energy"].sum() for p in per]) for c in ["GPU", "CPU", "RAM"]},
                     "total kWh": pm([p.energy_consumed.sum() for p in per]),
                     "mean GPU W": pm([1000 * p.gpu_energy.sum() / h for p, h in zip(per, hours)], 1),
                     "training FLOPs": sci(flos) if any(flos) else "–"})
    out += ["## 2 Stages (mean ± SD over the runs)", "",
            "`check` is the 5-minute idle baseline; `evaluate` (test scores) is not part of any route.", "", md(rows), ""]
    per_run = [{"run": r["name"], "seed": r["machine"]["seed"],
                **{st: f"{x:.4f}" for st, x in stage_sum(r, "energy_consumed").reindex(STAGES).dropna().items()}}
               for r in runs]
    out += ["<details><summary>Total kWh per stage and run</summary>", "", md(per_run), "", "</details>", ""]

    # 3 Routes ----------------------------------------------------------------------------------------
    E = [routes(r) for r in runs]                  # total energy (headline)
    G = [routes(r, "gpu_energy") for r in runs]    # GPU energy only (the measured part; a lower bound)
    H = [routes(r, "duration") for r in runs]
    F = [route_f1(r) for r in runs]
    ratio = lambda X, k: [x[k] / x["joint"] for x in X]
    rows = [{"route": name, "total kWh": pm([x[k] for x in E]), "total kWh per run": ", ".join(f"{x[k]:.4f}" for x in E),
             "total ratio to joint per run": ", ".join(f"{v:.2f}" for v in ratio(E, k)),
             "mean total ratio": f"{np.mean(ratio(E, k)):.2f}",
             "GPU kWh (measured)": pm([x[k] for x in G]), "mean GPU ratio": f"{np.mean(ratio(G, k)):.2f}",
             "hours": pm([x[k] / 3600 for x in H], 2), "test macro-F1": pm([f[k] for f in F])}
            for k, name in ROUTES.items()]
    out += ["## 3 Routes: energy to obtain each 3-class model", "",
            "Headline merge per run: " + ", ".join(f"{r['machine']['seed']}: {r['headline']}" for r in runs) +
            f". Total = GPU (measured) + CPU and RAM (estimated); GPU only = the measured part, a lower bound. "
            f"With {len(runs)} runs there are no p-values; the per-run ratios show the spread.", "", md(rows), ""]

    # 4 Inference -------------------------------------------------------------------------------------
    bench = [r for r in runs if (r["e"].stage == "bench").any()]
    e_pred = None
    if bench:
        r = bench[0]
        b = r["e"][r["e"].stage == "bench"].copy()
        idle = b[b.task == "idle"]
        p_idle = (J_PER_KWH * idle.energy_consumed / idle.duration).mean()
        b = b[b.task != "idle"]
        b["J"] = J_PER_KWH * b.energy_consumed
        b["J_gpu"] = J_PER_KWH * b.gpu_energy
        b["J_1000"] = 1000 * b.J / b.predictions
        b["J_1000_net"] = 1000 * (b.J - p_idle * b.duration) / b.predictions
        b["J_1000_gpu"] = 1000 * b.J_gpu / b.predictions
        rows = [{"configuration": CONFIGS[c], "repetitions": len(x), "predictions per repetition": f"{int(x.predictions.iloc[0]):,}",
                 "seconds": pm(x.duration, 1), "J per 1,000 predictions": pm(x.J_1000, 1),
                 "J per 1,000, minus idle": pm(x.J_1000_net, 1), "GPU J per 1,000 (measured)": pm(x.J_1000_gpu, 1),
                 "mean GPU W": pm(J_PER_KWH * x.gpu_energy / x.duration, 1)}
                for c in CONFIGS if not (x := b[b.task == c]).empty]
        pairs = []
        for a, c in [("joint", "merge"), ("joint", "ensemble"), ("merge", "ensemble"), ("joint", "tfidf")]:
            xa, xc = b[b.task == a].J_1000.to_numpy(), b[b.task == c].J_1000.to_numpy()
            if len(xa) and len(xc):
                u = mannwhitneyu(xa, xc, alternative="two-sided")
                ga, gc = b[b.task == a].J_1000_gpu.mean(), b[b.task == c].J_1000_gpu.mean()
                pairs.append({"pair": f"{CONFIGS[a]} vs {CONFIGS[c]}", "ratio of means, total": f"{xc.mean() / xa.mean():.3f}",
                              "ratio of means, GPU only": f"{gc / ga:.3f}" if ga > 0 else "–",
                              "Mann-Whitney U": f"{u.statistic:.0f}", "p": f"{u.pvalue:.2g}",
                              "Cliff's δ": f"{2 * u.statistic / (len(xa) * len(xc)) - 1:+.2f}"})
        per_pred = lambda col: {c: b[b.task == c][col].sum() / b[b.task == c].predictions.sum()
                                for c in ["joint", "merge", "ensemble"]}
        e_pred, g_pred = per_pred("J"), per_pred("J_gpu")
        E_mean = {k: J_PER_KWH * np.mean([x[k] for x in E]) for k in ROUTES}
        G_mean = {k: J_PER_KWH * np.mean([x[k] for x in G]) for k in ROUTES}
        be = [{"comparison": f"Ensemble route vs {other} route",
               "after this many predictions the second is cheaper (total energy)": break_even("ensemble", E_mean, e_pred, other),
               "the same with GPU energy only": break_even("ensemble", G_mean, g_pred, other)}
              for other in ["merge", "joint"]]
        out += [f"## 4 Inference (run {r['name']}; idle power from {len(idle)} idle blocks: {p_idle:.1f} W)", "",
                "Validation rows, predicted the way evaluate.py does. \"Minus idle\" subtracts the idle power over the "
                "block's duration.", "", md(rows), "",
                "Pairs (Mann-Whitney U and Cliff's δ on total J per 1,000 predictions; δ > 0: the second uses more):", "",
                md(pairs), "",
                "Break-even (mean route energies of table 3, energy per prediction of this table):", "", md(be), ""]

    # 5 Adding a class (projection) -------------------------------------------------------------------
    def add_class(col: str) -> tuple[list, list]:
        spec = [np.mean([stage_sum(r, col)[m] for m in ["spec_a", "spec_b"]]) for r in runs]
        return [s + stage_sum(r, col)["merge"] for s, r in zip(spec, runs)], [stage_sum(r, col)["joint"] for r in runs]
    (new_t, joint_t), (new_g, joint_g) = add_class("energy_consumed"), add_class("gpu_energy")
    out += ["## 5 Adding a class (projection, not measured)", "",
            "Assumes a third specialist costs the mean of A and B, the merge stage costs the same for k = 3, and a "
            "4-class joint model costs what the 3-class one does. Measured once the k = 3 design exists.", "",
            md([{"route": "Train one more specialist + merge again", "total kWh": pm(new_t), "GPU kWh": pm(new_g)},
                {"route": "Retrain the joint model", "total kWh": pm(joint_t), "GPU kWh": pm(joint_g)}]), ""]

    # 6 CO2e ------------------------------------------------------------------------------------------
    ci = m0["location"]["carbon_intensity_g_per_kwh"]
    sources = [(f"CodeCarbon, {m0['location']['region']} ({ci} g/kWh)", ci, 1.0)] + \
              [(f"{k} ({x} g/kWh)", x, 1.0) for k, x in INTENSITY.items()] + \
              [(f"CodeCarbon's value × PUE {PUE_TYPICAL}", ci, PUE_TYPICAL)]
    rows = [{"carbon intensity": name, **{ROUTES[k]: f"{np.mean([x[k] for x in E]) * g * pue:.1f}" for k in ROUTES}}
            for name, g, pue in sources]
    out += ["## 6 CO₂e per route (g CO₂e, mean kWh × intensity × PUE)", "", md(rows), ""]

    # Checks ------------------------------------------------------------------------------------------
    rows = []
    for r in runs:
        e, idle_cpu = r["e"], r["machine"]["idle"]["foreign_cpu_cores"]
        gpu_bad = e[e.foreign_gpu_procs > 0]
        cpu_bad = e[e.foreign_cpu_cores > idle_cpu + E1_CPU_MARGIN]
        warn = [l.strip() for f in sorted((r["dir"] / "logs").glob("*.log")) for l in f.read_text(errors="replace").splitlines()
                if "codecarbon WARNING" in l and "gpu" in l.lower()]
        # The benchmark loads models and warms up outside its blocks on purpose, so E2 leaves it out.
        cover = (e.groupby("stage").duration.sum() / r["wall"].set_index("stage").wall_s).drop("bench", errors="ignore").dropna()
        e1 = gpu_bad.empty and cpu_bad.empty and not warn
        rows.append({"run": r["name"],
                     "E1 clean": "pass" if e1 else "FAIL",
                     "blocks with foreign GPU processes": ", ".join(gpu_bad.stage + ":" + gpu_bad.task) or "–",
                     "idle foreign CPU cores": f"{idle_cpu:.2f}",
                     f"blocks with foreign CPU > idle + {E1_CPU_MARGIN:g} core":
                         ", ".join(cpu_bad.stage + ":" + cpu_bad.task) or "–",
                     "CodeCarbon GPU warnings": len(warn),
                     "E2 coverage": "pass" if (cover >= E2_MIN_COVER).all() else "FAIL",
                     "lowest coverage": f"{cover.min():.3f} ({cover.idxmin()})"})
    out += ["## Checks E1 (clean measurement) and E2 (blocks cover the stages)", "", md(rows), ""]
    if e_pred:
        same_e = abs(e_pred["merge"] / e_pred["joint"] - 1)
        ens = e_pred["ensemble"] / e_pred["joint"]
        ok = same_e <= E3_SAME and E3_ENSEMBLE[0] <= ens <= E3_ENSEMBLE[1]
        out += [f"**E3** (merge vs joint per prediction within {E3_SAME:.0%}: {same_e:.1%}; ensemble / joint in "
                f"[{E3_ENSEMBLE[0]}, {E3_ENSEMBLE[1]}]: {ens:.2f}) → **{'pass' if ok else 'FAIL'}**.", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
