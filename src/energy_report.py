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
    with each run's ratio to joint and the mean ratio (n = 3 runs: no p-values)
  4 Inference (runs with a benchmark, energy_bench.py): J per 1,000 predictions, total and minus the idle power;
    Mann-Whitney U and Cliff's delta for joint vs merge
  (The ensemble route, the TF-IDF benchmark row and the break-even table were removed on 2026-11-18, user decision;
  older runs' benchmark rows for them are ignored.)
  Headline (user, 2026-11-05): total energy = GPU (measured) + CPU and RAM (CodeCarbon estimates), always with the
  split; tables 3-5 also give GPU energy alone (measured; a lower bound, as in Dodge et al. 2022) and its ratios.
  5 Adding a class. Without k = 3 runs: a projection (one more specialist + one merge stage vs retraining joint).
    With --k3-runs (overlapped) [and --dis-runs (disjoint)], one per seed: measured. Overlapped: Specialist C +
    the 3-way merge vs the 4-class joint model, and the whole k = 3 merge route (A and B from the k = 2 run of the
    same seed). Disjoint: Specialist C (shared with the overlapped run) + its own merge; retraining A and B without
    C is shown but is not a route. The projection is kept beside it.
  6 CO2e: kWh x carbon intensity (CodeCarbon's for the location, and fixed values), and x PUE 1.56

Checks (fixed before the first measured run; E1 and E2 are also applied to the k = 3 runs)
  E1 clean measurement: in every block of the run no foreign process on the GPU, and foreign CPU cores at most
     the run's idle value + 1; no CodeCarbon warning about the GPU in the logs. A run that fails is rerun.
  E2 bookkeeping: the measured blocks of every stage (except the benchmark and k = 3's adopt_* stages) cover at least 90% of the
     stage's wall time (the rest is Python start-up). Smoke runs fail it: their stages are only seconds long.
  E3 sanity (benchmark): joint and merge use the same energy per prediction within 5% (same architecture,
     one pass).

Usage:  .venv/bin/python src/energy_report.py --runs runs/<seed 42> runs/<seed 43> runs/<seed 44>
            [--k3-runs runs/<k3 s42> ... --dis-runs runs/<k3 disjoint s42> ...]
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
          "merge_headline": "Specialists + merge (headline method only, lower bound)"}
CONFIGS = {"joint": "Joint model", "merge": "Headline merge"}
INTENSITY = {"World average": 475, "Canada": 170, "Saskatchewan": 660}   # g CO2e / kWh, sensitivity rows
PUE_TYPICAL = 1.56                                                       # Uptime Institute, 2024 survey average
E1_CPU_MARGIN, E2_MIN_COVER, E3_SAME = 1.0, 0.90, 0.05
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
            "merge_headline": s["spec_a"] + s["spec_b"] + head_only}


def route_f1(r: dict) -> dict:
    t = r["test"]
    return {"joint": t["joint"]["macro_f1"], "merge": t[r["headline"]]["macro_f1"],
            "merge_headline": t[r["headline"]]["macro_f1"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path, help="the k = 2 runs, one per seed")
    ap.add_argument("--k3-runs", nargs="*", default=[], type=Path, help="k = 3 overlapped runs, one per seed")
    ap.add_argument("--dis-runs", nargs="*", default=[], type=Path, help="k = 3 disjoint runs, one per seed")
    args = ap.parse_args()
    runs = [load(p if p.is_absolute() else ROOT / p) for p in args.runs]
    k3 = [load(p if p.is_absolute() else ROOT / p) for p in args.k3_runs]
    dis = [load(p if p.is_absolute() else ROOT / p) for p in args.dis_runs]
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
            "`check` is the 5-minute idle baseline; `evaluate` (test scores) is not part of any route. In runs made "
            "before 2026-11-18 `evaluate` also holds the TF-IDF fit and the ensemble pass, since removed.", "", md(rows), ""]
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

    # 4 Inference (k = 2 benchmark; 4b: k = 3 benchmark, 3-way merge vs 4-class joint) ---------------------
    e_pred = {}
    for label, title, group in [("k = 2", "4 Inference", runs), ("k = 3", "4b Inference, k = 3 (3-way merge vs 4-class joint)", k3)]:
        bench = [r for r in group if (r["e"].stage == "bench").any()]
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
            for a, c in [("joint", "merge")]:
                xa, xc = b[b.task == a].J_1000.to_numpy(), b[b.task == c].J_1000.to_numpy()
                if len(xa) and len(xc):
                    u = mannwhitneyu(xa, xc, alternative="two-sided")
                    ga, gc = b[b.task == a].J_1000_gpu.mean(), b[b.task == c].J_1000_gpu.mean()
                    pairs.append({"pair": f"{CONFIGS[a]} vs {CONFIGS[c]}", "ratio of means, total": f"{xc.mean() / xa.mean():.3f}",
                                  "ratio of means, GPU only": f"{gc / ga:.3f}" if ga > 0 else "–",
                                  "Mann-Whitney U": f"{u.statistic:.0f}", "p": f"{u.pvalue:.2g}",
                                  "Cliff's δ": f"{2 * u.statistic / (len(xa) * len(xc)) - 1:+.2f}"})
            e_pred[label] = {c: b[b.task == c].J.sum() / b[b.task == c].predictions.sum() for c in CONFIGS}
            out += [f"## {title} (run {r['name']}; idle power from {len(idle)} idle blocks: {p_idle:.1f} W)", "",
                    "Validation rows, predicted the way evaluate.py does. \"Minus idle\" subtracts the idle power over the "
                    "block's duration.", "", md(rows), "",
                    "Pair (Mann-Whitney U and Cliff's δ on total J per 1,000 predictions; δ > 0: the second uses more):", "",
                    md(pairs), ""]

    # 5 Adding a class -------------------------------------------------------------------------------
    def add_class(col: str) -> tuple[list, list]:
        spec = [np.mean([stage_sum(r, col)[m] for m in ["spec_a", "spec_b"]]) for r in runs]
        return [s + stage_sum(r, col)["merge"] for s, r in zip(spec, runs)], [stage_sum(r, col)["joint"] for r in runs]
    (new_t, joint_t), (new_g, joint_g) = add_class("energy_consumed"), add_class("gpu_energy")
    projection = [{"route": "Projection: train one more specialist + merge again", "total kWh": pm(new_t), "GPU kWh": pm(new_g)},
                  {"route": "Projection: retrain the joint model", "total kWh": pm(joint_t), "GPU kWh": pm(joint_g)}]
    if not k3:
        out += ["## 5 Adding a class (projection, not measured)", "",
                "Assumes a third specialist costs the mean of A and B, the merge stage costs the same for k = 3, and a "
                "4-class joint model costs what the 3-class one does. Measured once the k = 3 design exists.", "",
                md([{**r, "route": r["route"].removeprefix("Projection: ").capitalize()} for r in projection]), ""]
    else:
        seed = lambda r: r["machine"]["seed"]
        by_seed = lambda rs: {seed(r): r for r in rs}
        k2s, k3s, diss = by_seed(runs), by_seed(k3), by_seed(dis)
        assert set(k3s) <= set(k2s) and set(diss) <= set(k3s), "every k = 3 run needs the k = 2 / overlapped run of its seed"
        f1 = lambda r, m: r["test"][r["headline"] if m == "headline" else m]["macro_f1"]

        def route(name: str, parts, model=None, runs3=k3s):
            """parts(seed, col) -> kWh; model(seed) -> test macro-F1 or None."""
            seeds = sorted(runs3)
            tot, gpu = [parts(x, "energy_consumed") for x in seeds], [parts(x, "gpu_energy") for x in seeds]
            ref = [stage_sum(k3s[x], "energy_consumed")["joint"] for x in seeds]
            return {"route": name, "total kWh": pm(tot), "GPU kWh": pm(gpu),
                    "ratio to the 4-class joint (total)": f"{np.mean([t / r for t, r in zip(tot, ref)]):.2f}",
                    "seeds": ", ".join(map(str, seeds)),
                    "test macro-F1": pm([model(x) for x in seeds]) if model else "–"}
        S = lambda rs, x, st, col: stage_sum(rs[x], col)[st]
        rows = [route("Add C, overlapped: train Specialist C + merge A, B, C",
                      lambda x, col: S(k3s, x, "spec_c", col) + S(k3s, x, "merge", col), lambda x: f1(k3s[x], "headline")),
                route("Retrain the joint model (4 classes)", lambda x, col: S(k3s, x, "joint", col),
                      lambda x: f1(k3s[x], "joint")),
                route("Whole k = 3 merge route: A, B (k = 2 runs) + C + merge",
                      lambda x, col: S(k2s, x, "spec_a", col) + S(k2s, x, "spec_b", col) + S(k3s, x, "spec_c", col)
                      + S(k3s, x, "merge", col), lambda x: f1(k3s[x], "headline"))]
        if diss:
            rows += [route("Add C, disjoint: Specialist C (shared) + merge A, B, C",
                           lambda x, col: S(k3s, x, "spec_c", col) + S(diss, x, "merge", col),
                           lambda x: f1(diss[x], "headline"), diss),
                     route("Disjoint only: retrain A and B without C (not a route)",
                           lambda x, col: S(diss, x, "spec_a", col) + S(diss, x, "spec_b", col), runs3=diss)]
        out += ["## 5 Adding a class (measured, k = 3)", "",
                "Overlapped (main): A and B are the k = 2 models of the same seed, not retrained; only Specialist C is "
                "trained, then the three are merged (all 4 methods' grids). The alternative retrains a 4-class joint "
                "model. Test macro-F1 is over 4 classes (A, B, C, Other), so it is not comparable with table 3's "
                "3-class numbers. `adopt_*` stages (copying a model in) are not counted.", "", md(rows), "",
                "The projection made before k = 3 existed, for comparison:", "", md(projection), ""]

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
    for r in runs + k3 + dis:
        e, idle_cpu = r["e"], r["machine"]["idle"]["foreign_cpu_cores"]
        gpu_bad = e[e.foreign_gpu_procs > 0]
        cpu_bad = e[e.foreign_cpu_cores > idle_cpu + E1_CPU_MARGIN]
        warn = [l.strip() for f in sorted((r["dir"] / "logs").glob("*.log")) for l in f.read_text(errors="replace").splitlines()
                if "codecarbon WARNING" in l and "gpu" in l.lower()]
        # The benchmark loads models and warms up outside its blocks on purpose, so E2 leaves it out.
        # adopt_* stages (k = 3: copying a model in) last seconds, mostly Python start-up, and are not part of any route.
        cover = (e.groupby("stage").duration.sum() / r["wall"].set_index("stage").wall_s).drop("bench", errors="ignore").dropna()
        cover = cover[~cover.index.str.startswith("adopt_")]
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
    for label, ep in e_pred.items():
        same_e = abs(ep["merge"] / ep["joint"] - 1)
        out += [f"**E3**{'' if label == 'k = 2' else f' ({label})'} (merge vs joint per prediction within {E3_SAME:.0%}: "
                f"{same_e:.1%}) → **{'pass' if same_e <= E3_SAME else 'FAIL'}**.", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
