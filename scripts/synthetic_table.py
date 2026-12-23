"""Synthetic study: recovery table (manuscript table tab:1) and full credible intervals (appendix), from the runs.

    python scripts/synthetic_table.py --runs runs --out results/reproduced/synthetic

Datasets: nominal_clean, nominal_noise01, nominal_noise05, extra_clean, for NN and BkPB (seed 1; the replicate spread
over seeds 1-5 needs the other seeds, which are not in this release). True values from
data/dataset/synthetic/<model>_<configuration>_clean.json (the noisy datasets share the true values of their
configuration). Outputs: rows.csv (every run and quantity: median, 95 % interval, truth, covered), table_main.tex
(medians, `$^\ast$` when the truth is outside the 95 % interval, `tbd` for missing runs), table_intervals.tex
(median [2.5 %, 97.5 %]), replicates.md, SUMMARY.md.
Runs stopped at the target tolerance of the synthetic study (epsilon* = 3e-5) are read at the population recorded in
<run>/scheduler_stop.json (t_posterior), i.e. the first population with epsilon <= 3e-5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "abc" / "analysis"), str(REPO / "abc")]
import common as C  # noqa: E402

DATASETS = [("nominal_clean", "nominal"), ("nominal_noise01", "nominal"), ("nominal_noise05", "nominal"),
            ("extra_clean", "extra")]
ROWS = {"NN": [("n0b", r"$p = n_0 b$"), ("abar", r"$\bar a = a/b$"), ("D_eff", r"$D = c/n_0$"), ("a", "$a$"),
               ("b", "$b$"), ("n0", "$n_0$"), ("c", "$c$"), ("klog", r"$\klog$")],
        "BkPB": [("n0b", r"$p = n_0 b$"), ("abar", r"$\bar a = a/b$"),
                 ("D_eff", r"$D = \widetilde d\, b^{1-\alpha}/(\mu n_0)$"), ("a", "$a$"), ("b", "$b$"),
                 ("n0", "$n_0$"), ("c", r"$\widetilde d$"), ("klog", r"$\klog$"), ("alpha", r"$\alpha$"),
                 ("gamma", r"$\gamma$")]}
TBD = r"\tbd"


def find(runs: list[Path], name: str) -> Path | None:
    for r in runs:
        if (r / name / "abc.db").exists():
            return r / name
    return None


def finished(d: Path) -> bool:
    f = d / "run_metadata.json"
    return (d / "scheduler_stop.json").exists() or (f.exists() and "stop_reason" in json.loads(f.read_text()))


def posterior_population(d: Path) -> int | None:
    """Population to analyse: t_posterior of a run stopped at its target tolerance, else None (the last one)."""
    f = d / "scheduler_stop.json"
    return int(json.loads(f.read_text())["t_posterior"]) if f.exists() else None


def truth(model: str, conf: str, cfg) -> dict[str, float]:
    j = json.loads((REPO / f"data/dataset/synthetic/{model}_{conf}_clean.json").read_text())["parameters"]
    df = pd.DataFrame([j])
    df["n0b"] = df["n0"] * df["b"]
    return C.add_identified(cfg, df).iloc[0].to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recs, status = [], []
    for model in ("NN", "BkPB"):
        for ds, conf in DATASETS:
            seeds = range(1, 6) if ds == "nominal_clean" else (1,)
            for s in seeds:
                name = f"synthetic_{model}_{ds}_s{s}"
                d = find(args.runs, name)
                ok = d is not None and finished(d)
                status.append(f"{name}: {'finished' if ok else ('running' if d else 'missing')}")
                if not ok:
                    continue
                run = C.load_run(d)
                t_post = posterior_population(d)
                full, w = C.posterior(run, t_post)
                tr = truth(model, conf, run.cfg)
                for q, _ in ROWS[model]:
                    x = full[q].to_numpy(float)
                    lo, med, hi = (C.wquantile(x, w, u) for u in (0.025, 0.5, 0.975))
                    m = np.sum(w * x)
                    sd = float(np.sqrt(np.sum(w * (x - m) ** 2)))
                    recs.append({"model": model, "dataset": ds, "seed": s, "quantity": q, "median": med, "lo": lo,
                                 "hi": hi, "sd": sd, "truth": tr[q], "covered": bool(lo <= tr[q] <= hi),
                                 "rel_width": (hi - lo) / abs(tr[q]) if tr[q] else np.nan,
                                 "rel_error": (med - tr[q]) / abs(tr[q]) if tr[q] else np.nan,
                                 "t": t_post if t_post is not None else int(run.history.max_t),
                                 "eps_R": (float(json.loads((d / "scheduler_stop.json").read_text())["epsilon"])
                                           if t_post is not None else C.final_epsilon(run))})
    df = pd.DataFrame(recs)
    df.to_csv(args.out / "rows.csv", index=False)

    def cell(model: str, ds: str, q: str, full_interval: bool) -> str:
        r = df[(df.model == model) & (df.dataset == ds) & (df.seed == 1) & (df.quantity == q)] if len(df) else df
        if r.empty:
            return TBD
        r = r.iloc[0]
        med = C.fmt(r["median"]).strip("$")
        if full_interval:
            return f"${med}$ $[{C.fmt(r['lo']).strip('$')}, {C.fmt(r['hi']).strip('$')}]$"
        return f"${med}$" if r["covered"] else f"${{{med}}}^{{\\ast}}$"

    for kind, full_interval in (("main", False), ("intervals", True)):
        lines = [f"% Generated by {Path(__file__).relative_to(REPO)}; rows of the manuscript table (true values are "
                 "in the manuscript)."]
        for model in ("NN", "BkPB"):
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{'NN' if model == 'NN' else 'BkP'} model}}}}\\")
            for q, lab in ROWS[model]:
                cs = [cell(model, ds, q, full_interval) for ds, _ in DATASETS]
                lines.append(f"{lab} & [true] & {cs[0]} & {cs[1]} & {cs[2]} & [true] & {cs[3]} \\\\")
        (args.out / f"table_{kind}.tex").write_text("\n".join(lines) + "\n")

    rep = ["# Nominal noise-free data, seeds 1-5", "",
           "| model | quantity | seeds | SD of medians / mean posterior SD | all covered |", "|---|---|---|---|---|"]
    for model in ("NN", "BkPB"):
        for q, _ in ROWS[model]:
            r = df[(df.model == model) & (df.dataset == "nominal_clean") & (df.quantity == q)] if len(df) else df
            if len(r) >= 2:
                rep.append(f"| {model} | {q} | {len(r)} | {r['median'].std(ddof=1) / r['sd'].mean():.3f} | "
                           f"{bool(r.covered.all())} |")
    (args.out / "replicates.md").write_text("\n".join(rep) + "\n")
    summ = ["# Synthetic study", "", "## Runs", ""] + [f"- {s}" for s in status] + ["", "## Recovery (seed 1)", "",
            "| model | dataset | quantity | truth | median | 95 % interval | covered | rel. error | rel. width |",
            "|---|---|---|---|---|---|---|---|---|"]
    for _, r in (df[df.seed == 1].iterrows() if len(df) else []):
        summ.append(f"| {r.model} | {r.dataset} | {r.quantity} | {r.truth:.4g} | {r['median']:.4g} | "
                    f"[{r.lo:.4g}, {r.hi:.4g}] | {r.covered} | {r.rel_error:+.3f} | {r.rel_width:.3f} |")
    summ += ["", *rep]
    (args.out / "SUMMARY.md").write_text("\n".join(summ) + "\n")
    print("\n".join(summ))


if __name__ == "__main__":
    main()
