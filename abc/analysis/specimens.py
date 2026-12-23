"""Subcommand `specimens`: individual specimen curves (brick 3, Ajarte 30) and between-specimen variability."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis import common as C


def _stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in ("t_s", "mean", "sd")]
    X = df[cols].to_numpy(float)
    mean, sd = X.mean(axis=1), X.std(axis=1, ddof=1)
    out = pd.DataFrame({"t_s": df.t_s, "n_specimens": len(cols), "mean": mean, "sd": sd,
                        "cv": np.divide(sd, mean, out=np.full_like(sd, np.nan), where=mean > 0),
                        "min": X.min(axis=1), "max": X.max(axis=1)})
    out["range_over_mean"] = np.divide(out["max"] - out["min"], mean, out=np.full_like(sd, np.nan), where=mean > 0)
    # consistency with the stored mean/sd columns of the CSV
    out["mean_file_abs_diff"] = np.abs(mean - df["mean"].to_numpy(float))
    out["sd_file_abs_diff"] = np.abs(sd - df["sd"].to_numpy(float))
    return out


def run_specimens(args: Any) -> None:
    import matplotlib.pyplot as plt

    C.set_style()
    files = {"brick": args.brick or C.SPECIMEN_FILES["brick"], "ajarte": args.ajarte or C.SPECIMEN_FILES["ajarte"]}
    eps = C.parse_assignments(args.epsilon) if args.epsilon else {}
    ctx = C.Context(args.out, "specimens",
                    {m: {"file": str(p), "sha256": C.file_sha256(Path(p))} for m, p in files.items()}, {},
                    {"epsilon": eps, "sd": "sample SD (ddof = 1)"})
    titles = {"brick": "Common brick (3 specimens)", "ajarte": "Ajarte (30 specimens)"}
    fig, axes = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE), layout="constrained")
    tables, summary = {}, {}
    for ax, (mat, path) in zip(axes, files.items()):
        df = pd.read_csv(path, comment="#")
        st = _stats(df)
        tables[mat] = st
        ctx.table(st, f"cv_{mat}")
        t = np.sqrt(df.t_s.to_numpy(float))
        cols = [c for c in df.columns if c not in ("t_s", "mean", "sd")]
        for k, c in enumerate(cols):
            ax.plot(t, df[c], color=C.GREY, lw=0.45, alpha=0.7, label="specimens" if k == 0 else None)
        ax.fill_between(t, st["mean"] - st["sd"], st["mean"] + st["sd"], color=C.OKABE_ITO[0], alpha=0.2, lw=0,
                        label=r"mean $\pm$ 1 SD")
        ax.plot(t, st["mean"], color=C.OKABE_ITO[0], lw=1.1, marker="o", ms=2.5, label="mean")
        ax.set_title(titles[mat], loc="left")
        ax.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
        ax.set_ylabel(r"$Q$ (g cm$^{-2}$)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc="lower right")
        pos = st[st.t_s > 0]
        summary[mat] = {"n_specimens": int(st.n_specimens.iloc[0]), "cv_first": float(pos.cv.iloc[0]),
                        "cv_last": float(pos.cv.iloc[-1]), "cv_rms": float(np.sqrt(np.mean(pos.cv ** 2))),
                        "max_mean_diff_vs_file": float(st.mean_file_abs_diff.max()),
                        "max_sd_diff_vs_file": float(st.sd_file_abs_diff.max())}
        if mat in eps:
            summary[mat]["epsilon"] = eps[mat]
            summary[mat]["sqrt_epsilon"] = math.sqrt(eps[mat])
            summary[mat]["cv_rms_over_sqrt_epsilon"] = summary[mat]["cv_rms"] / math.sqrt(eps[mat])
    ctx.figure(fig, "specimens")
    # LaTeX: CV per time for both materials side by side (times differ, so two blocks)
    rows = []
    for mat, st in tables.items():
        for r in st[st.t_s > 0].itertuples():
            rows.append([titles[mat].split(" (")[0], f"${r.t_s:g}$", C.fmt(r.mean), C.fmt(r.sd), f"${100 * r.cv:.1f}$"])
    tex = C.booktabs(rows, ["Material", r"$t$ (s)", r"mean $Q$ (g\,cm$^{-2}$)", "SD", r"CV (\%)"], align="lrrrr")
    tex = "% Between-specimen variability; SD with ddof = 1; RMS CV: " + "; ".join(
        f"{m} {100 * s['cv_rms']:.1f}%" for m, s in summary.items()) + "\n" + tex
    long = pd.concat([st.assign(material=m) for m, st in tables.items()], ignore_index=True)
    ctx.table(long, "cv_table", tex)
    ctx.json(summary, "summary")
    ctx.finish()
    print("[specimens]", summary)
