"""Appendix figure: the p - k_log trade-off of the synthetic nominal configuration at the three noise levels.

    python scripts/tradeoff_figure.py --clean runs --noisy runs --out results/reproduced/synthetic/FigSyn_tradeoff.pdf

One panel per model (NN, BkP): particles resampled with their weights (seed 1, posterior population: t_posterior for the
runs stopped at the target tolerance, the last population otherwise) in the (p, k_log) plane (linear p axis), for
sigma = 0, 1 % and 5 %; the true values are marked by a star, and the weak-exchange cut p < 0.26 of Section 3 by a
dotted line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "abc" / "analysis"), str(REPO / "abc")]
import common as C  # noqa: E402

TRUE_P, TRUE_K = 0.270845, -2.0
LEVELS = [("clean", r"$\sigma = 0$", C.OKABE_ITO[0]), ("noise01", r"$\sigma = 1\%$", C.OKABE_ITO[1]),
          ("noise05", r"$\sigma = 5\%$", C.OKABE_ITO[2])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--noisy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    C.set_style()
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(a.seed)
    fig, axes = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE), sharey=True)
    for ax, (model, title) in zip(axes, [("NN", "NN"), ("BkPB", "BkP")]):
        for lev, lab, col in LEVELS:
            base = a.clean if lev == "clean" else a.noisy
            run = C.load_run(base / f"synthetic_{model}_nominal_{lev}_s1")
            df, w = C.posterior(run)
            full = C.add_identified(run.cfg, df)
            w = np.asarray(w) / np.sum(w)
            idx = rng.choice(len(w), size=1500, p=w)
            ax.scatter(full["n0b"].to_numpy()[idx], full["klog"].to_numpy()[idx], s=2.5, alpha=0.35, color=col,
                       linewidths=0, rasterized=True, label=lab)
            print(model, lev, "p median %.4f" % C.wquantile(full["n0b"].to_numpy(), w, 0.5),
                  "klog median %.2f" % C.wquantile(full["klog"].to_numpy(), w, 0.5))
        ax.axvline(0.26, color=C.GREY, ls=":", lw=0.7)
        ax.plot([TRUE_P], [TRUE_K], marker="*", ms=9, color="k", mfc="gold", mew=0.6, zorder=5, label="true value")
        ax.set_xlabel("capillary water content $p = n_0 b$")
        ax.set_title(title)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=l) for _, l, c in LEVELS]
        handles.append(Line2D([], [], ls="", marker="*", ms=8, color="k", mfc="gold", mew=0.6, label="true value"))
        ax.legend(handles=handles, loc="lower right", handletextpad=0.3)
    axes[0].set_ylabel(r"$k_{\log}$")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
