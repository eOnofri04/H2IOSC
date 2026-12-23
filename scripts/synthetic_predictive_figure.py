"""Posterior predictive bands of one model at the three noise levels (manuscript figure fig:3).

    python scripts/synthetic_predictive_figure.py --model NN --out results/reproduced/synthetic/FigSyn_predictive_NN.pdf \
        sigma0=results/reproduced/synthetic_NN_nominal_clean/figures/s1/predictive_bands.csv \
        sigma1=results/reproduced/synthetic_NN_nominal_noise01/figures/s1/predictive_bands.csv \
        sigma5=results/reproduced/synthetic_NN_nominal_noise05/figures/s1/predictive_bands.csv

Inputs are the `predictive_bands.csv` written by `abc/analysis/cli.py figures --predictive 200` (pointwise
2.5/50/97.5 % quantiles of 200 forward runs of particles resampled with their weights).
Left: data and 95 % bands against sqrt(t); right: signed relative error of the pointwise median with respect to
the data of the same calibration. Seed 1 for every noise level.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "abc" / "analysis"),
                str(Path(__file__).resolve().parents[1] / "abc")]
import common as C  # noqa: E402

LABELS = {"sigma0": r"$\sigma = 0$", "sigma1": r"$\sigma = 1\%$", "sigma5": r"$\sigma = 5\%$"}
MARKERS = {"sigma0": "o", "sigma1": "s", "sigma5": "^"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("bands", nargs="+", help="KEY=path, KEY in sigma0, sigma1, sigma5")
    a = ap.parse_args()
    C.set_style()
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE))
    for k, item in enumerate(a.bands):
        key, path = item.split("=", 1)
        df = pd.read_csv(path)
        col = C.OKABE_ITO[k]
        st = np.sqrt(np.r_[0.0, df["t"].to_numpy(float)])
        lo, hi = np.r_[0.0, df["q2.5"]], np.r_[0.0, df["q97.5"]]
        a1.fill_between(st, lo, hi, color=col, alpha=0.25, lw=0)
        a1.plot(st, np.r_[0.0, df["q50"]], color=col, lw=1.0, label=f"{LABELS[key]}: median and 95% band")
        a1.plot(np.sqrt(df["t"]), df["observed"], MARKERS[key], mfc="white", mec=col, ms=4, mew=0.9,
                label=f"{LABELS[key]}: data", zorder=3)
        a2.plot(np.sqrt(df["t"]), df["rel_q50"], "-", marker=MARKERS[key], color=col, ms=3.5, lw=0.9,
                label=LABELS[key])
    a1.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
    a1.set_ylabel(r"$Q$ (g cm$^{-2}$)")
    a1.set_xlim(left=0)
    a1.set_ylim(bottom=0)
    a1.legend(loc="lower right", fontsize="x-small", ncol=1)
    a2.axhline(0, color="k", lw=0.6)
    a2.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
    a2.set_ylabel(r"$(Q^{\mathrm{num}}_k - Q_k)/Q_k$")
    a2.set_xlim(left=0)
    a2.legend(loc="upper right", fontsize="x-small", title=f"{a.model}, pointwise median", title_fontsize="x-small")
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
