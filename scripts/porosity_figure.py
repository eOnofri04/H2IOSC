"""Porosity and capillary saturation (manuscript Section 5.3, figure fig:porosity).

    python scripts/porosity_figure.py --runs runs --out results/reproduced/porosity/FigPorosity.pdf

For brick and Ajarte (seed 1, final population, NN and BkP): weighted posterior particles in the (b, n0) plane, which lie
along the curve n0 = p / b; the range of porosities consistent with the 95 % interval of p (pooled over NN and BkP)
for b in [0.51, 1], capped by the porosity range of the prior (shaded band on the n0 axis); the measured open porosity
(dashed) and its intersection with the curves at b = p_med / n0_exp (markers).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "abc" / "analysis"), str(REPO / "abc")]
import common as C  # noqa: E402

CASES = [("brick", "Common brick", 0.2851, (0.20, 0.40)), ("ajarte", "Ajarte", 0.235, (0.15, 0.35))]
MODELS = [("NN", "NN_vap", C.OKABE_ITO[0]), ("BkP", "BkPB_vap", C.OKABE_ITO[1])]
B_MIN = 0.51

H03 = {"brick": "_h03"}  # the brick runs of the main text use the prescribed immersion depth h0 = 0.3 cm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    C.set_style()
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(a.seed)
    fig, axes = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE))
    rows = []
    for ax, (mat, title, n0exp, (nlo, nhi)) in zip(axes, CASES):
        plo, phi = [], []
        for label, suffix, col in MODELS:
            run = C.load_run(a.runs / f"{mat}_{suffix.replace('_vap', H03.get(mat, '') + '_vap')}_s1")
            df, w = C.posterior(run)
            full = C.add_identified(run.cfg, df)
            w = np.asarray(w) / np.sum(w)
            p, b = full["n0b"].to_numpy(), full["b"].to_numpy()
            n0 = p / b
            idx = rng.choice(len(w), size=1500, p=w)
            ax.scatter(b[idx], n0[idx], s=2, alpha=0.25, color=col, linewidths=0, rasterized=True)
            pm, pl, ph = (C.wquantile(p, w, q) for q in (0.5, 0.025, 0.975))
            plo.append(pl); phi.append(ph)
            bb = np.linspace(B_MIN, 1.0, 200)
            ax.plot(bb, pm / bb, color=col, lw=0.9, label=f"{label}: $n_0 = p/b$, $p = {pm:.3f}$")
            bstar = pm / n0exp
            ax.plot([bstar], [n0exp], marker="o", ms=4, mfc="white", mec=col, mew=1.0, zorder=5)
            rows.append((mat, label, pm, pl, ph, bstar))
        lo, hi = min(plo), min(max(phi) / B_MIN, nhi)
        ax.axhspan(lo, hi, color=C.LIGHT_GREY, alpha=0.5, lw=0, zorder=0, label="$n_0$ consistent with $p$")
        ax.axhline(n0exp, color="k", ls="--", lw=0.7, label=f"measured $n_0^{{\\mathrm{{exp}}}} = {n0exp:g}$")
        ax.set_xlim(B_MIN, 1.0); ax.set_ylim(nlo, nhi + 0.01)
        ax.set_xlabel("capillary saturation $b$"); ax.set_ylabel("porosity $n_0$")
        ax.set_title(title)
        ax.legend(loc="lower left", handlelength=1.6)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    for r in rows:
        print("%-6s %-3s p=%.4f (%.4f, %.4f)  b*=p/n0exp=%.3f" % r)
    print("written", a.out)


if __name__ == "__main__":
    main()
