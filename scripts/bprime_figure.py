"""Calibrated absorption functions (manuscript figure fig:imbib-calibrated), with weighted posterior bands.

    python scripts/bprime_figure.py --runs runs --out results/reproduced/bprime

For brick and Ajarte (seed 1 of each calibration, NN and BkP), 200 particles are resampled with their weights (seed 0)
and two representations are drawn, as pointwise weighted median and central 95 % band:
  (A) B'(s) against the saturation s;
  (B) the effective diffusivity of the scaled equation (manuscript Eq. eq:scaled), D F'(u) = B'(b u) / n0, against
      u = s / b = theta / (n0 b), the representation identified by the data (Section 5.3).
B' formulas (manuscript Eqs. NN and BP2; code src/params.c, abc/imbibition_abc.py bkp_bprime_max):
  NN:  B'(s) = 4 c (s - a)(b - s) / (b - a)^2 on [a, b], 0 elsewhere (maximum c at (a + b)/2);
  BkP: B'(s) = d~ / (mu (b - a)^gamma) (s - a)^(gamma - alpha - 1) (s - b)(s (alpha - 2) + 2 a - alpha b) on [a, b].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "abc" / "analysis"), str(REPO / "abc")]
import common as C  # noqa: E402


def bprime(model: str, s: np.ndarray, r: dict, mu: float) -> np.ndarray:
    a, b, c = r["a"], r["b"], r["c"]
    inside = (s >= a) & (s <= b)
    out = np.zeros_like(s)
    if model == "NN":
        out[inside] = 4.0 * c * (s[inside] - a) * (b - s[inside]) / (b - a) ** 2
    else:
        al, ga = r["alpha"], r["gamma"]
        x = s[inside]
        out[inside] = (c / (mu * (b - a) ** ga) * np.power(x - a, ga - al - 1.0) * (x - b)
                       * (x * (al - 2.0) + 2.0 * a - al * b))
    return out


H03 = {"brick": "_h03"}  # the brick runs of the main text use the prescribed immersion depth h0 = 0.3 cm


def finished(d: Path) -> bool:
    f = d / "run_metadata.json"
    return f.exists() and "stop_reason" in json.loads(f.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.set_style()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    used = {}
    for j, mat in enumerate(("brick", "ajarte")):
        for model, ls in (("NN", "-"), ("BkPB", "--")):
            run_name = f"{mat}_{model}{H03.get(mat, '')}_vap_s1"
            d = next((r / run_name for r in args.runs if finished(r / run_name)), None)
            if d is None:
                continue
            run = C.load_run(d)
            full, w = C.posterior(run)
            mu = C.liquid_viscosity(run.cfg)
            idx = np.random.default_rng(0).choice(len(full), size=args.n, replace=True, p=w)
            s = np.linspace(0.0, 1.0, 801)
            u = np.linspace(0.0, 1.0, 801)
            A = np.array([bprime(run.cfg.model if model == "NN" else "BkP", s, full.iloc[i], mu) for i in idx])
            B = np.array([bprime(run.cfg.model if model == "NN" else "BkP", full.iloc[i]["b"] * u, full.iloc[i], mu)
                          / full.iloc[i]["n0"] for i in idx])
            lab = "NN" if model == "NN" else "BkP"
            for ax, x, Y in ((axes[0, j], s, A), (axes[1, j], u, B)):
                lo, med, hi = np.quantile(Y, [0.025, 0.5, 0.975], axis=0)
                line, = ax.plot(x, med, ls, label=f"{lab} (median)")
                ax.fill_between(x, lo, hi, alpha=0.25, color=line.get_color(), lw=0, label=f"{lab} (95% band)")
            used[f"{mat}_{model}"] = {"run": str(d), "db_sha256": C.file_sha256(d / "abc.db"), "particles": args.n}
        axes[0, j].set_title({"brick": "Common brick", "ajarte": "Ajarte"}[mat])
        axes[0, j].set_xlabel(r"saturation $s$")
        axes[0, j].set_ylabel(r"$B'(s)$ [cm$^2$/s]")
        axes[1, j].set_xlabel(r"$u = \theta/(n_0 b)$")
        axes[1, j].set_ylabel(r"$D\,F'(u) = B'(b u)/n_0$ [cm$^2$/s]")
        for ax in axes[:, j]:
            if ax.lines:
                ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "bprime_calibrated.pdf")
    C.write_json(args.out / "bprime_calibrated.pdf.json", {"inputs": used, **C.provenance()})
    print(json.dumps(used, indent=1))


if __name__ == "__main__":
    main()
