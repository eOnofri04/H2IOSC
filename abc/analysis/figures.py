"""Subcommand `figures`: posterior figures and tables from one or more driver run directories."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from analysis import common as C
from analysis.common import ia

REPLICATE_SUFFIX = re.compile(r"[_-](seed|rep|r|replicate)\d+$")


# --------------------------------------------------------------------------------------
# Axis limits and prior bounds
# --------------------------------------------------------------------------------------


def _limits(xs: Sequence[np.ndarray], ws: Sequence[np.ndarray], bounds: tuple[float, float],
            mode: str) -> tuple[float, float]:
    lo, hi = bounds
    span = hi - lo
    if mode == "prior":
        return lo - 0.02 * span, hi + 0.02 * span
    qlo = min(C.wquantile(x, w, 0.001) for x, w in zip(xs, ws))
    qhi = max(C.wquantile(x, w, 0.999) for x, w in zip(xs, ws))
    pad = 0.15 * max(qhi - qlo, 1e-3 * span)
    return max(qlo - pad, lo - 0.04 * span), min(qhi + pad, hi + 0.04 * span)


def _mark_bounds(ax: Any, bounds: tuple[float, float], axis: str) -> None:
    lo, hi = bounds
    lim = ax.get_xlim() if axis == "x" else ax.get_ylim()
    span_fn = ax.axvspan if axis == "x" else ax.axhspan
    line_fn = ax.axvline if axis == "x" else ax.axhline
    for b, outside in ((lo, (lim[0], lo)), (hi, (hi, lim[1]))):
        if lim[0] <= b <= lim[1]:
            line_fn(b, color=C.GREY, lw=0.6, ls=(0, (3, 2)), zorder=0.5)
            if outside[1] > outside[0]:
                span_fn(*outside, color=C.LIGHT_GREY, alpha=0.5, lw=0, zorder=0.1)


def _truth_coords(run: C.Run, coords: C.Coords) -> dict[str, float]:
    """True values (synthetic data) in analysis coordinates."""
    if not run.truth:
        return {}
    out = {}
    for name, s in zip(coords.names, coords.sampled):
        base = s[6:] if s.startswith("log10_") else s
        val = run.truth.get(s, run.truth.get(base))
        if val is None:
            continue
        if s.startswith("log10_") and s not in run.truth:
            val = np.log10(val)
        out[name] = float(np.log(val) if s in coords.log else val)
    return out


# --------------------------------------------------------------------------------------
# (a) Pair plot
# --------------------------------------------------------------------------------------


def fig_pairs(datasets: Sequence[tuple[str, np.ndarray, np.ndarray]], coords: C.Coords, model: str,
              truth: dict[str, float], limits_mode: str, max_points: int = 1000, seed: int = 0) -> Any:
    """Weighted pair plot: KDE marginals, weighted scatter + 50/95% HPD contours (lower), weighted Pearson r (upper).

    With several datasets (replicates or models) only marginals and contours are drawn, one colour per dataset.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from scipy.stats import gaussian_kde

    d = len(coords.names)
    fig, axes = plt.subplots(d, d, figsize=(C.DOUBLE, C.DOUBLE * (0.95 if d > 3 else 0.6)))
    axes = np.atleast_2d(axes)
    xs = [[X[:, j] for _, X, _ in datasets] for j in range(d)]
    ws = [w for _, _, w in datasets]
    lims = [_limits(xs[j], ws, coords.bounds[j], limits_mode) for j in range(d)]
    single = len(datasets) == 1
    rng = np.random.default_rng(seed)
    cmap = plt.get_cmap("RdBu_r")
    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if j > i:  # upper triangle: weighted Pearson correlation(s)
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                rs = [ia.cov_to_corr(ia.weighted_cov(X[:, [j, i]], w))[0, 1] for _, X, w in datasets]
                if single:
                    ax.add_patch(plt.Rectangle((0.08, 0.08), 0.84, 0.84, transform=ax.transAxes,
                                               color=cmap(0.5 + 0.5 * rs[0]), alpha=0.55, lw=0))
                for k, r in enumerate(rs):
                    ypos = 0.5 + 0.16 * ((len(rs) - 1) / 2 - k)
                    ax.text(0.5, ypos, f"{r:+.2f}", ha="center", va="center", transform=ax.transAxes,
                            fontsize=7 if single else 6, color="black" if single else C.OKABE_ITO[k % 8])
                continue
            ax.set_xlim(*lims[j])
            if i == j:
                grid = np.linspace(*lims[j], 300)
                for k, (lab, X, w) in enumerate(datasets):
                    dens = C.wkde(X[:, j], w, grid, coords.bounds[j])
                    col = C.OKABE_ITO[k % len(C.OKABE_ITO)]
                    ax.plot(grid, dens, color=col, lw=0.9, label=lab)
                    if single:
                        ax.fill_between(grid, dens, color=col, alpha=0.18, lw=0)
                ax.set_ylim(bottom=0)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                if coords.names[j] in truth:
                    ax.axvline(truth[coords.names[j]], color="black", lw=0.8, ls="--")
                _mark_bounds(ax, coords.bounds[j], "x")
            else:
                ax.set_ylim(*lims[i])
                for k, (lab, X, w) in enumerate(datasets):
                    col = C.OKABE_ITO[k % len(C.OKABE_ITO)]
                    pts = X[:, [j, i]].T
                    if single:
                        n = len(w)
                        idx = np.arange(n) if n <= max_points else rng.choice(n, max_points, replace=False)
                        rgba = np.tile(to_rgba(col), (len(idx), 1))
                        rgba[:, 3] = 0.15 + 0.75 * w[idx] / w.max()
                        ax.scatter(pts[0, idx], pts[1, idx], s=1.2, c=rgba, lw=0, rasterized=True)
                    try:
                        kde = gaussian_kde(pts, weights=w)
                        gx, gy = np.meshgrid(np.linspace(*lims[j], 70), np.linspace(*lims[i], 70))
                        z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
                        levels = sorted(set(C.hpd_levels(kde, pts, w, [0.95, 0.5])))
                        if len(levels) == 2 and levels[0] < levels[1]:
                            ax.contour(gx, gy, z, levels=levels, colors=[col], linewidths=[0.5, 0.9])
                    except (np.linalg.LinAlgError, ValueError):
                        pass
                if coords.names[j] in truth and coords.names[i] in truth:
                    ax.plot(truth[coords.names[j]], truth[coords.names[i]], marker="*", ms=6, color="black",
                            mec="white", mew=0.4, zorder=5)
                _mark_bounds(ax, coords.bounds[j], "x")
                _mark_bounds(ax, coords.bounds[i], "y")
            if i == d - 1:
                ax.set_xlabel(C.label(coords.names[j], model))
                if d > 5:
                    ax.tick_params(axis="x", labelrotation=40)
            else:
                ax.set_xticklabels([])
            if i != j:
                if j == 0:
                    ax.set_ylabel(C.label(coords.names[i], model))
                else:
                    ax.set_yticklabels([])
            ax.tick_params(labelsize=6)
            ax.locator_params(nbins=3)
    if not single:
        axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 1.45), ncol=min(len(datasets), 4))
    fig.align_labels()
    fig.subplots_adjust(hspace=0.12, wspace=0.12)
    return fig


# --------------------------------------------------------------------------------------
# (b) Evolution of marginals, and of the prior-scaled PCA spectrum
# --------------------------------------------------------------------------------------


def fig_evolution(run: C.Run, coords: C.Coords, truth: dict[str, float]) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    d = len(coords.names)
    ncol = 4 if d > 6 else 3
    nrow = int(np.ceil(d / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(C.DOUBLE, 1.5 * nrow + 0.2), squeeze=False, layout="constrained")
    tmax = run.history.max_t
    cmap = plt.get_cmap("Blues")
    norm = Normalize(0, max(tmax, 1))
    pops = [(t, *C.posterior(run, t)) for t in range(tmax + 1)]
    for j in range(d):
        ax = axes.flat[j]
        lo, hi = coords.bounds[j]
        grid = np.linspace(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo), 400)
        for t, full, w in pops:
            x = coords.to(full)[:, j]
            ax.plot(grid, C.wkde(x, w, grid, coords.bounds[j]), color=cmap(0.25 + 0.75 * norm(t)), lw=0.7 if t < tmax else 1.1)
        if coords.names[j] in truth:
            ax.axvline(truth[coords.names[j]], color="black", lw=0.8, ls="--")
        ax.set_xlabel(C.label(coords.names[j], run.model))
        ax.set_yticks([])
        ax.set_ylim(bottom=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(grid[0], grid[-1])
    for ax in list(axes.flat)[d:]:
        ax.set_visible(False)
    sm = ScalarMappable(norm=Normalize(0, tmax), cmap=plt.matplotlib.colors.ListedColormap(
        cmap(np.linspace(0.25, 1, 256))))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01, aspect=30)
    cb.set_label("population $r$")
    return fig


def pca_evolution(run: C.Run, coords: C.Coords) -> pd.DataFrame:
    rows = []
    for t in range(run.history.max_t + 1):
        full, w = C.posterior(run, t)
        _, vals, _ = C.pca_prior_scaled(coords.to(full), w, coords)
        rows.append({"t": t, **{f"PC{i + 1}": v for i, v in enumerate(vals)}})
    return pd.DataFrame(rows)


def fig_pca_evolution(df: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(C.SINGLE, 0.62 * C.SINGLE))
    cols = [c for c in df.columns if c.startswith("PC")]
    cmap = plt.get_cmap("Blues")
    for k, c in enumerate(cols):
        ax.semilogy(df.t, df[c], color=cmap(0.35 + 0.65 * k / max(len(cols) - 1, 1)), marker="o", ms=2, lw=0.8,
                    label=c)
    ax.axhline(1.0, color=C.GREY, lw=0.6, ls="--")
    ax.set_xlabel("population $r$")
    ax.set_ylabel("posterior/prior variance ratio")
    ax.legend(ncol=min(len(cols), 4), loc="lower left")
    return fig


# --------------------------------------------------------------------------------------
# (c) PCA bar charts with prior-SD scaling and signed loadings
# --------------------------------------------------------------------------------------


def fig_pca(vals: np.ndarray, vecs: np.ndarray, coords: C.Coords, model: str) -> Any:
    import matplotlib.pyplot as plt

    d = len(vals)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE),
                                 gridspec_kw={"width_ratios": [1, 1.35]})
    pcs = [f"PC{i + 1}" for i in range(d)]
    a1.bar(pcs, vals, color=C.OKABE_ITO[0], width=0.6)
    a1.set_yscale("log")
    a1.axhline(1.0, color=C.GREY, lw=0.6, ls="--")
    a1.text(d - 0.5, 1.0, "prior", ha="right", va="bottom", fontsize=6, color=C.GREY)
    a1.set_ylabel(r"$\lambda_i$ (posterior/prior variance)")
    for k, v in enumerate(vals):
        a1.text(k, v, f"{v:.1e}", ha="center", va="bottom", fontsize=5.5)
    lim = 1.0
    im = a2.imshow(vecs.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    a2.set_yticks(range(d), pcs)
    a2.set_xticks(range(d), [C.label(n, model) for n in coords.names])
    for i in range(d):
        for j in range(d):
            v = vecs[j, i]
            a2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")
    a2.spines[:].set_visible(False)
    a2.tick_params(length=0)
    cb = fig.colorbar(im, ax=a2, fraction=0.04, pad=0.02)
    cb.set_label("signed loading")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# (d) Posterior predictive (parameter-induced) bands
# --------------------------------------------------------------------------------------


def predictive_runs(run: C.Run, full: pd.DataFrame, w: np.ndarray, n: int, seed: int, processes: int,
                    scratch: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """n particles resampled with their weights (seeded) -> forward runs through the driver; returns (Q0, Q)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(full), size=n, replace=True, p=w)
    sampled = full[run.cfg.sampled_names]
    values = [ia.solver_values(run.cfg, sampled.iloc[i].to_dict()) for i in idx]
    res = ia.forward_many(run.cfg, values, processes, scratch)
    ok = np.array([r.ok for r in res])
    if not ok.any():
        raise RuntimeError(f"all {n} predictive runs failed, e.g. {res[0].error}")
    Q = np.vstack([r.q for r in res])[ok]
    Q0 = np.array([r.q0 for r in res])[ok]
    info = {"source": "local forward runs", "n_resampled": n, "seed": seed, "failures": int((~ok).sum()),
            "particle_indices": idx.tolist()}
    return Q0, Q, info


def predictive_from_post(run: C.Run) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]] | None:
    path = run.run_dir / "post" / "predictive_runs.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    Q = df[[c for c in df.columns if c.startswith("t=")]].to_numpy(float)
    return None, Q, {"source": str(path), "sha256": C.file_sha256(path),
                     "note": "computed by `imbibition_abc.py post` with its own seed (default 12345)"}


def load_specimens(material: str | None, path: Path | None = None) -> pd.DataFrame | None:
    path = path or C.SPECIMEN_FILES.get(material or "")
    if path is None or not Path(path).exists():
        return None
    return pd.read_csv(path, comment="#")


def fig_predictive(run: C.Run, Q0: np.ndarray | None, Q: np.ndarray, eps: float,
                   specimens: pd.DataFrame | None) -> tuple[Any, pd.DataFrame]:
    import matplotlib.pyplot as plt

    t, q_obs = ia.observed_times(run.cfg), ia.observed_values(run.cfg)
    q_lo, q_med, q_hi = (np.quantile(Q, p, axis=0) for p in (0.025, 0.5, 0.975))
    bands = pd.DataFrame({"t": t, "observed": q_obs, "q2.5": q_lo, "q50": q_med, "q97.5": q_hi,
                          "rel_q2.5": np.quantile((Q - q_obs) / q_obs, 0.025, axis=0),
                          "rel_q50": np.quantile((Q - q_obs) / q_obs, 0.5, axis=0),
                          "rel_q97.5": np.quantile((Q - q_obs) / q_obs, 0.975, axis=0)})
    tt = np.r_[0.0, t]
    q0_med = float(np.median(Q0)) if Q0 is not None and len(Q0) else np.nan

    def with0(v: np.ndarray, v0: float) -> np.ndarray:
        return np.r_[v0, v]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.36 * C.DOUBLE))
    st = None
    if specimens is not None:
        st = specimens["t_s"].to_numpy(float)
        cols = [c for c in specimens.columns if c not in ("t_s", "mean", "sd")]
        for k, c in enumerate(cols):
            a1.plot(np.sqrt(st), specimens[c], color=C.GREY, lw=0.4, alpha=0.6,
                    label="specimens" if k == 0 else None, zorder=1)
        m, s = specimens["mean"].to_numpy(float), specimens["sd"].to_numpy(float)
        a1.fill_between(np.sqrt(st), m - s, m + s, color=C.LIGHT_GREY, alpha=0.7, lw=0, zorder=0,
                        label=r"specimen mean $\pm$ 1 SD")
        cv = np.divide(s, m, out=np.full_like(s, np.nan), where=m > 0)
        sel = st > 0
        a2.fill_between(np.sqrt(st[sel]), -cv[sel], cv[sel], color=C.LIGHT_GREY, alpha=0.7, lw=0,
                        label=r"$\pm$ between-specimen CV")
    lo0 = q0_med if np.isfinite(q0_med) else np.nan
    a1.fill_between(np.sqrt(tt), with0(q_lo, lo0), with0(q_hi, lo0), color=C.OKABE_ITO[0], alpha=0.3, lw=0,
                    label="95% band (ABC)", zorder=2)
    a1.plot(np.sqrt(tt), with0(q_med, lo0), color=C.OKABE_ITO[0], lw=1.0, label="median (ABC)", zorder=3)
    a1.plot(np.sqrt(t), q_obs, "o", color="black", ms=2.8, mfc="white", mew=0.7, label="observed (mean)",
            zorder=4)
    a1.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
    a1.set_ylabel(r"$Q$ (g cm$^{-2}$)")
    a1.set_xlim(left=0)
    a1.set_ylim(bottom=0)
    a1.legend(loc="lower right")
    rel = (Q - q_obs) / q_obs
    a2.fill_between(np.sqrt(t), np.quantile(rel, 0.025, axis=0), np.quantile(rel, 0.975, axis=0),
                    color=C.OKABE_ITO[0], alpha=0.3, lw=0, label="95% band (ABC)")
    a2.plot(np.sqrt(t), np.median(rel, axis=0), color=C.OKABE_ITO[0], marker="o", ms=2, lw=0.9,
            label="median (ABC)")
    a2.axhline(0, color="black", lw=0.5)
    if np.isfinite(eps):
        for sgn in (-1, 1):
            a2.axhline(sgn * np.sqrt(eps), color=C.OKABE_ITO[1], lw=0.7, ls="--",
                       label=r"$\pm\sqrt{\epsilon_R}$" if sgn > 0 else None)
    ymax = max(np.max(np.abs(np.quantile(rel, [0.025, 0.975], axis=0))), np.sqrt(eps) if np.isfinite(eps) else 0)
    a2.set_ylim(-3 * ymax, 3 * ymax)
    a2.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
    a2.set_ylabel(r"$(Q^{\mathrm{num}}_k - Q_k)/Q_k$")
    a2.set_xlim(left=0)
    a2.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    return fig, bands


# --------------------------------------------------------------------------------------
# (e) n0-b ridge
# --------------------------------------------------------------------------------------


def fig_ridge(items: Sequence[tuple[str, pd.DataFrame, np.ndarray]], porosity: float | None,
              bounds: tuple[tuple[float, float], tuple[float, float]], seed: int = 0) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    (blo, bhi), (nlo, nhi) = bounds
    fig, ax = plt.subplots(figsize=(C.SINGLE, 0.8 * C.SINGLE))
    rng = np.random.default_rng(seed)
    bb = np.linspace(blo, bhi, 200)
    for k, (lab, full, w) in enumerate(items):
        col = C.OKABE_ITO[k % len(C.OKABE_ITO)]
        n = len(w)
        idx = np.arange(n) if n <= 1500 else rng.choice(n, 1500, replace=False)
        rgba = np.tile(to_rgba(col), (len(idx), 1))
        rgba[:, 3] = 0.15 + 0.75 * w[idx] / w.max()
        ax.scatter(full["b"].to_numpy()[idx], full["n0"].to_numpy()[idx], s=3, c=rgba, lw=0, rasterized=True, zorder=3)
        prod = full["n0b"].to_numpy()
        for q, ls in ((0.5, "-"), (0.025, ":"), (0.975, ":")):
            c = C.wquantile(prod, w, q)
            ax.plot(bb, c / bb, color=col, lw=0.5, ls="--" if q == 0.5 else ls, zorder=2,
                    label=f"{lab}: $n_0 b$ = {c:.3f}" if q == 0.5 else None)
    for c in np.arange(0.05, 0.5, 0.05):
        ax.plot(bb, c / bb, color=C.LIGHT_GREY, lw=0.4, zorder=0)
    if porosity is not None:
        ax.axhline(porosity, color="black", lw=0.7, ls="--")
        ax.text(blo + 0.01 * (bhi - blo), porosity, rf"measured $n_0$ = {porosity:g}", va="bottom", fontsize=6)
    ax.set_xlim(blo, bhi)
    ax.set_ylim(nlo, nhi)
    ax.set_xlabel("$b$")
    ax.set_ylabel("$n_0$")
    ax.legend(loc="upper right", fontsize=6)
    return fig


# --------------------------------------------------------------------------------------
# (f) ABC diagnostics
# --------------------------------------------------------------------------------------


def fig_diagnostics(runs: Sequence[C.Run]) -> tuple[Any, pd.DataFrame]:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(C.DOUBLE, 0.62 * C.DOUBLE))
    rows = []
    for k, run in enumerate(runs):
        pops = ia.population_table(run.history)
        pops = pops[pops.t >= 0]
        col = C.OKABE_ITO[k % len(C.OKABE_ITO)]
        total = int(pops["samples"].sum())
        lab = f"{run.label} ({total:,} runs)"
        eps = pops["epsilon"].replace(np.inf, np.nan)
        axes[0, 0].semilogy(pops.t, eps, marker="o", ms=2, color=col, label=lab)
        axes[0, 1].plot(pops.t, pops.ess, marker="o", ms=2, color=col)
        axes[1, 0].semilogy(pops.t, pops.acceptance_rate, marker="o", ms=2, color=col)
        axes[1, 1].semilogy(pops.t, pops["samples"].cumsum(), marker="o", ms=2, color=col)
        rows += [{"run": run.label, "t": int(r.t), "epsilon": r.epsilon, "ess": r.ess, "samples": int(r.samples),
                  "acceptance_rate": r.acceptance_rate, "cumulative_samples": int(c), "duration_s": r.duration_s}
                 for r, c in zip(pops.itertuples(), pops["samples"].cumsum())]
    for ax, yl in zip(axes.flat, [r"tolerance $\epsilon_r$", "ESS", "acceptance rate",
                                  "cumulative forward runs"]):
        ax.set_ylabel(yl)
        ax.set_xlabel("population $r$")
    fig.tight_layout(rect=(0, 0.06 + 0.025 * ((len(runs) - 1) // 3), 1, 1))
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=min(len(runs), 3), fontsize=6.5)
    return fig, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def _prior_text(run: C.Run, name: str) -> str:
    for p in run.cfg.priors:
        if p.name == name or p.sampled_name == name:
            kind = r"\mathcal{U}" if p.kind == "uniform" else r"\log\mathcal{U}"
            return f"${kind}({C.fmt_g(p.low)}, {C.fmt_g(p.high)})$"
    return "--"


def table_summary(run: C.Run, full: pd.DataFrame, w: np.ndarray) -> tuple[pd.DataFrame, str]:
    df = ia.summary_table(full, w, run.cfg)
    df["eti_width"] = df["q97.5"] - df["q2.5"]
    shown = [p.name for p in run.cfg.priors] + [d.name for d in run.cfg.derived] + \
            [q for q in C.IDENTIFIED if q in df.parameter.values and q != "log10_D_eff"]
    rows = []
    for name in shown:
        r = df[df.parameter == name].iloc[0]
        med = C.fmt(r["median"])
        if bool(r.near_bound):
            med = med[:-1] + r"{}^\dagger$"
        rows.append([C.label(name, run.model), _prior_text(run, name), med,
                     f"({C.fmt(r['q2.5']).strip('$')}, {C.fmt(r['q97.5']).strip('$')})".join(["$", "$"])])
    tex = C.booktabs(rows, ["Parameter", "Prior", "Median", r"95\% CI"], align="llrr")
    tex += "% Weighted median and equal-tailed 95% credible interval of the final population; " \
           "dagger: interval within 2% of a prior bound.\n"
    return df, tex


def table_corr(names: Sequence[str], mat: pd.DataFrame, model: str) -> str:
    rows = []
    for i, a in enumerate(names):
        rows.append([C.label(a, model)] + [f"${mat.loc[a, b]:+.2f}$" if j < i else ("1" if j == i else "")
                                           for j, b in enumerate(names)])
    return C.booktabs(rows, [""] + [C.label(n, model) for n in names], align="l" + "r" * len(names))


def table_pca(vals: np.ndarray, vecs: np.ndarray, coords: C.Coords, model: str) -> tuple[pd.DataFrame, str]:
    d = len(vals)
    df = pd.DataFrame(vecs.T, columns=list(coords.names))
    df.insert(0, "eigenvalue_post_over_prior", vals)
    df.insert(0, "component", [f"PC{i + 1}" for i in range(d)])
    rows = [[f"PC{i + 1}", C.fmt(vals[i])] + [f"${vecs[j, i]:+.2f}$" for j in range(d)] for i in range(d)]
    tex = C.booktabs(rows, ["", r"$\lambda_i$"] + [C.label(n, model) for n in coords.names],
                     align="lr" + "r" * d)
    tex += "% Prior-SD-scaled weighted PCA: eigenvalues are posterior/prior variance ratios; " \
           "signed eigenvectors (largest loading positive).\n"
    return df, tex


def settings_frame(run: C.Run) -> pd.DataFrame:
    pops = ia.population_table(run.history)
    return ia.settings_table(run.cfg, run.history, pops, run.meta)


def settings_latex(frames: dict[str, pd.DataFrame]) -> str:
    labels = list(frames)
    settings = list(frames[labels[0]].setting)
    rows = []
    for s in settings:
        if s in ("priors", "derived", "fixed", "status", "distance"):
            continue
        vals = []
        for lab in labels:
            f = frames[lab]
            v = f.loc[f.setting == s, "value"]
            vals.append(C.latex_escape(v.iloc[0]) if len(v) else "--")
        rows.append([C.latex_escape(s)] + vals)
    return C.booktabs(rows, ["Setting"] + [C.latex_escape(l) for l in labels], align="l" + "c" * len(labels))


def table_posterior_all(items: Sequence[tuple[C.Run, pd.DataFrame]]) -> tuple[pd.DataFrame, str]:
    names: list[str] = []
    for run, df in items:
        for n in df.parameter:
            if n not in names and not n.startswith("log10_"):
                names.append(n)
    data, rows = {}, []
    for n in names:
        row = [C.label(n, items[0][0].model if all(r.model == items[0][0].model for r, _ in items) else "NN")]
        for run, df in items:
            r = df[df.parameter == n]
            if len(r):
                r = r.iloc[0]
                data[(n, run.label)] = f"{r['median']:.4g} ({r['q2.5']:.4g}, {r['q97.5']:.4g})"
                row.append(C.fmt(r["median"]) + r"\,{\scriptsize(" + C.fmt(r["q2.5"]) + ", " + C.fmt(r["q97.5"]) + ")}")
            else:
                row.append("--")
        rows.append(row)
    df = pd.DataFrame({run.label: [data.get((n, run.label), "") for n in names] for run, _ in items}, index=names)
    tex = C.booktabs(rows, ["Parameter"] + [C.latex_escape(r.label) for r, _ in items],
                     align="l" + "c" * len(items))
    return df, tex


# --------------------------------------------------------------------------------------
# Replicates
# --------------------------------------------------------------------------------------


def replicate_key(run: C.Run, mode: str) -> str:
    return "all" if mode == "all" else REPLICATE_SUFFIX.sub("", run.cfg.name)


def replicate_tables(group: str, runs: Sequence[C.Run], summaries: dict[str, pd.DataFrame],
                     spectra: dict[str, np.ndarray]) -> tuple[pd.DataFrame, str]:
    """Median and range across replicates of each posterior summary, of the final epsilon and of the PCA spectrum."""
    recs = []
    for run in runs:
        s = summaries[run.label]
        for r in s.to_dict("records"):
            for stat in ("median", "q2.5", "q97.5", "eti_width"):
                recs.append({"quantity": r["parameter"], "statistic": stat, "run": run.label, "value": r[stat]})
        recs.append({"quantity": "epsilon_final", "statistic": "value", "run": run.label, "value": C.final_epsilon(run)})
        for i, v in enumerate(spectra[run.label]):
            recs.append({"quantity": f"PC{i + 1}", "statistic": "eigenvalue", "run": run.label, "value": v})
    long = pd.DataFrame(recs)
    agg = (long.groupby(["quantity", "statistic"], sort=False)["value"]
           .agg(n="count", median="median", min="min", max="max").reset_index())
    rows = []
    for (q, st), g in agg.groupby(["quantity", "statistic"], sort=False):
        if st in ("median", "value", "eigenvalue", "q2.5", "q97.5") and not q.startswith("log10_"):
            r = g.iloc[0]
            qlab = C.latex_escape(q) if q.startswith(("PC", "epsilon")) else C.label(q, runs[0].model)
            rows.append([qlab, C.latex_escape(st), str(int(r.n)), C.fmt(r["median"]),
                         f"[{C.fmt(r['min']).strip('$')}, {C.fmt(r['max']).strip('$')}]".join(["$", "$"])])
    tex = C.booktabs(rows, ["Quantity", "Statistic", "$n$", "Median across replicates", "Range"], align="llrrr")
    tex = f"% Replicate group: {group}; runs: {', '.join(r.label for r in runs)}\n" + tex
    return agg, tex


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def run_figures(args: Any) -> None:
    C.set_style()
    labels = args.labels or []
    truth = C.parse_assignments(args.truth) if args.truth else None
    runs = [C.load_run(t, args.set, args.root, need_solver=False, solver=args.solver, solver_dir=args.solver_dir,
                       use_run_copies=not args.repo_templates, label_=labels[i] if i < len(labels) else None,
                       truth=truth)
            for i, t in enumerate(args.runs)]
    seeds = {"predictive_resampling": args.seed, "scatter_subsampling": args.seed}
    ctx = C.Context(args.out, "figures", {"runs": [r.inputs() for r in runs]}, seeds,
                    {"log_coordinates": args.log, "limits": args.limits, "predictive": args.predictive,
                     "processes": args.processes})
    summaries, spectra, settings, posteriors = {}, {}, {}, []
    for run in runs:
        sub = C.slug(run.label)
        full, w = C.posterior(run)
        coords = C.make_coords(run.cfg, args.log)
        X = coords.to(full)
        truth_c = _truth_coords(run, coords)
        info = {"run": run.label, "population": int(run.history.max_t), "n_particles": len(w),
                "coordinates": list(coords.names), "prior_sd": coords.prior_sd.tolist(),
                "prior_sd_method": C.prior_sd_method(run.cfg)}
        # tables
        summ, tex = table_summary(run, full, w)
        summaries[run.label] = summ
        posteriors.append((run, summ))
        ctx.table(summ, f"{sub}/posterior_summary", tex, extra=info)
        extra = [q for q in ("n0b", "abar", "log10_D_eff") if q in full.columns]   # identified combinations (Section 5.3)
        corr_names = list(coords.names) + extra
        Xc = np.column_stack([X] + [full[q].to_numpy() for q in extra])
        cdf = pd.DataFrame(Xc, columns=corr_names)
        for kind, mat in ia.correlation_tables(cdf, w, corr_names).items():
            ctx.table(mat, f"{sub}/correlation_{kind}", table_corr(corr_names, mat, run.model), index=True, extra=info)
        _, vals, vecs = C.pca_prior_scaled(X, w, coords)
        spectra[run.label] = vals
        pdf, tex = table_pca(vals, vecs, coords, run.model)
        ctx.table(pdf, f"{sub}/pca_prior_scaled", tex, extra=info)
        settings[run.label] = settings_frame(run)
        ctx.table(settings[run.label], f"{sub}/settings", settings_latex({run.label: settings[run.label]}), extra=info)
        # figures
        ctx.figure(fig_pairs([(run.label, X, w)], coords, run.model, truth_c, args.limits, seed=args.seed),
                   f"{sub}/pairs", extra=info)
        ctx.figure(fig_evolution(run, coords, truth_c), f"{sub}/evolution", extra=info)
        pe = pca_evolution(run, coords)
        ctx.table(pe, f"{sub}/pca_evolution", extra=info)
        ctx.figure(fig_pca_evolution(pe), f"{sub}/pca_evolution", extra=info)
        ctx.figure(fig_pca(vals, vecs, coords, run.model), f"{sub}/pca", extra=info)
        if "n0b" in full.columns:
            por = C.MEASURED_POROSITY.get(run.material or "") or (run.truth or {}).get("n0")
            bnds = (C.support_bounds(run.cfg, "b"), C.support_bounds(run.cfg, "n0"))
            ctx.figure(fig_ridge([(run.label, full, w)], por, bnds, seed=args.seed), f"{sub}/ridge_n0_b",
                       extra={**info, "measured_porosity": por})
        # predictive
        pred = None
        if args.predictive > 0 and run.solver_available:
            pred = predictive_runs(run, full, w, args.predictive, args.seed, args.processes,
                                   Path(args.out) / sub / "scratch")
        elif args.predictive != 0:
            pred = predictive_from_post(run)
            if pred is None and args.predictive > 0:
                print(f"[figures] {run.label}: no solver and no post/predictive_runs.csv; predictive figure skipped")
        if pred is not None:
            Q0, Q, pinfo = pred
            specs = load_specimens(run.material, args.specimens)
            fig, bands = fig_predictive(run, Q0, Q, C.final_epsilon(run), specs)
            ctx.figure(fig, f"{sub}/predictive", extra={**info, "predictive": pinfo})
            ctx.table(bands, f"{sub}/predictive_bands", extra={**info, "predictive": pinfo})
            import shutil

            shutil.rmtree(Path(args.out) / sub / "scratch", ignore_errors=True)
    # combined outputs
    fig, diag = fig_diagnostics(runs)
    ctx.figure(fig, "diagnostics")
    ctx.table(diag, "diagnostics")
    ctx.table(*_settings_all(settings), index=False)
    pall, tex = table_posterior_all(posteriors)
    ctx.table(pall, "posterior_all", tex, index=True)
    by_material = defaultdict(list)
    for run in runs:
        if C.has_n0_b(run.cfg):
            by_material[run.material or "unknown"].append(run)
    for mat, rs in by_material.items():
        if len(rs) < 2:
            continue
        items = [(r.label, *C.posterior(r)) for r in rs]
        bnds = tuple((min(C.support_bounds(r.cfg, n)[0] for r in rs), max(C.support_bounds(r.cfg, n)[1] for r in rs))
                     for n in ("b", "n0"))
        ctx.figure(fig_ridge(items, C.MEASURED_POROSITY.get(mat), bnds, seed=args.seed), f"ridge_n0_b_{mat}",
                   extra={"runs": [r.label for r in rs]})
    # replicates
    groups = defaultdict(list)
    if args.replicates != "none":
        for run in runs:
            groups[replicate_key(run, args.replicates)].append(run)
    for g, rs in groups.items():
        if len(rs) < 2:
            continue
        names0 = rs[0].cfg.sampled_names
        if any(r.cfg.sampled_names != names0 for r in rs):
            print(f"[figures] replicate group {g}: different parameter sets, skipped")
            continue
        agg, tex = replicate_tables(g, rs, summaries, spectra)
        ctx.table(agg, f"replicates_{C.slug(g)}", tex, extra={"runs": [r.label for r in rs]})
        coords = C.make_coords(rs[0].cfg, args.log)
        ds = []
        for r in rs:
            full, w = C.posterior(r)
            ds.append((r.label, coords.to(full), w))
        ctx.figure(fig_pairs(ds, coords, rs[0].model, _truth_coords(rs[0], coords), args.limits, seed=args.seed),
                   f"replicates_{C.slug(g)}_pairs", extra={"runs": [r.label for r in rs]})
    ctx.finish()
    print(f"[figures] {len(ctx.outputs)} outputs written to {ctx.out}")


def _settings_all(settings: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, str, str]:
    labels = list(settings)
    df = pd.DataFrame({"setting": settings[labels[0]].setting})
    for lab in labels:
        df[lab] = settings[lab].value.astype(str).to_numpy()
    return df, "settings_all", settings_latex(settings)
