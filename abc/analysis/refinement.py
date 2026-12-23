"""Subcommand `refinement`: grid-refinement study at one parameter vector.

The configuration is run unchanged except for ``model_overrides.discretisation.dz``; the time step remains the
solver's automatic (CFL-based) choice, so that dt scales with dz^2 as in the calibrations.  Relative differences of
Q at the observed times are taken with respect to the finest grid; the observed order uses three consecutive grids
with a constant ratio; the discretisation contribution to the discrepancy, E_disc = (1/N) sum ((Q_dz - Q_fine)/Q_obs)^2,
is compared with the final tolerance of the calibration, which uses the same normalisation.
"""

from __future__ import annotations

import concurrent.futures as cf
import copy
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from analysis import common as C
from analysis.common import ia


def _config_for(raw: dict[str, Any], dz: float, root: Path | None) -> Any:
    r = copy.deepcopy(raw)
    mo = r.get("model_overrides") or {}
    mo.setdefault("discretisation", {})
    mo["discretisation"] = {**(mo["discretisation"] or {}), "dz": dz}
    r["model_overrides"] = mo
    return ia.build_config(r, root)


def _solver_values(cfg: Any, named: dict[str, float]) -> dict[str, float]:
    if all(k in named for k in cfg.solver_keys):
        return {k: named[k] for k in cfg.solver_keys}
    return ia.solver_values(cfg, ia.sampled_from_named(cfg, named))


def _source_inclusive(cfg: Any) -> bool:
    """NN solver built with SOURCE_INCLUSIVE=1 (build record next to the binary, else the `_incl` name)."""
    exe = Path(cfg.executable)
    rec = exe.with_name(exe.name + ".build.json")
    if rec.exists():
        return "-DSOURCE_INCLUSIVE=1" in rec.read_text()
    return exe.stem.endswith("_incl")


def _source_cells(cfg: Any, dz: float) -> int:
    """Saturated source nodes/cells i0, as in the solvers: MAX(1, (int)(Zs/dz)) (cell-centred BkPB and legacy NN),
    floor(Zs/dz + 1e-9) + 1 (NN with SOURCE_INCLUSIVE, nodes z_j <= h0)."""
    zs = ia.ini_float(ia.load_templates(cfg)["setup"].get("geometry", "sponge_height"))
    if cfg.model == "NN" and _source_inclusive(cfg):
        return int(math.floor(zs / dz + 1e-9)) + 1
    return max(1, int(zs / dz))


def _source_height(cfg: Any, dz: float) -> float:
    """Immersed height represented by the grid: i0 dz (cell-centred BkPB), (i0 - 1/2) dz (vertex NN, legacy:
    trapezoid up to the half interval after the last source node), (i0 - 1) dz (vertex NN, inclusive)."""
    i0 = _source_cells(cfg, dz)
    if cfg.model != "NN":
        return i0 * dz
    return (i0 - 1) * dz if _source_inclusive(cfg) else (i0 - 0.5) * dz


def run_refinement(args: Any) -> None:
    C.set_style()
    raw = yaml.safe_load(Path(args.config).read_text())
    raw = ia.apply_overrides(raw, args.set)
    if args.solver is not None:
        raw["solver"]["executable"] = str(args.solver)
    root = args.root
    dzs = sorted(args.dz, reverse=True)
    cfgs = [_config_for(raw, dz, root) for dz in dzs]
    named = C.parse_assignments(args.param)
    values = _solver_values(cfgs[0], named)
    eps, eps_src = args.epsilon, "command line"
    if eps is None and args.run is not None:
        run = C.load_run(args.run)
        eps, eps_src = C.final_epsilon(run), f"final population of {args.run}"
    label = args.label or raw.get("name", Path(args.config).stem)
    ctx = C.Context(args.out, "refinement", {"config": str(args.config), "overrides": args.set,
                                             "solver": str(cfgs[0].executable),
                                             "solver_sha256": C.file_sha256(cfgs[0].executable),
                                             "parameters": named, "solver_values": values},
                    {}, {"dz": dzs, "epsilon": eps, "epsilon_source": eps_src, "label": label})
    scratch = Path(args.out) / "scratch"
    with cf.ProcessPoolExecutor(max_workers=max(1, min(args.processes, len(dzs)))) as pool:
        res = list(pool.map(ia.forward, cfgs, [values] * len(cfgs), [scratch] * len(cfgs)))
    shutil.rmtree(scratch, ignore_errors=True)
    bad = [f"dz={dz}: {r.error}" for dz, r in zip(dzs, res) if not r.ok]
    if bad:
        raise SystemExit("refinement: failed runs: " + "; ".join(bad))
    t, q_obs = ia.observed_times(cfgs[0]), ia.observed_values(cfgs[0])
    Q = np.vstack([r.q for r in res])
    fine = Q[-1]
    rel = (Q - fine) / fine
    n_div = len(q_obs) + (1 if cfgs[0].divisor == "n_compared_plus_one" else 0)
    per_time = pd.DataFrame({"t": t, "Q_obs": q_obs, **{f"Q_dz{dz:g}": Q[i] for i, dz in enumerate(dzs)},
                             **{f"rel_diff_dz{dz:g}": rel[i] for i, dz in enumerate(dzs[:-1])}})
    order = np.full(len(t), np.nan)
    if len(dzs) >= 3:
        r1, r2 = dzs[-3] / dzs[-2], dzs[-2] / dzs[-1]
        e1, e2 = np.abs(Q[-3] - Q[-2]), np.abs(Q[-2] - Q[-1])
        if abs(r1 - r2) < 1e-9:
            with np.errstate(divide="ignore", invalid="ignore"):
                order = np.log(e1 / e2) / math.log(r1)
            per_time["observed_order"] = order
    rows = []
    for i, (dz, r, cfg) in enumerate(zip(dzs, res, cfgs)):
        e_disc = float(np.sum(((Q[i] - fine) / q_obs) ** 2) / n_div)
        rows.append({"dz_cm": dz, "dt_s": r.dt, "steps": ia.ini_float(ia.load_templates(cfg)["setup"].get(
                         "experiment", "total_time")) / r.dt, "cells": int(round(
                         ia.ini_float(ia.load_templates(cfg)["setup"].get("geometry", "height")) / dz)),
                     "source_cells": _source_cells(cfg, dz), "source_height_cm": _source_height(cfg, dz),
                     "Q0": r.q0, "wall_s": r.wall_s,
                     "max_abs_rel_diff_vs_finest": float(np.max(np.abs(rel[i]))),
                     "E_disc_vs_finest": e_disc, "E_data": ia.relative_squared_distance(r.q, q_obs, cfg.divisor),
                     "epsilon": eps, "E_disc_over_epsilon": e_disc / eps if eps else np.nan,
                     "max_rel_diff_over_sqrt_epsilon": float(np.max(np.abs(rel[i]))) / math.sqrt(eps) if eps else np.nan})
    summ = pd.DataFrame(rows)
    if len(dzs) >= 3:
        m = summ.max_abs_rel_diff_vs_finest.to_numpy()
        summ["observed_order_maxnorm"] = np.nan
        summ.loc[len(dzs) - 3, "observed_order_maxnorm"] = math.log(
            np.max(np.abs(Q[-3] - Q[-2])) / np.max(np.abs(Q[-2] - Q[-1]))) / math.log(dzs[-3] / dzs[-2])
        del m
    ctx.table(per_time, "refinement_per_time")
    ctx.table(summ, "refinement_summary", _latex(summ, eps, label))
    ctx.figure(_figure(t, rel, dzs, summ, eps), "refinement")
    ctx.finish()
    print(summ.to_string(index=False))


def _latex(summ: pd.DataFrame, eps: float | None, label: str) -> str:
    rows = []
    for r in summ.itertuples():
        rows.append([C.fmt(r.dz_cm), C.fmt(r.dt_s), C.fmt(r.source_height_cm), f"${r.wall_s:.1f}$",
                     C.fmt(100 * r.max_abs_rel_diff_vs_finest) if r.max_abs_rel_diff_vs_finest > 0 else "--",
                     C.fmt(r.E_disc_vs_finest) if r.E_disc_vs_finest > 0 else "--", C.fmt(r.E_data)])
    head = ([r"$\Delta z$ (cm)", r"$\Delta t$ (s)", "$h_0^{\\mathrm{eff}}$ (cm)", "run time (s)",
             r"$\max_k|\delta_k|$ (\%)", r"$E_{\mathrm{disc}}$", r"$E(\pi)$"])
    tex = C.booktabs(rows, head, align="rrrrrrr")
    p = summ.get("observed_order_maxnorm")
    note = f"% {label}: differences w.r.t. the finest grid; E_disc = (1/N) sum((Q_dz - Q_fine)/Q_obs)^2; "
    note += f"comparison tolerance epsilon_R = {eps:.3g}; " if eps else ""
    if p is not None and p.notna().any():
        note += f"observed order (max norm) = {float(p.dropna().iloc[0]):.2f}"
    return note + "\n" + tex


def _figure(t: np.ndarray, rel: np.ndarray, dzs: list[float], summ: pd.DataFrame, eps: float | None) -> Any:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(C.DOUBLE, 0.34 * C.DOUBLE), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    for i, dz in enumerate(dzs[:-1]):
        a1.plot(np.sqrt(t), 100 * rel[i], marker="o", ms=2.5, color=C.OKABE_ITO[i],
                label=rf"$\Delta z$ = {dz:g} cm")
    if eps:
        a1.axhspan(-100 * math.sqrt(eps), 100 * math.sqrt(eps), color=C.LIGHT_GREY, alpha=0.6, lw=0,
                   label=r"$\pm\sqrt{\epsilon_R}$")
    a1.axhline(0, color="black", lw=0.5)
    a1.set_xlabel(r"$\sqrt{t}$ (s$^{1/2}$)")
    a1.set_ylabel(rf"$(Q_{{\Delta z}} - Q_{{{dzs[-1]:g}}})/Q_{{{dzs[-1]:g}}}$ (%)")
    a1.legend(loc="best")
    x = summ.dz_cm.to_numpy()[:-1]
    y = summ.max_abs_rel_diff_vs_finest.to_numpy()[:-1]
    a2.loglog(x, y, "o-", color=C.OKABE_ITO[0], ms=3, label=r"$\max_k|\delta_k|$")
    for p, ls in ((1, "--"), (2, ":")):
        a2.loglog(x, y[-1] * (x / x[-1]) ** p, ls, color=C.GREY, lw=0.7, label=f"slope {p}")
    if eps:
        a2.axhline(math.sqrt(eps), color=C.OKABE_ITO[1], lw=0.7, ls="--", label=r"$\sqrt{\epsilon_R}$")
    a2.minorticks_off()
    a2.set_xticks(x, [f"{v:g}" for v in x])
    a2.set_xlabel(r"$\Delta z$ (cm)")
    a2.set_ylabel("max relative difference")
    a2.legend(loc="best", fontsize=6)
    return fig
