"""Subcommand `sensitivity`: independent local check of the posterior PCA.

At K posterior particles resampled with their weights (seeded), central finite differences give the Jacobian
J_kj = d r_k / d u_j of the relative residuals r_k = (Q_sim,k - Q_obs,k) / Q_obs,k with respect to the
prior-SD-scaled coordinates u_j = x_j / sigma_j (x: sampled coordinates, log10 for log-uniform priors, optionally
ln for selected parameters).  Then:

(i)   Brun et al. (2001): J is their scaled sensitivity matrix with Delta theta_j = prior SD and SC_k = Q_obs,k;
      delta_j^msqr = sqrt(mean_k J_kj^2), and gamma_K = 1/sqrt(min eig(S~_K^T S~_K)) for all subsets K;
(ii)  Cui et al. (2014): posterior-averaged, prior-scaled Gauss-Newton Hessian of E = |r|^2 / N,
      H = (2/N) mean_i J_i^T J_i;
(iii) principal angles between the leading eigenvectors of H and the trailing eigenvectors of the prior-scaled
      weighted posterior covariance, and the eigenvalues predicted by the ellipsoid proposition,
      Sigma = 2 (eps - E_min) / (d + 2) H^{-1}.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis import common as C
from analysis.common import ia


def fd_design(x0: np.ndarray, h: np.ndarray, bounds: tuple[tuple[float, float], ...]) -> list[tuple[int, int, np.ndarray]]:
    """Evaluation points (j, sign, x) for one particle: centre (j = -1), and +/- h_j, one-sided near a bound."""
    pts = [(-1, 0, x0.copy())]
    for j, (lo, hi) in enumerate(bounds):
        for sgn in (+1, -1):
            x = x0.copy()
            x[j] += sgn * h[j]
            if lo <= x[j] <= hi:
                pts.append((j, sgn, x))
    return pts


def jacobian(design: list[tuple[int, int, np.ndarray]], residuals: list[np.ndarray], h_scaled: float,
             d: int) -> tuple[np.ndarray, list[str]]:
    """Central differences where both sides exist, one-sided otherwise; derivative w.r.t. u = x / sigma."""
    r0 = residuals[0]
    side = {(j, s): r for (j, s, _), r in zip(design, residuals) if j >= 0}
    J = np.full((len(r0), d), np.nan)
    kind = []
    for j in range(d):
        rp, rm = side.get((j, +1)), side.get((j, -1))
        if rp is not None and rm is not None:
            J[:, j] = (rp - rm) / (2 * h_scaled)
            kind.append("central")
        elif rp is not None:
            J[:, j] = (rp - r0) / h_scaled
            kind.append("forward")
        elif rm is not None:
            J[:, j] = (r0 - rm) / h_scaled
            kind.append("backward")
        else:
            kind.append("none")
    return J, kind


def evaluate(run: C.Run, coords: C.Coords, X: np.ndarray, step: float, processes: int,
             scratch: Path) -> tuple[list[np.ndarray], list[list[str]], list[float], int]:
    """Jacobians at the rows of X (coordinates); one batch of forward runs through the driver."""
    q_obs = ia.observed_values(run.cfg)
    h = step * coords.prior_sd
    designs = [fd_design(x, h, coords.bounds) for x in X]
    flat = [ia.solver_values(run.cfg, coords.back(p[2])) for des in designs for p in des]
    res = ia.forward_many(run.cfg, flat, processes, scratch)
    failures = sum(not r.ok for r in res)
    out_J, out_kind, out_E, k = [], [], [], 0
    for des in designs:
        rr = [(r.q - q_obs) / q_obs for r in res[k:k + len(des)]]
        k += len(des)
        J, kind = jacobian(des, rr, step, len(coords.names))
        out_J.append(J)
        out_kind.append(kind)
        out_E.append(float(np.sum(rr[0] ** 2) / len(q_obs)) if run.cfg.divisor == "n_compared"
                     else float(np.sum(rr[0] ** 2) / (len(q_obs) + 1)))
    return out_J, out_kind, out_E, failures


def collinearity(J: np.ndarray) -> dict[tuple[int, ...], float]:
    norms = np.linalg.norm(J, axis=0)
    out = {}
    d = J.shape[1]
    for size in range(2, d + 1):
        for K in itertools.combinations(range(d), size):
            if np.any(norms[list(K)] <= 1e-14) or not np.all(np.isfinite(J[:, list(K)])):
                out[K] = np.inf
                continue
            S = J[:, list(K)] / norms[list(K)]
            lam = np.linalg.eigvalsh(S.T @ S)[0]
            out[K] = float(1 / np.sqrt(lam)) if lam > 0 else np.inf
    return out


def wq(x: np.ndarray, m: np.ndarray, q: float) -> float:
    """Quantile over particles with multiplicities m (resampling counts)."""
    return C.wquantile(np.asarray(x, float), np.asarray(m, float), q)


def run_sensitivity(args: Any) -> None:
    from scipy.linalg import subspace_angles

    C.set_style()
    run = C.load_run(args.run, args.set, args.root, need_solver=True, solver=args.solver, solver_dir=args.solver_dir,
                     use_run_copies=not args.repo_templates)
    coords = C.make_coords(run.cfg, args.log)
    names, d = list(coords.names), len(coords.names)
    full, w = C.posterior(run)
    X_all = coords.to(full)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(w), size=args.k, replace=True, p=w)
    uniq, mult = np.unique(idx, return_counts=True)
    eps, emin = C.final_epsilon(run), C.min_distance(run)
    n_obs = len(ia.observed_values(run.cfg))
    ctx = C.Context(args.out, "sensitivity", {"run": run.inputs()}, {"particle_resampling": args.seed},
                    {"K": args.k, "unique_particles": len(uniq), "step_fraction_of_prior_sd": args.step,
                     "step_check": args.step_check, "coordinates": names, "prior_sd": coords.prior_sd.tolist(),
                     "prior_sd_method": C.prior_sd_method(run.cfg),
                     "processes": args.processes, "epsilon_final": eps, "E_min_final_population": emin})
    scratch = Path(args.out) / "scratch"
    Js, kinds, Es, failures = evaluate(run, coords, X_all[uniq], args.step, args.processes, scratch)
    ok = np.array([np.all(np.isfinite(J)) for J in Js])
    if not ok.all():
        print(f"[sensitivity] {int((~ok).sum())} particles with failed runs excluded")
    Js_ok = [J for J, o in zip(Js, ok) if o]
    m_ok = mult[ok].astype(float)
    # per-particle records
    long = []
    for p, (J, kind, E, m, i) in enumerate(zip(Js, kinds, Es, mult, uniq)):
        for k in range(J.shape[0]):
            long.append({"particle": int(i), "multiplicity": int(m), "E_centre": E, "k": k,
                         **{f"J_{n}": J[k, j] for j, n in enumerate(names)}})
    ctx.table(pd.DataFrame(long), "jacobians")
    parts = pd.DataFrame({"particle": uniq, "multiplicity": mult, "E_centre": Es, "ok": ok,
                          "fd_kind": [";".join(k) for k in kinds],
                          **{n: X_all[uniq, j] for j, n in enumerate(names)}})
    ctx.table(parts, "particles")
    # (i) Brun et al. (2001)
    delta = np.array([np.sqrt(np.mean(J ** 2, axis=0)) for J in Js_ok])
    imp = pd.DataFrame({"parameter": names,
                        "delta_msqr_median": [wq(delta[:, j], m_ok, 0.5) for j in range(d)],
                        "delta_msqr_q05": [wq(delta[:, j], m_ok, 0.05) for j in range(d)],
                        "delta_msqr_q95": [wq(delta[:, j], m_ok, 0.95) for j in range(d)],
                        "delta_msqr_at_Hbar": np.sqrt(np.diag(np.mean([J.T @ J for J in Js_ok], axis=0)) / n_obs)})
    ctx.table(imp, "importance_brun")
    gam = [collinearity(J) for J in Js_ok]
    rows = []
    for K in gam[0]:
        g = np.array([gg[K] for gg in gam])
        rows.append({"subset": ",".join(names[j] for j in K), "size": len(K), "gamma_median": wq(g, m_ok, 0.5),
                     "gamma_q05": wq(g, m_ok, 0.05), "gamma_q95": wq(g, m_ok, 0.95)})
    coll = pd.DataFrame(rows).sort_values(["size", "gamma_median"], ascending=[True, False])
    ctx.table(coll, "collinearity_brun")
    # (ii) Cui et al. (2014): posterior-averaged GN Hessian of E in prior-scaled coordinates
    H = (2.0 / n_obs) * np.average([J.T @ J for J in Js_ok], axis=0, weights=m_ok)
    hv, hV = ia.signed_eigen(H)
    # posterior PCA (prior-scaled, all particles of the final population)
    Cs, pv, pV = C.pca_prior_scaled(X_all, w, coords)
    hdf = pd.DataFrame(hV.T, columns=names)
    hdf.insert(0, "eigenvalue", hv)
    hdf.insert(0, "direction", [f"H{i + 1}" for i in range(d)])
    ctx.table(hdf, "hessian_eigen")
    pdf = pd.DataFrame(pV.T, columns=names)
    pdf.insert(0, "eigenvalue_post_over_prior", pv)
    pdf.insert(0, "component", [f"PC{i + 1}" for i in range(d)])
    ctx.table(pdf, "pca_prior_scaled")
    ctx.table(pd.DataFrame(H, index=names, columns=names), "hessian", index=True)
    # (iii) principal angles: leading m eigenvectors of H vs trailing m eigenvectors of the posterior covariance
    ang = []
    for m in range(1, d):
        th = np.degrees(subspace_angles(hV[:, :m], pV[:, d - m:]))
        ang.append({"m": m, "max_angle_deg": float(th.max()), "angles_deg": ";".join(f"{a:.2f}" for a in th)})
    ang = pd.DataFrame(ang)
    pv_asc = pv[::-1]
    pred = 2 * max(eps - emin, 0) / ((d + 2) * hv)
    comp = pd.DataFrame({"i": np.arange(1, d + 1), "lambda_H": hv, "pca_ratio_ascending": pv_asc,
                         "predicted_ratio": pred, "observed_over_predicted": pv_asc / pred,
                         "posterior_ratio_along_Hi": np.einsum("ji,jk,ki->i", hV, Cs, hV),
                         "abs_cos_Hi_PCtrailing_i": np.abs(np.sum(hV * pV[:, ::-1], axis=0)),
                         "max_angle_deg_m_eq_i": list(ang.max_angle_deg) + [0.0]})
    ctx.table(comp, "comparison")
    ctx.table(ang, "principal_angles")
    cosm = np.abs(hV.T @ pV[:, ::-1])
    # step check
    sc_rows = []
    if args.step_check:
        sel = uniq[: args.step_check_particles]
        for s in args.step_check:
            Jc, _, _, _ = evaluate(run, coords, X_all[sel], s, args.processes, scratch)
            for p, (Ja, Jr) in enumerate(zip(Jc, Js[: len(sel)])):
                colrel = np.linalg.norm(Ja - Jr, axis=0) / np.maximum(np.linalg.norm(Jr, axis=0), 1e-300)
                sc_rows.append({"particle": int(sel[p]), "step": s, "reference_step": args.step,
                                "frob_rel_diff": float(np.linalg.norm(Ja - Jr) / np.linalg.norm(Jr)),
                                **{f"col_rel_diff_{n}": colrel[j] for j, n in enumerate(names)}})
        ctx.table(pd.DataFrame(sc_rows), "step_check")
    shutil.rmtree(scratch, ignore_errors=True)
    # LaTeX
    tex = _latex(run, names, imp, coll, comp)
    (Path(args.out) / "sensitivity_table.tex").write_text(tex)
    ctx._sidecar(Path(args.out) / "sensitivity_table.tex", None)
    # figure
    ctx.figure(_figure(run.model, names, delta, m_ok, pv_asc, pred, comp.posterior_ratio_along_Hi.to_numpy(), cosm, ang),
               "sensitivity")
    summary = {"epsilon_final": eps, "E_min": emin, "n_obs": n_obs, "d": d, "unique_particles": int(len(uniq)),
               "forward_failures": failures, "E_centre_max": float(np.max(Es)),
               "fraction_E_centre_le_eps": float(np.mean(np.array(Es) <= eps * (1 + 1e-9))),
               "principal_angles_max_deg": dict(zip(ang.m.astype(int).astype(str), ang.max_angle_deg.round(3))),
               "most_collinear_full_set_gamma": float(coll[coll["size"] == d].gamma_median.iloc[0]),
               "step_check_max_frob_rel_diff": float(max((r["frob_rel_diff"] for r in sc_rows), default=np.nan))}
    ctx.json(summary, "summary")
    ctx.finish()
    print("[sensitivity]", summary)


def _latex(run: C.Run, names: list[str], imp: pd.DataFrame, coll: pd.DataFrame, comp: pd.DataFrame) -> str:
    model = run.model
    rows = [[C.label(n, model), C.fmt(r.delta_msqr_median),
             f"[{C.fmt(r.delta_msqr_q05).strip('$')}, {C.fmt(r.delta_msqr_q95).strip('$')}]".join("$$")]
            for n, r in zip(names, imp.itertuples())]
    t1 = C.booktabs(rows, ["Parameter", r"$\delta^{\mathrm{msqr}}_j$", r"5--95\%"], align="lrr")
    rows = []
    for r in comp.itertuples():
        rows.append([str(r.i), C.fmt(r.lambda_H), C.fmt(r.predicted_ratio), C.fmt(r.posterior_ratio_along_Hi),
                     C.fmt(r.pca_ratio_ascending), f"${r.max_angle_deg_m_eq_i:.1f}$" if r.i < len(names) else "--"])
    t2 = C.booktabs(rows, ["$i$", r"$\lambda_i(\bar H_{\mathrm{GN}})$",
                           r"$\frac{2(\epsilon_R-E_{\min})}{(d+2)\lambda_i(\bar H)}$", r"$h_i^\top\tilde\Sigma h_i$",
                           r"$\lambda_{(i)}$ (PCA)", r"$\theta_{\max}(m=i)$ ($^\circ$)"],
                    align="rrrrrr")
    rows = []
    for size, g in coll.groupby("size"):
        r = g.sort_values("gamma_median", ascending=False).iloc[0]
        rows.append([str(size), ", ".join(C.label(n, model) for n in r.subset.split(",")), C.fmt(r.gamma_median)])
    t3 = C.booktabs(rows, ["$|K|$", r"Most collinear subset $K$", r"$\gamma_K$ (median)"], align="rlr")
    head = (f"% Local sensitivity check for run {run.label}: Brun et al. (2001) importance and collinearity at "
            "posterior particles; posterior-averaged prior-scaled Gauss-Newton Hessian (Cui et al. 2014) vs the "
            "prior-scaled weighted posterior PCA (eigenvalues in ascending order); theta_max is the largest principal "
            "angle between the leading m eigenvectors of H and the trailing m principal components.\n")
    return head + "% (a) importance\n" + t1 + "% (b) spectra and principal angles\n" + t2 + \
        "% (c) collinearity indices\n" + t3


def _figure(model: str, names: list[str], delta: np.ndarray, m: np.ndarray, pv_asc: np.ndarray, pred: np.ndarray,
            along: np.ndarray, cosm: np.ndarray, ang: pd.DataFrame) -> Any:
    import matplotlib.pyplot as plt

    d = len(names)
    fig, axes = plt.subplots(2, 2, figsize=(C.DOUBLE, 0.68 * C.DOUBLE), layout="constrained")
    a = axes[0, 0]
    med = [wq(delta[:, j], m, 0.5) for j in range(d)]
    lo = [wq(delta[:, j], m, 0.05) for j in range(d)]
    hi = [wq(delta[:, j], m, 0.95) for j in range(d)]
    a.bar(range(d), med, color=C.OKABE_ITO[0], width=0.6)
    a.errorbar(range(d), med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="none", ecolor="black",
               elinewidth=0.7, capsize=2)
    a.set_yscale("log")
    a.set_xticks(range(d), [C.label(n, model) for n in names])
    a.set_ylabel(r"$\delta_j^{\mathrm{msqr}}$ (Brun et al.)")
    a.set_title("(a) scaled importance at posterior particles", loc="left")
    a = axes[0, 1]
    i = np.arange(1, d + 1)
    a.semilogy(i, pv_asc, "o-", color=C.OKABE_ITO[0], ms=3, label=r"posterior PCA $\lambda_{(i)}$ (ascending)")
    a.semilogy(i, pred, "s--", color=C.OKABE_ITO[1], ms=3, label=r"$2(\epsilon_R-E_{\min})/((d+2)\,\lambda_i(\bar H))$")
    a.semilogy(i, along, "^:", color=C.OKABE_ITO[2], ms=3, label=r"posterior ratio along $h_i$: $h_i^\top\tilde\Sigma h_i$")
    a.axhline(1, color=C.GREY, lw=0.6, ls=":")
    a.set_xticks(i)
    a.set_xlabel("$i$")
    a.set_ylabel("posterior/prior variance ratio")
    a.legend(loc="upper left", fontsize=6)
    a.set_title("(b) spectra: PCA vs Gauss-Newton prediction", loc="left")
    a = axes[1, 0]
    im = a.imshow(cosm, vmin=0, vmax=1, cmap="Blues")
    a.set_xticks(range(d), [f"PC{d - k}" for k in range(d)])
    a.set_yticks(range(d), [f"$h_{k + 1}$" for k in range(d)])
    for r in range(d):
        for c in range(d):
            a.text(c, r, f"{cosm[r, c]:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if cosm[r, c] > 0.6 else "black")
    a.set_xlabel("posterior PCs (ascending variance)")
    a.set_ylabel(r"eigenvectors of $\bar H$ (descending)")
    a.spines[:].set_visible(False)
    a.tick_params(length=0)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.02, label=r"$|\cos|$")
    a.set_title("(c) direction cosines", loc="left")
    a = axes[1, 1]
    a.plot(ang.m, ang.max_angle_deg, "o-", color=C.OKABE_ITO[0], ms=3)
    a.set_xticks(ang.m)
    a.set_ylim(0, 90)
    a.set_xlabel("subspace dimension $m$")
    a.set_ylabel(r"largest principal angle ($^\circ$)")
    a.set_title(r"(d) leading $m$ of $\bar H$ vs trailing $m$ PCs", loc="left")
    return fig
