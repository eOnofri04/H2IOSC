"""Shared helpers: driver import, run loading, coordinates, weighted statistics, style, provenance, tables.

The forward model, the parameter mapping (log-uniform back-transform, derived and fixed values) and all
weighted statistics already implemented in ``abc/imbibition_abc.py`` are imported from there, never re-implemented.
"""

from __future__ import annotations

import dataclasses
import datetime as dtm
import hashlib
import json
import math
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

ANALYSIS_DIR = Path(__file__).resolve().parent
ABC_DIR = ANALYSIS_DIR.parent
if str(ABC_DIR) not in sys.path:
    sys.path.insert(0, str(ABC_DIR))

import imbibition_abc as ia  # noqa: E402  (the driver; folder `abc` shadows the stdlib, hence the path insert)

REPO_ROOT = ia.REPO_ROOT

# --------------------------------------------------------------------------------------
# Materials and labels
# --------------------------------------------------------------------------------------

MEASURED_POROSITY = {"brick": 0.2851, "ajarte": 0.235}
SPECIMEN_FILES = {"brick": REPO_ROOT / "data/dataset/brick_specimens.csv",
                  "ajarte": REPO_ROOT / "data/dataset/ajarte_specimens.csv"}

_TEX = {"a": "a", "b": "b", "klog": r"k_{\log}", "n0": "n_0", "alpha": r"\alpha", "eta": r"\eta",
        "gamma": r"\gamma", "n0b": "n_0 b", "n0*b": "n_0 b",
        "abar": r"\bar a", "D_eff": "D", "log10_D_eff": r"\log_{10} D"}


def tex_name(name: str, model: str = "NN") -> str:
    """Math-mode (without $) label of a parameter or coordinate name."""
    if name.startswith("log10_"):
        return r"\log_{10}" + tex_name(name[6:], model)
    if name.startswith("log_"):
        return r"\ln " + tex_name(name[4:], model)
    if name == "c":
        return r"\tilde d" if model != "NN" else "c"
    return _TEX.get(name, name.replace("_", r"\_"))


def label(name: str, model: str = "NN") -> str:
    return f"${tex_name(name, model)}$"


def material_of(observed: str | Path) -> str | None:
    s = str(observed).lower()
    if "synthetic" in s:
        return "synthetic"
    if "mattone" in s or "brick" in s:
        return "brick"
    if "ajarte" in s:
        return "ajarte"
    return None


# --------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class Run:
    run_dir: Path
    db: Path
    cfg: Any  # ia.Config
    meta: dict[str, Any]
    label: str
    solver_available: bool
    truth: dict[str, float] | None
    material: str | None
    config_source: Path
    overrides: list[str]
    _history: Any = None

    @property
    def history(self) -> Any:
        if self._history is None:
            self._history = ia.open_history(self.db)
        return self._history

    @property
    def model(self) -> str:
        return self.cfg.model

    def inputs(self) -> dict[str, Any]:
        """Provenance of this run, for sidecars."""
        out = {"run": self.label, "run_dir": str(self.run_dir), "db": str(self.db), "db_sha256": file_sha256(self.db),
               "config": str(self.config_source), "overrides": self.overrides, "model": self.model,
               "seed_of_run": self.meta.get("seed"), "templates": {"setup": str(self.cfg.setup_template),
                                                                    "model": str(self.cfg.model_template)},
               "observed": str(self.cfg.observed)}
        if self.solver_available:
            out["solver"] = str(self.cfg.executable)
            out["solver_sha256"] = file_sha256(self.cfg.executable)
        return out


def _resolve(path: str | Path, root: Path) -> Path:
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else root / p


def load_run(target: str | Path, overrides: Sequence[str] = (), root: Path | None = None,
             need_solver: bool = False, solver: Path | None = None, solver_dir: Path | None = None,
             use_run_copies: bool = True, label_: str | None = None,
             truth: Mapping[str, float] | None = None) -> Run:
    """Load a driver run directory (abc.db + config.resolved.yaml + run_metadata.json).

    By default the templates and the observed data are the copies stored in the run directory (those actually used).
    The solver is ``solver`` if given, else ``solver_dir``/<basename of the configured executable> if ``solver_dir``
    is given, else the configured executable; when it is not needed and not found, a placeholder is used (never called).
    """
    target = Path(target)
    run_dir = target if target.is_dir() else target.parent
    db = target / "abc.db" if target.is_dir() else target
    cfg_path = run_dir / "config.resolved.yaml"
    raw = yaml.safe_load(cfg_path.read_text())
    raw = ia.apply_overrides(raw, list(overrides))
    root = Path(root or raw.get("root") or REPO_ROOT)
    original_observed = _resolve(raw["observed"], root)
    if use_run_copies:
        for key, fname in (("setup", "template_setup.ini"), ("model", "template_model.ini")):
            if (run_dir / fname).exists():
                raw["templates"][key] = str(run_dir / fname)
        if (run_dir / "observed.csv").exists():
            raw["observed"] = str(run_dir / "observed.csv")
    exe = _resolve(raw["solver"]["executable"], root)
    if solver is not None:
        exe = Path(solver)
    elif solver_dir is not None:  # local builds only: never fall back to the configured (possibly foreign) binary
        exe = Path(solver_dir) / exe.name
    available = exe.exists() and os.access(exe, os.X_OK)
    if not available:
        if need_solver:
            raise FileNotFoundError(f"solver {exe} not found for run {run_dir.name}; pass --solver or --solver-dir")
        exe = Path(sys.executable)  # placeholder so that the driver's config check passes; never called
    raw["solver"]["executable"] = str(exe)
    cfg = ia.build_config(raw, root)
    meta = ia.read_meta(run_dir)
    tr = dict(truth) if truth else None
    sidecar = original_observed.with_suffix(".json")
    if tr is None and sidecar.exists():
        try:
            tr = {k: float(v) for k, v in json.loads(sidecar.read_text()).get("parameters", {}).items()}
        except (ValueError, AttributeError):
            tr = None
    return Run(run_dir=run_dir, db=db, cfg=cfg, meta=meta, label=label_ or raw.get("name", run_dir.name),
               solver_available=available, truth=tr, material=material_of(original_observed),
               config_source=cfg_path, overrides=list(overrides))


def posterior(run: Run, t: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Full parameter set (sampled, back-transformed, derived, fixed) and normalised weights of population t."""
    full, w = ia.final_population(run.history, run.cfg, t)
    full = full.reset_index(drop=True)
    if {"n0", "b"} <= set(full.columns):
        full["n0b"] = full["n0"] * full["b"]
    full = add_identified(run.cfg, full)
    return full, w / w.sum()


# Quantities identified by the imbibition curve (scaling invariance, manuscript Section 5.3):
# p = n0 b, abar = a/b and the effective diffusivity D of the scaled equation  d_t u = D d_zz F(u),  u = theta/(n0 b):
#   NN:  D = c / n0;   BkP:  D = d~ b^(1 - alpha) / (mu n0)   (d~ is the solver key c of the BkP configurations).
IDENTIFIED = ("n0b", "abar", "D_eff", "log10_D_eff")


def liquid_viscosity(cfg: Any) -> float:
    return ia.ini_float(ia.load_templates(cfg)["setup"].get("material", "liquid_viscosity"))


def add_identified(cfg: Any, full: pd.DataFrame) -> pd.DataFrame:
    cols = set(full.columns)
    if {"a", "b"} <= cols:
        full["abar"] = full["a"] / full["b"]
    D = None
    if cfg.model == "NN" and {"c", "n0"} <= cols:
        D = full["c"] / full["n0"]
    elif cfg.model == "BkP" and {"c", "n0", "b", "alpha"} <= cols:
        D = full["c"] * full["b"] ** (1.0 - full["alpha"]) / (liquid_viscosity(cfg) * full["n0"])
    if D is not None:
        full["D_eff"] = D
        full["log10_D_eff"] = np.log10(D)
    return full


def final_epsilon(run: Run) -> float:
    pops = ia.population_table(run.history)
    return float(pops.loc[pops.t == pops.t.max(), "epsilon"].iloc[0])


def min_distance(run: Run) -> float:
    d = run.history.get_weighted_distances(t=run.history.max_t)
    return float(d["distance"].min())


# --------------------------------------------------------------------------------------
# Coordinates: sampled coordinates (log10 for log-uniform priors), optionally ln of selected uniform parameters
# --------------------------------------------------------------------------------------


def _log_uniform_moments(lo: float, hi: float) -> tuple[float, float]:
    """Mean and SD of ln X for X ~ U(lo, hi), lo > 0."""
    def F1(x: float) -> float:
        return x * math.log(x) - x

    def F2(x: float) -> float:
        return x * math.log(x) ** 2 - 2 * x * math.log(x) + 2 * x

    m1 = (F1(hi) - F1(lo)) / (hi - lo)
    m2 = (F2(hi) - F2(lo)) / (hi - lo)
    return m1, math.sqrt(max(m2 - m1 * m1, 0.0))


@dataclasses.dataclass(frozen=True)
class Coords:
    """Analysis coordinates; ``prior_sd`` is the prior SD in these coordinates (exact for a box, Monte Carlo if truncated)."""

    names: tuple[str, ...]
    sampled: tuple[str, ...]
    log: tuple[str, ...]
    prior_sd: np.ndarray
    bounds: tuple[tuple[float, float], ...]

    def to(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for s in self.sampled:
            x = df[s].to_numpy(float)
            cols.append(np.log(x) if s in self.log else x)
        return np.column_stack(cols)

    def back(self, x: Sequence[float]) -> dict[str, float]:
        """Coordinates -> sampled parameters (as pyabc stores them)."""
        return {s: float(math.exp(v) if s in self.log else v) for s, v in zip(self.sampled, x)}


def make_coords(cfg: Any, log_params: Iterable[str] = ()) -> Coords:
    log_params = tuple(log_params)
    names, sampled, sds, bounds, logs = [], [], [], [], []
    for p in cfg.priors:
        s = p.sampled_name
        lo, hi = p.sampled_bounds
        if p.name in log_params and p.kind == "uniform":
            if lo <= 0:
                raise ValueError(f"cannot take the logarithm of {p.name}: prior includes non-positive values")
            names.append("log_" + p.name)
            sds.append(_log_uniform_moments(lo, hi)[1])
            bounds.append((math.log(lo), math.log(hi)))
            logs.append(s)
        else:
            names.append(s)
            sds.append(p.sampled_sd)
            bounds.append((lo, hi))
        sampled.append(s)
    unknown = set(log_params) - {p.name for p in cfg.priors if p.kind == "uniform"}
    if unknown:
        raise ValueError(f"--log accepts uniform-prior parameters only; unknown or log-uniform: {sorted(unknown)}")
    coords = Coords(tuple(names), tuple(sampled), tuple(logs), np.array(sds), tuple(bounds))
    if cfg.constraints:
        # Truncated prior (e.g. n0 = p/b in a range): the box SDs above would overstate the prior spread.
        # Same Monte Carlo sample as the driver's `post` (ia.prior_sds: 20000 draws, seed 0), in these coordinates.
        X = coords.to(ia.prior_sample(cfg, PRIOR_SD_MC_DRAWS, seed=PRIOR_SD_MC_SEED))
        coords = dataclasses.replace(coords, prior_sd=X.std(axis=0, ddof=0))
    return coords


def support_bounds(cfg: Any, name: str) -> tuple[float, float]:
    """Prior bounds of a sampled parameter, or of a constrained (possibly derived) quantity such as n0 = p/b;
    same precedence as the driver's summary_table (constraints last)."""
    bounds = {p.name: (p.low, p.high) for p in cfg.priors}
    bounds.update({p.sampled_name: p.sampled_bounds for p in cfg.priors})
    bounds.update({c.quantity: (c.low, c.high) for c in cfg.constraints})
    return bounds[name]


def has_n0_b(cfg: Any) -> bool:
    """n0 and b available (n0 sampled, or derived from p = n0 b) with known bounds."""
    names = set(cfg.sampled_names) | {d.name for d in cfg.derived}
    return {"n0", "b"} <= names and ("n0" in cfg.sampled_names or any(c.quantity == "n0" for c in cfg.constraints))


PRIOR_SD_MC_DRAWS = 20000
PRIOR_SD_MC_SEED = 0


def prior_sd_method(cfg: Any) -> str:
    if not cfg.constraints:
        return "exact (uniform box in the sampled coordinates)"
    return f"Monte Carlo on the truncated prior ({PRIOR_SD_MC_DRAWS} draws, seed {PRIOR_SD_MC_SEED})"


def pca_prior_scaled(X: np.ndarray, w: np.ndarray, coords: Coords) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted covariance scaled by the prior SD; eigenvalues (decreasing) = posterior/prior variance ratios."""
    C = ia.weighted_cov(X, w)
    Cs = C / np.outer(coords.prior_sd, coords.prior_sd)
    vals, vecs = ia.signed_eigen(Cs)
    return Cs, vals, vecs


# --------------------------------------------------------------------------------------
# Weighted statistics and densities
# --------------------------------------------------------------------------------------


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    return ia.weighted_quantile(np.asarray(x, float), np.asarray(w, float), q)


def wkde(x: np.ndarray, w: np.ndarray, grid: np.ndarray, bounds: tuple[float, float] | None = None) -> np.ndarray:
    """Weighted Gaussian KDE (Scott's rule with Kish's effective size), reflected at the prior bounds if given;
    histogram fallback when degenerate."""
    from scipy.stats import gaussian_kde

    x = np.asarray(x, float)
    try:
        if np.ptp(x) <= 0:
            raise np.linalg.LinAlgError
        kde = gaussian_kde(x, weights=w)
        if bounds is None:
            return kde(grid)
        lo, hi = bounds
        dens = kde(grid) + kde(2 * lo - grid) + kde(2 * hi - grid)
        return np.where((grid >= lo) & (grid <= hi), dens, 0.0)
    except (np.linalg.LinAlgError, ValueError):
        hist, edges = np.histogram(x, bins=min(40, len(grid)), weights=w, density=True)
        return np.interp(grid, 0.5 * (edges[1:] + edges[:-1]), hist, left=0, right=0)


def hpd_levels(kde: Any, pts: np.ndarray, w: np.ndarray, masses: Sequence[float]) -> list[float]:
    """Density levels enclosing the given posterior masses, estimated from the density at the particles."""
    dens = kde(pts)
    order = np.argsort(dens)[::-1]
    cum = np.cumsum(w[order]) / w.sum()
    return [float(dens[order][min(np.searchsorted(cum, m), len(cum) - 1)]) for m in masses]


# --------------------------------------------------------------------------------------
# Style (light, neutral, colour-blind-safe; Springer two-column sizes)
# --------------------------------------------------------------------------------------

MM = 1 / 25.4
SINGLE = 84 * MM   # Springer Nature single-column width [in]
DOUBLE = 174 * MM  # Springer Nature double-column width [in]
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
GREY = "#7f7f7f"
LIGHT_GREY = "#d9d9d9"


def set_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.prop_cycle": matplotlib.cycler(color=OKABE_ITO),
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150, "svg.hashsalt": "abc-analysis", "path.simplify": True,
    })


# --------------------------------------------------------------------------------------
# Provenance, sidecars and output context
# --------------------------------------------------------------------------------------

_SHA_CACHE: dict[tuple[str, float], str] = {}


def file_sha256(path: Path) -> str:
    path = Path(path)
    key = (str(path), path.stat().st_mtime)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _SHA_CACHE[key]


def versions() -> dict[str, str]:
    import matplotlib
    import scipy

    out = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
           "pandas": pd.__version__, "matplotlib": matplotlib.__version__}
    try:
        import pyabc

        out["pyabc"] = pyabc.__version__
    except ImportError:
        pass
    return out


def provenance() -> dict[str, Any]:
    return {"created": dtm.datetime.now().isoformat(timespec="seconds"), "command": [sys.executable, *sys.argv],
            "host": platform.node(), "platform": platform.platform(), "git": ia.git_info(REPO_ROOT),
            "versions": versions(), "driver_sha256": file_sha256(Path(ia.__file__)),
            "analysis_sha256": {p.name: file_sha256(p) for p in sorted(ANALYSIS_DIR.glob("*.py"))}}


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Context:
    """Output folder with one JSON sidecar per output file and a manifest of the invocation."""

    def __init__(self, out: Path, subcommand: str, inputs: Mapping[str, Any], seeds: Mapping[str, Any],
                 settings: Mapping[str, Any]) -> None:
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.base = {"subcommand": subcommand, "inputs": dict(inputs), "seeds": dict(seeds),
                     "settings": dict(settings), **provenance()}
        self.outputs: list[str] = []

    def _sidecar(self, path: Path, extra: Mapping[str, Any] | None) -> None:
        write_json(path.with_name(path.name + ".json"), {"output": str(path), **self.base, **(extra or {})})
        self.outputs.append(str(path.relative_to(self.out)) if path.is_relative_to(self.out) else str(path))

    def figure(self, fig: Any, name: str, extra: Mapping[str, Any] | None = None) -> Path:
        import matplotlib.pyplot as plt

        path = self.out / f"{name}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
        plt.close(fig)
        self._sidecar(path, extra)
        return path

    def table(self, df: pd.DataFrame, name: str, latex: str | None = None, index: bool = False,
              extra: Mapping[str, Any] | None = None) -> Path:
        path = self.out / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=index, float_format="%.8g")
        self._sidecar(path, extra)
        if latex is not None:
            tex = self.out / f"{name}.tex"
            tex.write_text(latex)
            self._sidecar(tex, extra)
        return path

    def json(self, payload: Mapping[str, Any], name: str) -> Path:
        path = self.out / f"{name}.json"
        write_json(path, {**payload, "provenance": self.base})
        self.outputs.append(str(path.relative_to(self.out)))
        return path

    def finish(self) -> None:
        write_json(self.out / "manifest.json", {**self.base, "outputs": self.outputs})


# --------------------------------------------------------------------------------------
# LaTeX (booktabs) formatting
# --------------------------------------------------------------------------------------


def fmt(x: Any, sig: int = 3) -> str:
    """Number for LaTeX: fixed notation for moderate magnitudes, otherwise m\\times10^{e} (math mode)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--" if x is None or np.isnan(x) else (r"$\infty$" if x > 0 else r"$-\infty$")
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", r"\,")
    if not isinstance(x, (float, np.floating)):
        return latex_escape(x)
    x = float(x)
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    if -3 <= e <= 4:
        decimals = max(sig - 1 - e, 0)
        return f"${x:.{decimals}f}$"
    m = x / 10**e
    return rf"${m:.{sig - 1}f}\times10^{{{e}}}$"


def fmt_g(x: float) -> str:
    """Compact number (%g) for LaTeX, without $: 0.01, 0.5, 8\times10^{-7}."""
    t = f"{float(x):g}"
    if "e" in t:
        m, e = t.split("e")
        return rf"{m}\times10^{{{int(e)}}}"
    return t


def latex_escape(s: Any) -> str:
    s = str(s)
    if s.startswith("$") and s.endswith("$"):
        return s
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#"))


def booktabs(rows: Sequence[Sequence[str]], header: Sequence[str], align: str | None = None,
             caption: str | None = None, label_: str | None = None, group_header: str | None = None) -> str:
    """A booktabs tabular (optionally wrapped in a table float with caption/label); cells are already LaTeX."""
    align = align or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule"]
    if group_header:
        lines.append(group_header)
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    body = "\n".join(lines)
    if caption or label_:
        cap = rf"\caption{{{caption or ''}}}" + (rf"\label{{{label_}}}" if label_ else "")
        body = "\n".join([r"\begin{table}[t]", r"\centering", r"\small", cap, body, r"\end{table}"])
    return "% Generated by abc/analysis; requires \\usepackage{booktabs}.\n" + body + "\n"


def parse_assignments(items: Iterable[str]) -> dict[str, float]:
    out = {}
    for item in items:
        k, sep, v = item.partition("=")
        if not sep:
            raise ValueError(f"expected NAME=VALUE, got {item!r}")
        out[k.strip()] = float(v)
    return out


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
