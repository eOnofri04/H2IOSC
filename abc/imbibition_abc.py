#!/usr/bin/env python3
"""Config-driven ABC-SMC calibration of the 1D imbibition solvers (NN and BkP).

A single driver replaces the six historical ``Script_ABC_*.py`` scripts.
Run it by path (the folder name ``abc`` shadows the standard-library module,
so ``python -m abc.imbibition_abc`` does not work)::

    python abc/imbibition_abc.py run      abc/configs/ajarte_NN.yaml
    python abc/imbibition_abc.py status   RUN_DIR
    python abc/imbibition_abc.py post     RUN_DIR --predictive 200
    python abc/imbibition_abc.py simulate CONFIG --param a=0.22 ... --out data.csv
    python abc/imbibition_abc.py validate CONFIG --db published.db --n 30
    python abc/imbibition_abc.py cost     CONFIG --time 3

See ``abc/README.md`` for the configuration format.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import configparser
import dataclasses
import datetime as dtm
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

LOG = logging.getLogger("imbibition_abc")
REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------------------
# Solver interface: which values each model needs, and where they live in the ini files
# --------------------------------------------------------------------------------------

SOLVER_KEYS: dict[str, tuple[str, ...]] = {
    "NN": ("a", "b", "c", "klog", "n0"),
    "BkP": ("a", "b", "c", "alpha", "gamma", "klog", "n0"),
}

# solver value -> (ini file, section, key); keys are case-insensitive in iniparser
INI_LOCATION: dict[str, tuple[str, str, str]] = {
    "a": ("model", "imbibition model", "a"),
    "b": ("model", "imbibition model", "b"),
    "c": ("model", "imbibition model", "c"),
    "alpha": ("model", "imbibition model", "alpha"),
    "gamma": ("model", "imbibition model", "gamma"),
    "klog": ("model", "boundary condition", "klog"),
    "n0": ("setup", "material", "porosity"),
}

# CFL constant kappa of the automatic time step dt = CFL_REDUCTION_FACTOR * kappa * n0 / max B' * dz^2
# (target/water_1D_NNo.c, target/water_1D_BkP.c at b9bc8ff/c7632ea); used only by the `cost` estimate.
CFL_KAPPA: dict[str, float] = {"NN": 0.5, "BkP": 0.1}

# If present, `K` takes precedence over `klog` in the solver (src/params.c), so it is forbidden.
FORBIDDEN_KEYS: tuple[tuple[str, str, str], ...] = (("model", "boundary condition", "k"),)

# Missing keys the solver legitimately treats as optional (nTs absent -> regular saves every data_interval).
OPTIONAL_INI_KEYS = ("experiment:nTs",)

ALIGNMENTS = ("exact", "legacy_interp", "legacy_index")
DIVISORS = ("n_compared", "n_compared_plus_one")
LOG10_PREFIX = "log10_"
NUMBER_PREFIX = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


class ForwardError(RuntimeError):
    """A forward run failed or produced an output that cannot be compared with the data."""


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Prior:
    """Prior of one calibrated parameter; log-uniform priors are sampled as log10(value)."""

    name: str
    kind: str  # "uniform" | "loguniform"
    low: float
    high: float

    @property
    def sampled_name(self) -> str:
        return LOG10_PREFIX + self.name if self.kind == "loguniform" else self.name

    @property
    def sampled_bounds(self) -> tuple[float, float]:
        if self.kind == "loguniform":
            return math.log10(self.low), math.log10(self.high)
        return self.low, self.high

    @property
    def sampled_sd(self) -> float:
        """Prior standard deviation in the sampled coordinate (uniform law)."""
        lo, hi = self.sampled_bounds
        return (hi - lo) / math.sqrt(12.0)


@dataclasses.dataclass(frozen=True)
class Derived:
    """Derived quantity: ``linear`` (offset + factor * sum(of)) or ``ratio`` (factor * of[0] / of[1])."""

    name: str
    of: tuple[str, ...]
    factor: float = 1.0
    offset: float = 0.0
    kind: str = "linear"

    def value(self, values: Mapping[str, float]) -> float:
        if self.kind == "ratio":
            return self.factor * values[self.of[0]] / values[self.of[1]]
        return self.offset + self.factor * sum(values[k] for k in self.of)


@dataclasses.dataclass(frozen=True)
class Constraint:
    """Support restriction of the prior: low <= quantity <= high (quantity may be derived)."""

    quantity: str
    low: float
    high: float

    def holds(self, values: Mapping[str, float]) -> bool:
        return self.low <= values[self.quantity] <= self.high


@dataclasses.dataclass(frozen=True)
class Config:
    """Validated, fully resolved run configuration."""

    raw: dict[str, Any]
    name: str
    status: str
    model: str
    root: Path
    executable: Path
    timeout_s: float
    setup_template: Path
    model_template: Path
    setup_overrides: dict[str, dict[str, Any]]
    model_overrides: dict[str, dict[str, Any]]
    observed: Path
    priors: tuple[Prior, ...]
    derived: tuple[Derived, ...]
    constraints: tuple[Constraint, ...]
    fixed: dict[str, float]
    alignment: str
    divisor: str
    abc: dict[str, Any]
    sampler: dict[str, Any]
    output_dir: Path
    scratch_dir: Path | None
    keep_failed: int
    solver_keys: tuple[str, ...]
    ini_locations: dict[str, tuple[str, str, str]]
    extra_args: tuple[str, ...]
    bprime_rule: str
    cfl_kappa: float

    @property
    def sampled_names(self) -> list[str]:
        return [p.sampled_name for p in self.priors]


def _resolve(path: str | os.PathLike[str], root: Path) -> Path:
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else (root / p)


def _set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    *parents, leaf = dotted.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def apply_overrides(raw: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides (values parsed as YAML)."""
    for item in overrides:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {item!r}")
        _set_dotted(raw, key.strip(), yaml.safe_load(val))
    return raw


def _parse_priors(spec: Mapping[str, Mapping[str, Any]]) -> tuple[Prior, ...]:
    priors = []
    for name, p in spec.items():
        kind = str(p.get("prior", "uniform"))
        low, high = float(p["low"]), float(p["high"])
        if kind not in ("uniform", "loguniform") or not low < high or (kind == "loguniform" and low <= 0):
            raise ValueError(f"invalid prior for {name}: {dict(p)}")
        priors.append(Prior(name, kind, low, high))
    return tuple(priors)


def _parse_derived(spec: Mapping[str, Mapping[str, Any]]) -> tuple[Derived, ...]:
    derived = []
    for name, d in spec.items():
        kind = str(d.get("kind", "linear"))
        if kind not in ("linear", "ratio") or (kind == "ratio" and len(d["of"]) != 2):
            raise ValueError(f"invalid derived quantity {name}: {dict(d)}")
        derived.append(Derived(name, tuple(d["of"]), float(d.get("factor", 1.0)), float(d.get("offset", 0.0)), kind))
    return tuple(derived)


def _parse_constraints(spec: Sequence[Mapping[str, Any]]) -> tuple[Constraint, ...]:
    return tuple(Constraint(str(c["quantity"]), float(c["low"]), float(c["high"])) for c in spec)


def build_config(raw: dict[str, Any], root: Path | None = None) -> Config:
    """Validate a raw (YAML) configuration and resolve its paths."""
    root = Path(raw.get("root") or root or REPO_ROOT).expanduser()
    model = raw["model"]
    solver = raw["solver"]
    if model not in SOLVER_KEYS and "keys" not in solver:
        raise ValueError(f"model must be one of {sorted(SOLVER_KEYS)}, or solver.keys must be given")
    bprime_rule = solver.get("bprime_rule", model if model in SOLVER_KEYS else "BkP")
    date = dtm.date.today().strftime("%Y%m%d")
    out = str(raw.get("output_dir", "runs/{name}_{date}")).format(
        name=raw["name"], date=date, variant=raw.get("variant") or "base", seed=(raw.get("abc") or {}).get("seed"))
    dist = raw.get("distance", {})
    cfg = Config(
        raw=raw,
        name=raw["name"],
        status=raw.get("status", ""),
        model=model,
        root=root,
        executable=_resolve(raw["solver"]["executable"], root),
        timeout_s=float(raw["solver"].get("timeout_s", 3600)),
        setup_template=_resolve(raw["templates"]["setup"], root),
        model_template=_resolve(raw["templates"]["model"], root),
        setup_overrides=raw.get("setup_overrides") or {},
        model_overrides=raw.get("model_overrides") or {},
        observed=_resolve(raw["observed"], root),
        priors=_parse_priors(raw["parameters"]),
        derived=_parse_derived(raw.get("derived") or {}),
        constraints=_parse_constraints(raw.get("constraints") or ()),
        fixed={k: float(v) for k, v in (raw.get("fixed") or {}).items()},
        alignment=dist.get("alignment", "exact"),
        divisor=dist.get("divisor", "n_compared"),
        abc=raw.get("abc", {}),
        sampler=raw.get("sampler", {}),
        output_dir=_resolve(out, root),
        scratch_dir=_resolve(raw["scratch_dir"], root) if raw.get("scratch_dir") else None,
        keep_failed=int(raw.get("keep_failed_evals", 20)),
        solver_keys=tuple(solver.get("keys", SOLVER_KEYS.get(model, ()))),
        ini_locations={**INI_LOCATION, **{k: tuple(v) for k, v in (solver.get("ini_locations") or {}).items()}},
        extra_args=tuple(str(a) for a in solver.get("extra_args", ())),
        bprime_rule=bprime_rule,
        cfl_kappa=float(solver.get("cfl_kappa", CFL_KAPPA[bprime_rule])),
    )
    check_config(cfg)
    return cfg


def check_config(cfg: Config) -> None:
    """Fail early on inconsistent configurations (missing values, files, keys)."""
    if cfg.alignment not in ALIGNMENTS or cfg.divisor not in DIVISORS:
        raise ValueError(f"distance.alignment in {ALIGNMENTS}, distance.divisor in {DIVISORS}")
    names = [p.name for p in cfg.priors] + [d.name for d in cfg.derived] + list(cfg.fixed)
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"defined more than once: {sorted(dupes)}")
    known = set(names) | {p.sampled_name for p in cfg.priors}
    missing = [k for k in cfg.solver_keys if k not in known]
    if missing:
        raise ValueError(f"solver values not provided by parameters/derived/fixed: {missing}")
    for d in cfg.derived:
        if not set(d.of) <= known:
            raise ValueError(f"derived {d.name} depends on unknown {sorted(set(d.of) - known)}")
    for c in cfg.constraints:
        if c.quantity not in known:
            raise ValueError(f"constraint on unknown quantity {c.quantity}")
    for path in (cfg.executable, cfg.setup_template, cfg.model_template, cfg.observed):
        if not path.exists():
            raise FileNotFoundError(path)
    templates = load_templates(cfg)
    for which, section, key in FORBIDDEN_KEYS:
        if templates[which].has_option(section, key):
            raise ValueError(f"{which} template defines [{section}] {key}, which overrides klog")
    if cfg.alignment == "exact":
        check_timestamps(templates["setup"], observed_times(cfg))


def deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        out[key] = deep_merge(out.get(key) or {}, value) if isinstance(value, Mapping) else value
    return out


def apply_variant(raw: dict[str, Any], variant: str | None) -> dict[str, Any]:
    """Merge ``variants[variant]`` into the configuration and record the choice."""
    variants = raw.pop("variants", None) or {}
    if variant is None:
        variant = raw.get("default_variant") or (next(iter(variants)) if variants else "")
    if variant and variant not in variants:
        raise ValueError(f"unknown variant {variant!r}; available: {sorted(variants)}")
    merged = deep_merge(raw, variants.get(variant, {})) if variant else raw
    merged["variant"] = variant
    return merged


def load_config(path: str | Path, overrides: Sequence[str] = (), root: Path | None = None,
                variant: str | None = None, seed: int | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    if "variant" in raw and "variants" not in raw:  # an already resolved configuration
        variant = raw["variant"]
    else:
        raw = apply_variant(raw, variant)
    if seed is not None:
        raw.setdefault("abc", {})["seed"] = int(seed)
    return build_config(apply_overrides(raw, overrides), root)


# --------------------------------------------------------------------------------------
# Parameters: sampled -> full set (fixed, log-uniform back-transform, derived) -> solver
# --------------------------------------------------------------------------------------


def full_parameters(cfg: Config, sampled: Mapping[str, float]) -> dict[str, float]:
    """All named quantities (sampled, back-transformed, fixed and derived) for one particle."""
    values = {k: float(v) for k, v in sampled.items()}
    for p in cfg.priors:
        if p.kind == "loguniform":
            values[p.name] = 10.0 ** values[p.sampled_name]
    values.update(cfg.fixed)
    for d in cfg.derived:
        values[d.name] = d.value(values)
    return values


def solver_values(cfg: Config, sampled: Mapping[str, float]) -> dict[str, float]:
    full = full_parameters(cfg, sampled)
    return {k: full[k] for k in cfg.solver_keys}


def in_support(cfg: Config, sampled: Mapping[str, float]) -> bool:
    """Inside the box of the sampled coordinates and satisfying every constraint."""
    for p in cfg.priors:
        lo, hi = p.sampled_bounds
        if not lo <= sampled[p.sampled_name] <= hi:
            return False
    if not cfg.constraints:
        return True
    full = full_parameters(cfg, sampled)
    return all(c.holds(full) for c in cfg.constraints)


def draw_prior(cfg: Config, uniform: Callable[[float, float], float]) -> dict[str, float]:
    """One prior draw by rejection from the box (uniform in the sampled coordinates)."""
    for _ in range(1_000_000):
        sampled = {p.sampled_name: uniform(*p.sampled_bounds) for p in cfg.priors}
        if in_support(cfg, sampled):
            return sampled
    raise RuntimeError("prior support has (almost) zero volume")


def make_prior_class() -> type:
    from pyabc.parameters import Parameter
    from pyabc.random_variables import DistributionBase

    class BoxConstrainedPrior(DistributionBase):
        """Uniform in the sampled coordinates on a box, truncated by the configuration's constraints.

        rvs draws by rejection from numpy's global generator (seeded per particle by the sampler);
        pdf is the box density times the support indicator, i.e. the truncated density up to the
        constant 1 / P(constraints), which cancels in the ABC-SMC weights.
        """

        def __init__(self, cfg: Config) -> None:
            self.cfg = cfg
            self.volume = math.prod(p.sampled_bounds[1] - p.sampled_bounds[0] for p in cfg.priors)

        def rvs(self, *args: Any, **kwargs: Any) -> Any:
            return Parameter(draw_prior(self.cfg, np.random.uniform))

        def pdf(self, x: Mapping[str, float]) -> float:
            return 1.0 / self.volume if in_support(self.cfg, x) else 0.0

    return BoxConstrainedPrior


def pyabc_prior(cfg: Config) -> Any:
    return make_prior_class()(cfg)


def prior_sample(cfg: Config, n: int, seed: int = 0) -> pd.DataFrame:
    """Independent prior draws (own generator), e.g. for prior standard deviations."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([draw_prior(cfg, rng.uniform) for _ in range(n)])


def prior_sds(cfg: Config, n_mc: int = 20000) -> np.ndarray:
    """Prior SD of each sampled coordinate: exact for a plain box, Monte Carlo under constraints."""
    if not cfg.constraints:
        return np.array([p.sampled_sd for p in cfg.priors])
    return prior_sample(cfg, n_mc)[cfg.sampled_names].std(ddof=0).to_numpy()


# --------------------------------------------------------------------------------------
# ini files (configparser; no sed)
# --------------------------------------------------------------------------------------


def _new_parser() -> configparser.ConfigParser:
    # Default optionxform lower-cases keys, matching iniparser's case-insensitivity.
    return configparser.ConfigParser(
        comment_prefixes=("#", ";"), inline_comment_prefixes=None, interpolation=None, strict=True
    )


def _strip_inline_comment(value: str) -> str:
    """iniparser semantics: an unquoted value ends at the first ';' or '#'."""
    return re.split(r"[;#]", value, maxsplit=1)[0].strip()


def read_ini(path: Path) -> configparser.ConfigParser:
    parser = _new_parser()
    parser.read_string(path.read_text())
    for section in parser.sections():
        for key, value in parser.items(section):
            parser.set(section, key, _strip_inline_comment(value))
    return parser


def ini_float(value: str) -> float:
    """Parse a number as C's strtod would (a trailing ':' as in ajarte.ini is ignored)."""
    match = NUMBER_PREFIX.match(value)
    if not match:
        raise ValueError(f"not a number: {value!r}")
    return float(match.group(0))


def _apply_section_overrides(parser: configparser.ConfigParser, overrides: Mapping[str, Mapping[str, Any]]) -> None:
    for section, items in overrides.items():
        if not parser.has_section(section):
            parser.add_section(section)
        for key, value in items.items():
            parser.set(section, key, repr(value) if isinstance(value, float) else str(value))


def load_templates(cfg: Config) -> dict[str, configparser.ConfigParser]:
    """Templates with the configuration's setup/model overrides applied."""
    setup, model = read_ini(cfg.setup_template), read_ini(cfg.model_template)
    _apply_section_overrides(setup, cfg.setup_overrides)
    _apply_section_overrides(model, cfg.model_overrides)
    return {"setup": setup, "model": model}


def write_inis(cfg: Config, values: Mapping[str, float], workdir: Path) -> dict[str, Path]:
    """Write both ini files into ``workdir``, then read them back and check every value."""
    inis = load_templates(cfg)
    for name, value in values.items():
        which, section, key = cfg.ini_locations[name]
        if not inis[which].has_option(section, key):
            raise ForwardError(f"template {which} has no [{section}] {key}")
        inis[which].set(section, key, repr(float(value)))
    paths = {which: workdir / f"{which}.ini" for which in inis}
    for which, parser in inis.items():
        with paths[which].open("w") as fh:
            parser.write(fh)
    verify_inis(cfg, paths, values)
    return paths


def verify_inis(cfg: Config, paths: Mapping[str, Path], values: Mapping[str, float]) -> None:
    back = {which: read_ini(p) for which, p in paths.items()}
    for name, value in values.items():
        which, section, key = cfg.ini_locations[name]
        written = float(back[which].get(section, key))
        if written != float(value):
            raise ForwardError(f"ini check failed for {name}: wrote {written!r}, expected {value!r}")


def setup_timestamps(setup: configparser.ConfigParser) -> np.ndarray:
    n = int(ini_float(setup.get("experiment", "nts", fallback="0")))
    return np.array([ini_float(setup.get("experiment", f"ts_{i}")) for i in range(n)])


def check_timestamps(setup: configparser.ConfigParser, t_obs: np.ndarray) -> None:
    """In exact alignment the solver must save at the observed times, and run until the last one."""
    ts = setup_timestamps(setup)
    ts = ts[ts > 0]
    if len(ts) != len(t_obs) or not np.allclose(ts, t_obs, rtol=0, atol=1e-6):
        raise ValueError(f"setup timestamps {ts.tolist()} differ from observed times {t_obs.tolist()}")
    if ini_float(setup.get("experiment", "total_time")) < t_obs[-1]:
        raise ValueError("total_time is shorter than the last observed time")


# --------------------------------------------------------------------------------------
# Observed data
# --------------------------------------------------------------------------------------


def read_observed(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return data[:, 0], data[:, 1]


def observed_times(cfg: Config) -> np.ndarray:
    t, _ = read_observed(cfg.observed)
    return t[t > 0]


def observed_values(cfg: Config) -> np.ndarray:
    t, q = read_observed(cfg.observed)
    return q[t > 0]


# --------------------------------------------------------------------------------------
# Forward run
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class ForwardResult:
    ok: bool
    q: np.ndarray  # Q at the compared (t > 0) observed times; NaN on failure
    q0: float
    t_sim: np.ndarray
    q_sim: np.ndarray
    dt: float
    wall_s: float
    error: str = ""


def solver_command(cfg: Config) -> list[str]:
    return [str(cfg.executable), "-R", ".", "-E", ".", "-e", "setup.ini", "-M", ".", "-m", "model.ini",
            "-O", ".", "-o", "Q.csv", "-l", "-s", *cfg.extra_args]


def call_solver(cfg: Config, workdir: Path) -> None:
    proc = subprocess.run(solver_command(cfg), cwd=workdir, check=True, timeout=cfg.timeout_s,
                          capture_output=True, text=True)
    problems = [line for line in proc.stderr.splitlines()
                if ("ini__get" in line or "ERROR" in line) and not any(k in line for k in OPTIONAL_INI_KEYS)]
    if problems:
        raise ForwardError(f"solver stderr: {' | '.join(problems)[:500]}")


def read_solver_dt(workdir: Path) -> float:
    match = re.search(r"Autosetting dt to\s+([-+0-9.eE]+|nan|inf)", (workdir / "log.txt").read_text())
    return float(match.group(1)) if match else float("nan")


def read_q(workdir: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(workdir / "Q.csv", delimiter=",", skiprows=1, ndmin=2)
    if data.shape[0] == 0 or data.shape[1] < 2 or not np.all(np.isfinite(data)):
        raise ForwardError(f"Q.csv empty or non-finite (shape {data.shape})")
    return data[:, 0], data[:, 1]


def align_exact(t_sim: np.ndarray, q_sim: np.ndarray, t_obs: np.ndarray, dt: float) -> np.ndarray:
    """Fixed solver: one row at t = 0, then exactly one save within dt/2 of each observed time."""
    if len(t_sim) != len(t_obs) + 1:
        raise ForwardError(f"Q.csv has {len(t_sim)} rows, expected {len(t_obs) + 1}")
    tol = 0.5 * dt + 2e-6  # %lf output has six decimals
    gap = np.abs(t_sim[1:] - t_obs)
    if not np.isfinite(dt) or np.any(gap > tol):
        raise ForwardError(f"save times off by up to {gap.max():.6g} s (dt = {dt})")
    return q_sim[1:]


def align_legacy_interp(t_sim: np.ndarray, q_sim: np.ndarray, t_obs: np.ndarray) -> np.ndarray:
    """Historical NN/Ajarte drivers: linear interpolation, left at 0 past the last save (defect kept)."""
    out = np.zeros(len(t_obs))
    j, n = 0, len(t_sim)
    for i, t in enumerate(t_obs):
        while j < n and t_sim[j] < t:
            j += 1
        if j < n:
            out[i] = q_sim[j - 1] + (q_sim[j] - q_sim[j - 1]) / (t_sim[j] - t_sim[j - 1]) * (t - t_sim[j - 1])
    return out


def align_legacy_index(q_sim: np.ndarray, n_obs: int) -> np.ndarray:
    """Historical brick/synthetic BkP drivers: raw rows 1..n of Q.csv."""
    if len(q_sim) < n_obs + 1:
        raise ForwardError(f"Q.csv has {len(q_sim)} rows, expected at least {n_obs + 1}")
    return q_sim[1 : n_obs + 1]


def align(cfg: Config, t_sim: np.ndarray, q_sim: np.ndarray, t_obs: np.ndarray, dt: float) -> np.ndarray:
    if cfg.alignment == "exact":
        return align_exact(t_sim, q_sim, t_obs, dt)
    if cfg.alignment == "legacy_interp":
        return align_legacy_interp(t_sim, q_sim, t_obs)
    return align_legacy_index(q_sim, len(t_obs))


def _failed(t_obs: np.ndarray, wall: float, error: str) -> ForwardResult:
    nan = np.full(len(t_obs), np.nan)
    return ForwardResult(False, nan, float("nan"), np.array([]), np.array([]), float("nan"), wall, error)


def _keep_failed(cfg: Config, workdir: Path, failed_dir: Path | None) -> None:
    if failed_dir is None:
        return
    failed_dir.mkdir(parents=True, exist_ok=True)
    if sum(1 for _ in failed_dir.iterdir()) < cfg.keep_failed:
        shutil.copytree(workdir, failed_dir / workdir.name, dirs_exist_ok=True)


def forward(cfg: Config, values: Mapping[str, float], scratch: Path | None = None,
            failed_dir: Path | None = None, keep_dir: Path | None = None) -> ForwardResult:
    """One solver run for the given solver values; never raises, failures are reported in the result."""
    t_obs = observed_times(cfg)
    start = time.perf_counter()
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="eval_", dir=scratch))
    try:
        write_inis(cfg, values, workdir)
        call_solver(cfg, workdir)
        t_sim, q_sim = read_q(workdir)
        dt = read_solver_dt(workdir)
        q = align(cfg, t_sim, q_sim, t_obs, dt)
        result = ForwardResult(True, q, float(q_sim[0]), t_sim, q_sim, dt, time.perf_counter() - start)
    except (ForwardError, subprocess.SubprocessError, OSError, ValueError) as exc:
        result = _failed(t_obs, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"[:800])
        _keep_failed(cfg, workdir, failed_dir)
    if keep_dir is not None:
        shutil.copytree(workdir, keep_dir, dirs_exist_ok=True)
    shutil.rmtree(workdir, ignore_errors=True)
    return result


def _forward_job(args: tuple[Config, dict[str, float], Path | None]) -> ForwardResult:
    cfg, values, scratch = args
    return forward(cfg, values, scratch)


def forward_many(cfg: Config, values: Sequence[Mapping[str, float]], processes: int,
                 scratch: Path | None = None) -> list[ForwardResult]:
    """Independent forward runs in a process pool (order preserved)."""
    jobs = [(cfg, dict(v), scratch) for v in values]
    if processes <= 1:
        return [_forward_job(j) for j in jobs]
    with cf.ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(_forward_job, jobs))


# --------------------------------------------------------------------------------------
# pyabc model and distance (picklable callables)
# --------------------------------------------------------------------------------------


class ImbibitionModel:
    """pyabc model: sampled parameters -> {"Q": Q at observed times}; logs every evaluation."""

    def __init__(self, cfg: Config, run_dir: Path) -> None:
        self.cfg = cfg
        self.eval_dir = run_dir / "evals"
        self.failed_dir = run_dir / "failed_evals"
        self.scratch = cfg.scratch_dir or (run_dir / "scratch")
        # Resume support: `forward_cache` lists evals/ folders of earlier attempts of the same run (same configuration
        # and seed). The deterministic sampler re-proposes exactly the same parameters, so a logged evaluation is
        # served from the log instead of re-running the (deterministic) solver: the resumed run is bit-identical.
        self.cache_dirs = [Path(p).expanduser() for p in (cfg.raw.get("forward_cache") or [])]
        self._cache: dict[str, dict[str, Any]] | None = None

    @staticmethod
    def _key(sampled: Mapping[str, float]) -> str:
        return json.dumps({k: float(sampled[k]) for k in sorted(sampled)})

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self._cache is None:
            self._cache = {}
            for d in self.cache_dirs:
                for f in sorted(d.glob("evals_*.jsonl")):
                    for line in f.read_text().splitlines():
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:   # line truncated by an interruption
                            continue
                        if "q" in rec:                   # logs written before Q was recorded cannot be replayed
                            self._cache[self._key(rec["params"])] = rec
        return self._cache

    def __call__(self, sampled: Mapping[str, float]) -> dict[str, Any]:
        if self.cache_dirs:
            rec = self._load_cache().get(self._key(sampled))
            if rec is not None:
                q = np.array(rec["q"], dtype=float)
                self._log(sampled, ForwardResult(bool(rec["ok"]), q, float(rec["q0"]), np.array([]), np.array([]),
                                                 rec["dt"], 0.0, rec["error"]), cached=True)
                return {"Q": q, "Q0": float(rec["q0"])}
        values = solver_values(self.cfg, sampled)
        result = forward(self.cfg, values, self.scratch, self.failed_dir)
        self._log(sampled, result)
        return {"Q": result.q, "Q0": result.q0}

    def _log(self, sampled: Mapping[str, float], result: ForwardResult, cached: bool = False) -> None:
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        # q and q0 are logged at full precision (json uses repr: exact round trip) so that the log can be replayed
        record = {"end": time.time(), "wall_s": round(result.wall_s, 4), "ok": result.ok, "dt": result.dt,
                  "error": result.error, "params": {k: float(v) for k, v in sampled.items()},
                  "q": [float(x) for x in np.asarray(result.q, float)], "q0": float(result.q0)}
        if cached:
            record["cached"] = True
        with (self.eval_dir / f"evals_{os.getpid()}.jsonl").open("a") as fh:
            fh.write(json.dumps(record) + "\n")


class RelativeSquaredDistance:
    """d = sum_k ((Q_sim,k - Q_obs,k) / Q_obs,k)^2 / D over compared points (t > 0).

    D = number of compared points (agreed choice), or that number plus one (historical runs).
    Non-finite simulated values give d = inf.
    """

    def __init__(self, divisor: str = "n_compared", key: str = "Q") -> None:
        self.divisor, self.key = divisor, key

    def __call__(self, x: Mapping[str, Any], x0: Mapping[str, Any]) -> float:
        return relative_squared_distance(np.asarray(x[self.key], float), np.asarray(x0[self.key], float),
                                         self.divisor)


def relative_squared_distance(q_sim: np.ndarray, q_obs: np.ndarray, divisor: str) -> float:
    if q_sim.shape != q_obs.shape or not np.all(np.isfinite(q_sim)):
        return float("inf")
    n = len(q_obs) + (1 if divisor == "n_compared_plus_one" else 0)
    return float(np.sum(((q_sim - q_obs) / q_obs) ** 2) / n)


# --------------------------------------------------------------------------------------
# Provenance and run metadata
# --------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        res = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else ""

    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def cpu_model() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment_info(cfg: Config) -> dict[str, Any]:
    import pyabc
    import scipy

    return {
        "host": socket.gethostname(), "platform": platform.platform(), "cpu": cpu_model(),
        "n_cpu": os.cpu_count(), "python": sys.version.split()[0], "pyabc": pyabc.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        "git": git_info(cfg.root), "solver": str(cfg.executable), "solver_sha256": sha256(cfg.executable),
        "solver_build": solver_build_info(cfg.executable),
        "driver_sha256": sha256(Path(__file__)),
        "sampler_sha256": sha256(Path(__file__).with_name("deterministic_sampler.py")),
    }


def solver_build_info(executable: Path) -> dict[str, Any]:
    """Build record written next to the binary by abc/build_solvers.sh (flags, compiler, commit)."""
    path = executable.with_name(executable.name + ".build.json")
    if not path.exists():
        return {"note": f"no build record {path.name}; flags unknown"}
    info = json.loads(path.read_text())
    info["sha256_matches_record"] = info.get("sha256") == sha256(executable)
    return info


def effective_sample_size(w: np.ndarray) -> float:
    w = np.asarray(w, float) / np.sum(w)
    return float(1.0 / np.sum(w**2))


def population_table(history: Any) -> pd.DataFrame:
    """Per population: epsilon, forward runs, acceptance rate, ESS, end time and duration."""
    pops = history.get_all_populations().sort_values("t").reset_index(drop=True)
    pops["population_end_time"] = pd.to_datetime(pops["population_end_time"])
    pops["acceptance_rate"] = np.where(pops["t"] >= 0, pops["particles"] / pops["samples"].replace(0, np.nan), np.nan)
    pops["ess"] = [effective_sample_size(history.get_weighted_distances(t=int(t))["w"]) if t >= 0 else np.nan
                   for t in pops["t"]]
    start = pd.to_datetime(history.get_abc().start_time)
    prev = pops["population_end_time"].shift(1).fillna(start)
    pops["duration_s"] = (pops["population_end_time"] - prev).dt.total_seconds()
    return pops


def eval_log_summary(run_dir: Path) -> dict[str, Any]:
    records = []
    for f in sorted((run_dir / "evals").glob("evals_*.jsonl")):
        records += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    failures = [r for r in records if not r["ok"]]
    if not records:
        return {"forward_runs_logged": 0, "failures": 0, "failure_messages": [], "wall_s_median": None,
                "wall_s_max": None, "cpu_hours": 0.0}
    walls = np.array([r["wall_s"] for r in records])
    return {"forward_runs_logged": len(records), "failures": len(failures),
            "failure_messages": sorted({r["error"].split(":")[0] for r in failures}),
            "wall_s_median": float(np.nanmedian(walls)), "wall_s_max": float(np.nanmax(walls)),
            "cpu_hours": float(np.nansum(walls) / 3600)}


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))


def run_metadata(cfg: Config, run_dir: Path, seed: int, start: float, end: float | None,
                 history: Any | None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": cfg.name, "status": cfg.status, "config": cfg.raw, "seed": seed,
        "seed_note": "master seed of numpy/random in the main process; pyabc worker processes reseed "
                     "from OS entropy, so a run is reproducible only statistically",
        "environment": environment_info(cfg),
        "start": dtm.datetime.fromtimestamp(start).isoformat(),
        "end": dtm.datetime.fromtimestamp(end).isoformat() if end else None,
        "wall_time_h": (end - start) / 3600 if end else None,
        "evaluations": eval_log_summary(run_dir),
    }
    if history is not None:
        meta["populations"] = population_table(history).to_dict(orient="records")
        meta["total_forward_runs_pyabc"] = int(history.total_nr_simulations)
    return meta


# --------------------------------------------------------------------------------------
# Subcommand: run
# --------------------------------------------------------------------------------------


def make_epsilon(spec: Mapping[str, Any]) -> Any:
    import pyabc

    initial = spec.get("initial", "from_sample")
    initial = float("inf") if initial in ("inf", float("inf")) else initial
    return pyabc.QuantileEpsilon(initial_epsilon=initial, alpha=float(spec.get("alpha", 0.5)),
                                 weighted=bool(spec.get("weighted", True)))


def make_sampler(spec: Mapping[str, Any], seed: int, n_procs_file: Path | None = None) -> Any:
    """``deterministic`` (default; seed-reproducible, any number of processes), ``multicore_eval`` (pyabc's
    original, not reproducible) or ``single_core``."""
    from pyabc.sampler import MulticoreEvalParallelSampler, SingleCoreSampler

    kind = spec.get("kind", "deterministic")
    n_procs = int(spec.get("n_procs", os.cpu_count() or 1))
    if kind == "single_core":
        return SingleCoreSampler()
    if kind == "multicore_eval":
        return MulticoreEvalParallelSampler(n_procs=n_procs)
    from deterministic_sampler import DeterministicMulticoreEvalParallelSampler

    return DeterministicMulticoreEvalParallelSampler(master_seed=seed, n_procs=n_procs,
                                                     n_procs_file=str(n_procs_file) if n_procs_file else None)


def make_abc(cfg: Config, run_dir: Path, seed: int) -> Any:
    import pyabc

    a = cfg.abc
    return pyabc.ABCSMC(
        ImbibitionModel(cfg, run_dir), pyabc_prior(cfg), RelativeSquaredDistance(cfg.divisor),
        population_size=int(a.get("population_size", 1000)),
        transitions=pyabc.MultivariateNormalTransition(scaling=float(a.get("kernel_scaling", 1.0))),
        eps=make_epsilon(a.get("epsilon", {})), sampler=make_sampler(cfg.sampler, seed, run_dir / "n_procs"),
    )


@dataclasses.dataclass(frozen=True)
class StoppingRule:
    """Stop after population t when any criterion holds (all evaluated deterministically)."""

    minimum_epsilon: float = 0.0
    max_nr_populations: int = 30
    min_acceptance_rate: float = 0.0
    eps_stall_rel: float = 0.0     # relative decrease of epsilon below which a population "stalls"
    eps_stall_count: int = 2       # consecutive stalled populations needed to stop
    max_walltime_h: float | None = None

    @classmethod
    def from_config(cls, a: Mapping[str, Any]) -> "StoppingRule":
        return cls(float(a.get("minimum_epsilon", 0.0)), int(a.get("max_nr_populations", 30)),
                   float(a.get("min_acceptance_rate", 0.0)), float(a.get("eps_stall_rel", 0.0)),
                   int(a.get("eps_stall_count", 2)), a.get("max_walltime_h"))

    def reason(self, eps: Sequence[float], acceptance_rate: float, t: int, elapsed_h: float) -> str:
        """Why to stop after population t (eps[k] = epsilon of population k), or '' to continue."""
        if eps[t] <= self.minimum_epsilon:
            return f"epsilon {eps[t]:.6g} <= minimum_epsilon {self.minimum_epsilon:g}"
        if acceptance_rate < self.min_acceptance_rate:
            return f"acceptance rate {acceptance_rate:.6g} < {self.min_acceptance_rate:g}"
        if self.eps_stall_rel > 0 and t >= self.eps_stall_count:
            window = eps[t - self.eps_stall_count : t + 1]
            if all(np.isfinite(window)):
                rel = [(window[k] - window[k + 1]) / window[k] for k in range(self.eps_stall_count)]
                if all(r < self.eps_stall_rel for r in rel):
                    return (f"epsilon stalled: relative decreases {', '.join(f'{r:.4f}' for r in rel)} "
                            f"< {self.eps_stall_rel:g} for {self.eps_stall_count} consecutive populations")
        if t + 1 >= self.max_nr_populations:
            return f"maximum number of populations ({self.max_nr_populations}) reached"
        if self.max_walltime_h and elapsed_h >= self.max_walltime_h:
            return f"wall time {elapsed_h:.2f} h >= {self.max_walltime_h} h"
        return ""


def run_generations(abc: Any, rule: StoppingRule) -> str:
    """pyabc's ``run`` loop with our stopping rule; returns the reason for stopping.

    The minimum acceptance rate is also passed to pyabc, which computes the cap
    population_size / rate evaluations per generation; the cap is enforced only if the sampler's
    ``check_max_eval`` is True, which pyabc's multicore samplers leave False by default and
    ``make_sampler`` does not set. In all production runs, therefore, a generation runs until
    population_size particles are accepted, and the minimum acceptance rate acts only through
    ``StoppingRule.reason`` after the generation (criterion (ii) of the manuscript). Noted on
    6 Dec 2026 (EO agreed); behaviour deliberately unchanged, so that the runs remain reproducible.
    """
    start = time.time()
    t = abc.initialize_components_before_run(
        minimum_epsilon=0.0, max_nr_populations=rule.max_nr_populations,
        min_acceptance_rate=rule.min_acceptance_rate, max_total_nr_simulations=np.inf,
        max_walltime=None, min_eps_diff=0.0)
    try:
        while True:
            ret = abc.run_generation(t=t)
            if not ret["successful"]:
                return (f"population {t} not completed: fewer than population_size accepted within "
                        f"population_size / min_acceptance_rate evaluations (acceptance rate < "
                        f"{rule.min_acceptance_rate:g})")
            eps = abc.history.get_all_populations().sort_values("t")
            eps = eps.loc[eps.t >= 0, "epsilon"].to_numpy(float)
            reason = rule.reason(eps, ret["acceptance_rate"], t, (time.time() - start) / 3600)
            if reason:
                return reason
            t += 1
    finally:
        abc.history.done(end_time=dtm.datetime.now())
        abc.sampler.stop()


def prepare_run_dir(cfg: Config) -> Path:
    run_dir = cfg.output_dir
    if (run_dir / "abc.db").exists():
        raise FileExistsError(f"{run_dir / 'abc.db'} exists; choose another output_dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg.raw, sort_keys=False))
    for which, src in (("setup", cfg.setup_template), ("model", cfg.model_template)):
        shutil.copy2(src, run_dir / f"template_{which}.ini")
    shutil.copy2(cfg.observed, run_dir / "observed.csv")
    return run_dir


def cmd_run(cfg: Config) -> None:
    seed = cfg.abc.get("seed")
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
        cfg.raw.setdefault("abc", {})["seed"] = seed
    seed = int(seed)
    run_dir = prepare_run_dir(cfg)
    # number of worker processes, re-read every generation (results do not depend on it)
    (run_dir / "n_procs").write_text(f"{int(cfg.sampler.get('n_procs', os.cpu_count() or 1))}\n")
    np.random.seed(seed)  # the main process draws nothing else, but keep it seeded
    random.seed(seed)
    start = time.time()
    write_json(run_dir / "run_metadata.json", run_metadata(cfg, run_dir, seed, start, None, None))
    abc = make_abc(cfg, run_dir, seed)
    abc.new("sqlite:///" + str(run_dir / "abc.db"), {"Q": observed_values(cfg)},
            meta_info={"name": cfg.name, "status": cfg.status, "seed": seed, "variant": cfg.raw.get("variant"),
                       "config": json.dumps(cfg.raw, default=str)})
    LOG.info("run %s: output in %s, seed %d", cfg.name, run_dir, seed)
    reason = run_generations(abc, StoppingRule.from_config(cfg.abc))
    LOG.info("run %s stopped: %s", cfg.name, reason)
    meta = run_metadata(cfg, run_dir, seed, start, time.time(), abc.history)
    meta["stop_reason"] = reason
    write_json(run_dir / "run_metadata.json", meta)
    shutil.rmtree(cfg.scratch_dir or (run_dir / "scratch"), ignore_errors=True)
    LOG.info("run %s finished after %d populations", cfg.name, abc.history.max_t + 1)


# --------------------------------------------------------------------------------------
# Weighted statistics
# --------------------------------------------------------------------------------------


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Midpoint rule on normalised weights (as in the published tables)."""
    order = np.argsort(x)
    x, w = np.asarray(x, float)[order], np.asarray(w, float)[order] / np.sum(w)
    return float(np.interp(q, np.cumsum(w) - 0.5 * w, x))


def weighted_cov(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = w / w.sum()
    Xc = X - w @ X
    return (Xc * w[:, None]).T @ Xc


def cov_to_corr(C: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def weighted_ranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mid-ranks in [0, 1]: cumulative weight below plus half the weight of ties."""
    w = w / w.sum()
    ranks = np.empty(len(x))
    for value in np.unique(x):
        tie = x == value
        ranks[tie] = w[x < value].sum() + 0.5 * w[tie].sum()
    return ranks


def signed_eigen(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenpairs sorted by decreasing eigenvalue; each vector's largest |loading| made positive."""
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    signs = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(vecs.shape[1])])
    return vals, vecs * signs


def pca_table(C: np.ndarray, names: Sequence[str], label: str) -> pd.DataFrame:
    vals, vecs = signed_eigen(C)
    df = pd.DataFrame(vecs.T, columns=list(names))
    df.insert(0, "explained_ratio", vals / vals.sum())
    df.insert(0, "eigenvalue", vals)
    df.insert(0, "component", [f"PC{i + 1}" for i in range(len(vals))])
    df.insert(0, "scaling", label)
    return df


# --------------------------------------------------------------------------------------
# Subcommands: status and post
# --------------------------------------------------------------------------------------


def open_history(db: Path) -> Any:
    import pyabc

    return pyabc.History("sqlite:///" + str(db))


def final_population(history: Any, cfg: Config, t: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    df, w = history.get_distribution(m=0, t=history.max_t if t is None else t)
    df = df[[n for n in cfg.sampled_names if n in df.columns]]
    full = pd.DataFrame([full_parameters(cfg, row) for row in df.to_dict(orient="records")], index=df.index)
    return full, np.asarray(w, float)


def summary_table(full: pd.DataFrame, w: np.ndarray, cfg: Config) -> pd.DataFrame:
    bounds = {p.name: (p.low, p.high) for p in cfg.priors}
    bounds.update({p.sampled_name: p.sampled_bounds for p in cfg.priors})
    bounds.update({c.quantity: (c.low, c.high) for c in cfg.constraints})
    rows = []
    for name in full.columns:
        x = full[name].to_numpy()
        mean = float(np.sum(w * x) / w.sum())
        lo, hi = bounds.get(name, (np.nan, np.nan))
        q025, q975 = weighted_quantile(x, w, 0.025), weighted_quantile(x, w, 0.975)
        span = hi - lo
        rows.append({
            "parameter": name, "median": weighted_quantile(x, w, 0.5), "q2.5": q025, "q97.5": q975,
            "mean": mean, "sd": float(np.sqrt(np.sum(w * (x - mean) ** 2) / w.sum())),
            "prior_low": lo, "prior_high": hi,
            "near_bound": bool(np.isfinite(span) and (q025 - lo < 0.02 * span or hi - q975 < 0.02 * span)),
        })
    return pd.DataFrame(rows)


def correlation_tables(full: pd.DataFrame, w: np.ndarray, names: Sequence[str]) -> dict[str, pd.DataFrame]:
    X = full[list(names)].to_numpy()
    R = np.column_stack([weighted_ranks(X[:, j], w) for j in range(X.shape[1])])
    return {
        "pearson": pd.DataFrame(cov_to_corr(weighted_cov(X, w)), index=names, columns=names),
        "spearman": pd.DataFrame(cov_to_corr(weighted_cov(R, w)), index=names, columns=names),
    }


def pca_tables(full: pd.DataFrame, w: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Weighted PCA in the sampled coordinates, scaled by prior SD and by posterior SD."""
    names = cfg.sampled_names
    C = weighted_cov(full[names].to_numpy(), w)
    s_prior = prior_sds(cfg)
    prior_scaled = C / np.outer(s_prior, s_prior)
    return pd.concat([pca_table(prior_scaled, names, "prior_sd"),
                      pca_table(cov_to_corr(C), names, "posterior_sd")], ignore_index=True)


def log_coordinates(cfg: Config, log_names: Sequence[str]) -> list[tuple[str, str, bool]]:
    """PCA coordinates (label, quantity, natural log?): the sampled coordinates, with each quantity of
    ``log_names`` taken as ln(quantity); a ratio-derived quantity (e.g. n0 = p / b) replaces its numerator,
    so that the coordinates remain a one-to-one transform of the sampled ones."""
    coords = [(n, n, False) for n in cfg.sampled_names]
    index = {n: i for i, n in enumerate(cfg.sampled_names)}
    ratio = {d.name: d for d in cfg.derived if d.kind == "ratio"}
    for q in log_names:
        if q in index:
            i = index[q]
        elif q in ratio and ratio[q].of[0] in index:
            i = index.pop(ratio[q].of[0])
            index[q] = i
        else:
            raise ValueError(f"--pca-log: {q} is neither a sampled coordinate nor a ratio of one")
        coords[i] = (f"ln_{q}", q, True)
    return coords


def coordinate_matrix(df: pd.DataFrame, coords: Sequence[tuple[str, str, bool]]) -> np.ndarray:
    return np.column_stack([np.log(df[q].to_numpy(float)) if is_log else df[q].to_numpy(float)
                            for _, q, is_log in coords])


def pca_log_tables(full: pd.DataFrame, w: np.ndarray, cfg: Config, log_names: Sequence[str],
                   n_mc: int = 20000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted PCA in coordinates with selected quantities in natural log (prior SDs by Monte Carlo)."""
    coords = log_coordinates(cfg, log_names)
    labels = [c[0] for c in coords]
    prior = prior_sample(cfg, n_mc)
    prior_full = pd.DataFrame([full_parameters(cfg, r) for r in prior.to_dict(orient="records")])
    s_prior = coordinate_matrix(prior_full, coords).std(axis=0)
    C = weighted_cov(coordinate_matrix(full, coords), w)
    table = pd.concat([pca_table(C / np.outer(s_prior, s_prior), labels, "prior_sd"),
                       pca_table(cov_to_corr(C), labels, "posterior_sd")], ignore_index=True)
    meta = pd.DataFrame({"coordinate": labels, "quantity": [c[1] for c in coords],
                         "natural_log": [c[2] for c in coords], "prior_sd": s_prior})
    return table, meta


def n0b_summary(full: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    if not {"n0", "b"} <= set(full.columns):
        return pd.DataFrame()
    prod = full["n0"] * full["b"]
    rows = []
    for name, x in (("n0", full["n0"]), ("b", full["b"]), ("n0*b", prod)):
        x = x.to_numpy()
        mean = float(np.sum(w * x) / w.sum())
        sd = float(np.sqrt(np.sum(w * (x - mean) ** 2) / w.sum()))
        rows.append({"quantity": name, "median": weighted_quantile(x, w, 0.5), "q2.5": weighted_quantile(x, w, 0.025),
                     "q97.5": weighted_quantile(x, w, 0.975), "cv": sd / mean})
    logs = np.column_stack([np.log(full["n0"]), np.log(full["b"])])
    rows.append({"quantity": "corr(log n0, log b)", "median": cov_to_corr(weighted_cov(logs, w))[0, 1]})
    return pd.DataFrame(rows)


def latex_escape(s: Any) -> str:
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def to_latex_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline",
             " & ".join(latex_escape(c) for c in cols) + r" \\", r"\hline"]
    lines += [" & ".join(latex_escape(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def settings_table(cfg: Config, history: Any, pops: pd.DataFrame, meta: Mapping[str, Any]) -> pd.DataFrame:
    inis = load_templates(cfg)
    setup, model = inis["setup"], inis["model"]
    a = cfg.abc
    t_max = int(history.max_t)
    eps_spec = a.get("epsilon", {})
    rows = [
        ("model", cfg.model),
        ("status", cfg.status),
        ("specimen height L [cm]", setup.get("geometry", "height")),
        ("source (sponge) height h0 [cm]", setup.get("geometry", "sponge_height")),
        ("dz [cm]", model.get("discretisation", "dz")),
        ("dt [s]", model.get("discretisation", "dt") + " (0 = automatic, CFL-based)"),
        ("total time T [s]", setup.get("experiment", "total_time")),
        ("relative humidity [%]", setup.get("experiment", "relative_humidity")),
        ("observed points (t > 0)", len(observed_times(cfg))),
        ("priors", "; ".join(f"{p.name} {p.kind}({p.low:g}, {p.high:g})" for p in cfg.priors)),
        ("derived", "; ".join(f"{d.name} = {d.factor:g}*{d.of[0]}/{d.of[1]}" if d.kind == "ratio" else
                              f"{d.name} = {d.offset:g} + {d.factor:g}*({'+'.join(d.of)})" for d in cfg.derived)),
        ("fixed", "; ".join(f"{k} = {v:g}" for k, v in cfg.fixed.items())),
        ("distance", f"relative squared error, divisor {cfg.divisor}, alignment {cfg.alignment}"),
        ("population size", a.get("population_size", 1000)),
        ("epsilon schedule", f"weighted quantile alpha = {eps_spec.get('alpha', 0.5)}, "
                             f"initial {eps_spec.get('initial', 'from_sample')}"),
        ("minimum epsilon", a.get("minimum_epsilon")),
        ("min acceptance rate", a.get("min_acceptance_rate")),
        ("max populations", a.get("max_nr_populations")),
        ("epsilon stall rule", f"relative decrease < {a.get('eps_stall_rel', 0)} for {a.get('eps_stall_count', 2)} "
                               "consecutive populations" if a.get("eps_stall_rel") else "none"),
        ("constraints", "; ".join(f"{c.low:g} <= {c.quantity} <= {c.high:g}" for c in cfg.constraints)),
        ("theta_ext", setup.get("experiment", "theta_ext", fallback="SVD(T) * RH / 100")),
        ("stop reason", meta.get("stop_reason", "n/a")),
        ("kernel", f"multivariate normal, Silverman bandwidth, scaling {a.get('kernel_scaling', 1.0)}"),
        ("sampler", f"{cfg.sampler.get('kind', 'deterministic')}, {cfg.sampler.get('n_procs')} processes"),
        ("populations run", t_max + 1),
        ("final epsilon", f"{float(pops.loc[pops.t == t_max, 'epsilon'].iloc[0]):.4g}"),
        ("final ESS", f"{float(pops.loc[pops.t == t_max, 'ess'].iloc[0]):.0f}"),
        ("forward runs", int(pops["samples"].sum())),
        ("wall time [h]", f"{meta['wall_time_h']:.2f}" if meta.get("wall_time_h") else "n/a"),
        ("host", meta.get("environment", {}).get("host", "n/a")),
        ("seed", meta.get("seed", "n/a")),
    ]
    return pd.DataFrame(rows, columns=["setting", "value"])


def predictive(cfg: Config, full: pd.DataFrame, w: np.ndarray, n: int, processes: int, seed: int,
               scratch: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Posterior predictive bands from n weighted resamples, plus the marginal-median curve."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(full), size=n, replace=True, p=w / w.sum())
    keys = cfg.solver_keys
    values = [{k: float(full.iloc[i][k]) for k in keys} for i in idx]
    medians = {k: weighted_quantile(full[k].to_numpy(), w, 0.5) for k in keys}
    results = forward_many(cfg, values + [medians], processes, scratch)
    runs, median_run = results[:-1], results[-1]
    Q = np.vstack([r.q for r in runs if r.ok])
    t_obs, q_obs = observed_times(cfg), observed_values(cfg)
    bands = pd.DataFrame({"t": t_obs, "observed": q_obs, "q2.5": np.quantile(Q, 0.025, axis=0),
                          "q50": np.quantile(Q, 0.5, axis=0), "q97.5": np.quantile(Q, 0.975, axis=0),
                          "marginal_median_run": median_run.q})
    runs_df = pd.DataFrame(Q, columns=[f"t={t:g}" for t in t_obs])
    runs_df.insert(0, "particle_index", [int(i) for i, r in zip(idx, runs) if r.ok])
    return bands, runs_df


def read_meta(run_dir: Path | None) -> dict[str, Any]:
    path = run_dir / "run_metadata.json" if run_dir else None
    return json.loads(path.read_text()) if path and path.exists() else {}


def cmd_status(db: Path) -> None:
    pops = population_table(open_history(db))
    cols = ["t", "epsilon", "samples", "particles", "acceptance_rate", "ess", "duration_s", "population_end_time"]
    print(pops[cols].to_string(index=False))


def cmd_post(cfg: Config, db: Path, out: Path, n_pred: int, processes: int, seed: int,
             run_dir: Path | None, pca_log: Sequence[str] = ()) -> None:
    out.mkdir(parents=True, exist_ok=True)
    history = open_history(db)
    full, w = final_population(history, cfg)
    pops = population_table(history)
    pops.to_csv(out / "populations.csv", index=False)
    summary_table(full, w, cfg).to_csv(out / "posterior_summary.csv", index=False)
    names = cfg.sampled_names + [n for n in full.columns if n not in cfg.sampled_names]
    for kind, table in correlation_tables(full, w, names).items():
        table.to_csv(out / f"correlation_{kind}.csv")
    pca_tables(full, w, cfg).to_csv(out / "pca.csv", index=False)
    if pca_log:
        table, coords = pca_log_tables(full, w, cfg, pca_log)
        table.to_csv(out / "pca_log.csv", index=False)
        coords.to_csv(out / "pca_log_coordinates.csv", index=False)
    n0b_summary(full, w).to_csv(out / "n0b_summary.csv", index=False)
    settings = settings_table(cfg, history, pops, read_meta(run_dir))
    settings.to_csv(out / "settings.csv", index=False)
    (out / "settings.tex").write_text(to_latex_table(settings))
    write_json(out / "post_metadata.json", {
        "db": str(db), "db_sha256": sha256(db), "config": cfg.name, "variant": cfg.raw.get("variant"),
        "t_final": int(history.max_t), "predictive_runs": n_pred, "predictive_seed": seed,
        "pca_log": list(pca_log),
        "pca_prior_sd_mc": "exact uniform SDs" if not cfg.constraints else "Monte Carlo, 20000 draws, seed 0",
        "environment": environment_info(cfg), "created": dtm.datetime.now().isoformat()})
    if n_pred > 0:
        bands, runs = predictive(cfg, full, w, n_pred, processes, seed, out / "scratch")
        bands.to_csv(out / "predictive_bands.csv", index=False)
        runs.to_csv(out / "predictive_runs.csv", index=False)
        shutil.rmtree(out / "scratch", ignore_errors=True)
    LOG.info("post-processing written to %s", out)


def compare_histories(db1: Path, db2: Path) -> dict[str, Any]:
    """Bit-level comparison of two runs: epsilons, evaluation counts, and per population the
    parameters, weights and distances of the accepted particles (in stored order)."""
    h1, h2 = open_history(db1), open_history(db2)
    p1, p2 = population_table(h1), population_table(h2)
    report: dict[str, Any] = {
        "populations": [int(h1.max_t) + 1, int(h2.max_t) + 1],
        "epsilons_identical": p1["epsilon"].tolist() == p2["epsilon"].tolist(),
        "evaluations_identical": p1["samples"].tolist() == p2["samples"].tolist(),
        "evaluations": [p1["samples"].tolist(), p2["samples"].tolist()],
        "populations_identical": [],
    }
    for t in range(min(h1.max_t, h2.max_t) + 1):
        d1, w1 = h1.get_distribution(m=0, t=t)
        d2, w2 = h2.get_distribution(m=0, t=t)
        r1, r2 = h1.get_weighted_distances(t=t), h2.get_weighted_distances(t=t)
        same = (list(d1.columns) == list(d2.columns) and d1.shape == d2.shape
                and np.array_equal(d1.to_numpy(), d2.to_numpy()) and np.array_equal(w1, w2)
                and np.array_equal(r1["distance"].to_numpy(), r2["distance"].to_numpy()))
        report["populations_identical"].append(bool(same))
    report["identical"] = bool(report["populations"][0] == report["populations"][1]
                               and report["epsilons_identical"] and report["evaluations_identical"]
                               and all(report["populations_identical"]))
    return report


def run_summaries(cfg: Config, db: Path) -> pd.DataFrame:
    """Per quantity of the final population: weighted mean, median, 2.5/97.5% quantiles, SD, and the
    Monte Carlo standard errors of the mean (sd / sqrt(ESS)) and of the median (sqrt(pi/2) sd / sqrt(ESS))."""
    history = open_history(db)
    full, w = final_population(history, cfg)
    ess = effective_sample_size(w)
    rows = []
    for name in full.columns:
        x = full[name].to_numpy(float)
        mean = float(np.sum(w * x) / w.sum())
        sd = float(np.sqrt(np.sum(w * (x - mean) ** 2) / w.sum()))
        rows.append({"quantity": name, "mean": mean, "median": weighted_quantile(x, w, 0.5),
                     "q2.5": weighted_quantile(x, w, 0.025), "q97.5": weighted_quantile(x, w, 0.975), "sd": sd,
                     "ess": ess, "mc_se_mean": sd / math.sqrt(ess),
                     "mc_se_median": math.sqrt(math.pi / 2) * sd / math.sqrt(ess)})
    return pd.DataFrame(rows)


def replicate_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    """Across-seed spread of each summary against the mean within-run Monte Carlo error.

    A ratio across-seed SD / within-run MC SE well above 1 means that the seed-to-seed variability
    exceeds what a single run's particle approximation predicts (e.g. different stopping populations,
    multimodality or a slowly converging tolerance), so that replicates are needed to quantify it."""
    rows = []
    for name, g in per_run.groupby("quantity", sort=False):
        for summary, mc in (("mean", "mc_se_mean"), ("median", "mc_se_median"), ("q2.5", None), ("q97.5", None)):
            across = float(g[summary].std(ddof=1)) if len(g) > 1 else float("nan")
            within = float(g[mc].mean()) if mc else float("nan")
            rows.append({"quantity": name, "summary": summary, "n_runs": len(g),
                         "across_seed_mean": float(g[summary].mean()), "across_seed_sd": across,
                         "within_run_mc_se": within, "ratio_across_over_within": across / within if mc else float("nan")})
    return pd.DataFrame(rows)


def cmd_replicates(run_dirs: Sequence[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tables, meta = [], []
    for d in run_dirs:
        cfg = load_config(d / "config.resolved.yaml")
        t = run_summaries(cfg, d / "abc.db")
        t.insert(0, "run", d.name)
        t.insert(1, "seed", cfg.abc.get("seed"))
        tables.append(t)
        m = read_meta(d)
        meta.append({"run": d.name, "config": cfg.name, "variant": cfg.raw.get("variant"), "seed": cfg.abc.get("seed"),
                     "populations": int(open_history(d / "abc.db").max_t) + 1, "stop_reason": m.get("stop_reason")})
    if len({(m["config"], m["variant"]) for m in meta}) > 1:
        LOG.warning("replicates of different configurations/variants: %s", sorted({(m["config"], m["variant"]) for m in meta}))
    per_run = pd.concat(tables, ignore_index=True)
    per_run.to_csv(out / "replicates_per_run.csv", index=False)
    replicate_summary(per_run).to_csv(out / "replicates_summary.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "replicates_runs.csv", index=False)
    LOG.info("replicate summary of %d runs written to %s", len(run_dirs), out)


def cmd_compare(db1: Path, db2: Path, out: Path | None) -> None:
    report = compare_histories(db1, db2)
    report["dbs"] = [str(db1), str(db2)]
    if out is not None:
        write_json(out, report)
    print(json.dumps(report, indent=2))


# --------------------------------------------------------------------------------------
# Subcommand: simulate
# --------------------------------------------------------------------------------------


def parse_assignments(items: Iterable[str]) -> dict[str, float]:
    pairs = (item.split("=", 1) for item in items)
    return {k.strip(): float(v) for k, v in pairs}


def sampled_from_named(cfg: Config, named: Mapping[str, float]) -> dict[str, float]:
    """Accept either physical names (c) or sampled names (log10_c) for log-uniform parameters."""
    sampled = {}
    for p in cfg.priors:
        if p.sampled_name in named:
            sampled[p.sampled_name] = named[p.sampled_name]
        elif p.name in named:
            sampled[p.sampled_name] = math.log10(named[p.name]) if p.kind == "loguniform" else named[p.name]
        else:
            raise ValueError(f"missing value for parameter {p.name}")
    return sampled


def cmd_simulate(cfg: Config, named: Mapping[str, float], out: Path, noise_sd: float, seed: int,
                 keep_dir: Path | None) -> None:
    sampled = sampled_from_named(cfg, named)
    values = solver_values(cfg, sampled)
    result = forward(cfg, values, keep_dir=keep_dir)
    if not result.ok:
        raise ForwardError(result.error)
    rng = np.random.default_rng(seed)
    q = result.q * (1.0 + noise_sd * rng.standard_normal(len(result.q))) if noise_sd > 0 else result.q
    t_obs = observed_times(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, np.column_stack([np.r_[0.0, t_obs], np.r_[0.0, q]]), delimiter=",",
               header="t, Q", fmt="%.10g")
    sidecar = {"config": cfg.name, "parameters": full_parameters(cfg, sampled), "solver_values": values,
               "noise": {"kind": "multiplicative Gaussian", "sd": noise_sd, "seed": seed},
               "q0_simulated": result.q0, "dt": result.dt, "times": "taken from " + str(cfg.observed),
               "templates": {"setup": str(cfg.setup_template), "model": str(cfg.model_template)},
               "setup_overrides": cfg.setup_overrides, "model_overrides": cfg.model_overrides,
               "environment": environment_info(cfg), "created": dtm.datetime.now().isoformat()}
    write_json(out.with_suffix(".json"), sidecar)
    LOG.info("synthetic data written to %s", out)


# --------------------------------------------------------------------------------------
# Subcommand: validate (re-simulate stored particles of a published database)
# --------------------------------------------------------------------------------------


def stored_particles(history: Any) -> pd.DataFrame:
    pop = history.get_population(t=history.max_t)
    rows = []
    for p in pop.particles:
        rows.append({"params": dict(p.parameter), "distance": float(p.distance),
                     "sumstat": np.asarray(next(iter(p.sum_stat.values())), float)})
    return pd.DataFrame(rows)


def compare_particle(cfg: Config, row: Mapping[str, Any], res: ForwardResult, q_obs: np.ndarray) -> dict[str, Any]:
    stored = row["sumstat"][-len(q_obs):]  # legacy vectors carry the t = 0 entry first
    d_new = relative_squared_distance(res.q, q_obs, cfg.divisor)
    return {**{k: v for k, v in row["params"].items()}, "ok": res.ok, "error": res.error,
            "max_abs_dQ": float(np.max(np.abs(res.q - stored))),
            "max_rel_dQ": float(np.max(np.abs(res.q - stored) / np.abs(stored))),
            "d_stored": row["distance"], "d_resim": d_new, "rel_dd": abs(d_new - row["distance"]) / row["distance"],
            "Q_last_stored": float(stored[-1]), "Q_last_resim": float(res.q[-1])}


def cmd_validate(cfg: Config, db: Path, n: int, processes: int, seed: int, out: Path,
                 override: Mapping[str, float], tag: str = "") -> pd.DataFrame:
    history = open_history(db)
    obs_db = np.asarray(next(iter(history.observed_sum_stat().values())), float)
    q_obs = observed_values(cfg)
    obs_gap = float(np.max(np.abs(obs_db[-len(q_obs):] - q_obs)))
    particles = stored_particles(history)
    pick = np.random.default_rng(seed).choice(len(particles), size=min(n, len(particles)), replace=False)
    rows = particles.iloc[np.sort(pick)].to_dict(orient="records")
    values = [{**solver_values(cfg, r["params"]), **override} for r in rows]
    results = forward_many(cfg, values, processes, out / "scratch")
    table = pd.DataFrame([compare_particle(cfg, r, res, q_obs) for r, res in zip(rows, results)])
    out.mkdir(parents=True, exist_ok=True)
    stem = "_".join(["validate", cfg.name] + ([tag] if tag else []) + [f"{k}{v:g}" for k, v in override.items()])
    table.to_csv(out / f"{stem}.csv", index=False)
    summary = {"config": cfg.name, "tag": tag, "db": str(db), "n": len(table), "override": dict(override),
               "setup_template": str(cfg.setup_template), "model_template": str(cfg.model_template),
               "observed_max_abs_gap_db_vs_file": obs_gap, "failures": int((~table.ok).sum()),
               "max_rel_dQ": float(table.max_rel_dQ.max()), "median_rel_dQ": float(table.max_rel_dQ.median()),
               "max_rel_dd": float(table.rel_dd.max()), "median_rel_dd": float(table.rel_dd.median()),
               "solver_sha256": sha256(cfg.executable)}
    write_json(out / f"{stem}.json", summary)
    shutil.rmtree(out / "scratch", ignore_errors=True)
    print(json.dumps(summary, indent=2))
    return table


# --------------------------------------------------------------------------------------
# Subcommand: cost (CFL-driven cost across the prior box)
# --------------------------------------------------------------------------------------


def bkp_bprime_max(a: float, b: float, c: float, alpha: float, gamma: float, mu: float) -> float:
    """Replica of the 0.001-step search for max B' in loadModelConfiguration_BkP (src/params.c)."""
    if b <= a:
        return float("nan")  # degenerate corner (a = b)
    expo, add = gamma - alpha - 1.0, 2.0 * a - alpha * b

    def shape(x: float) -> float:
        try:
            return math.pow(x - a, expo) / math.pow(b - a, gamma) * (x - b) * (x * (alpha - 2.0) + add)
        except ValueError:
            return float("nan")

    x, y = a - 0.001, -1.0
    while True:
        prev = y
        x += 0.001
        y = shape(x)
        if not (x <= b and y >= prev):
            break
    try:  # as in C, a search that starts below a (a < 0.001, rounding) yields NaN: the solver then fails
        return c / mu / math.pow(b - a, gamma) * math.pow(x - a, expo) * (x - b) * (x * (alpha - 2.0) + add)
    except ValueError:
        return float("nan")


def predicted_steps(cfg: Config, values: Mapping[str, float]) -> float:
    """Number of time steps x cells, proportional to the forward-run cost (automatic dt only)."""
    inis = load_templates(cfg)
    setup, model = inis["setup"], inis["model"]
    dz, height = ini_float(model.get("discretisation", "dz")), ini_float(setup.get("geometry", "height"))
    total = ini_float(setup.get("experiment", "total_time"))
    if cfg.bprime_rule == "NN":
        bmax = values["c"]
    else:
        mu = ini_float(setup.get("material", "liquid_viscosity"))
        bmax = bkp_bprime_max(values["a"], values["b"], values["c"], values["alpha"], values["gamma"], mu)
    dt = 0.5 * cfg.cfl_kappa * values["n0"] / bmax * dz * dz
    return total / dt * int(height / dz)


def box_points(cfg: Config) -> dict[str, dict[str, float]]:
    """Centre, centre with every log-uniform (scale) parameter at its upper bound, and all corners."""
    bounds = [p.sampled_bounds for p in cfg.priors]
    centre = {p.sampled_name: 0.5 * sum(p.sampled_bounds) for p in cfg.priors}
    scale_max = {**centre, **{p.sampled_name: p.sampled_bounds[1] for p in cfg.priors if p.kind == "loguniform"}}
    points = {"centre": centre, "scale_max_centre": scale_max}
    for mask in range(2 ** len(bounds)):
        points[f"corner{mask}"] = {p.sampled_name: bounds[i][(mask >> i) & 1] for i, p in enumerate(cfg.priors)}
    return points


def prior_cost_quantiles(cfg: Config, n_mc: int, seed: int = 0) -> dict[str, float]:
    """Monte Carlo distribution of the predicted cost under the prior (steps x cells)."""
    rng = np.random.default_rng(seed)
    draws = [{p.sampled_name: rng.uniform(*p.sampled_bounds) for p in cfg.priors} for _ in range(n_mc)]
    cost = np.array([predicted_steps(cfg, solver_values(cfg, d)) for d in draws])
    cost = cost[np.isfinite(cost)]
    return {f"q{q:g}": float(np.quantile(cost, q / 100)) for q in (50, 90, 99, 99.9)} | {"max": float(cost.max())}


def cmd_cost(cfg: Config, n_time: int, processes: int, out: Path | None, n_mc: int = 2000) -> pd.DataFrame:
    rows = [{"point": name, **sampled, "steps_x_cells": predicted_steps(cfg, solver_values(cfg, sampled))}
            for name, sampled in box_points(cfg).items()]
    df = pd.DataFrame(rows)
    mc = prior_cost_quantiles(cfg, n_mc)
    df["relative_to_prior_median"] = df.steps_x_cells / mc["q50"]
    df = df.sort_values("steps_x_cells", ascending=False).reset_index(drop=True)
    if n_time >= 0:
        fixed_points = df[df.point.isin(["centre", "scale_max_centre"])]
        chosen = pd.concat([df.head(n_time), fixed_points]).drop_duplicates("point")
        res = forward_many(cfg, [solver_values(cfg, r) for r in chosen[cfg.sampled_names].to_dict("records")],
                           processes)
        df["measured_wall_s"], df["ok"] = np.nan, ""
        df.loc[chosen.index, "measured_wall_s"] = [r.wall_s for r in res]
        df.loc[chosen.index, "ok"] = [str(r.ok) for r in res]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        write_json(out.with_suffix(".json"), {"prior_cost_quantiles": mc, "n_mc": n_mc})
    shown = df[df.index.isin(range(max(n_time, 5))) | df.point.isin(["centre", "scale_max_centre"])]
    print(shown.to_string(index=False))
    print("prior cost quantiles relative to the prior median:",
          {k: round(v / mc["q50"], 2) for k, v in mc.items()}, f"(median {mc['q50']:.3g} steps x cells)")
    return df


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("config", type=Path, help="YAML configuration")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a configuration entry, e.g. sampler.n_procs=16 (repeatable)")
        p.add_argument("--root", type=Path, default=None, help="repository root for relative paths")
        p.add_argument("--variant", default=None, help="entry of the configuration's `variants` block")
        return p

    p = with_config(sub.add_parser("run", help="run an ABC-SMC calibration"))
    p.add_argument("--seed", type=int, default=None, help="master seed (overrides abc.seed)")

    p = sub.add_parser("status", help="population table of a database or run directory")
    p.add_argument("target", type=Path)

    p = sub.add_parser("replicates", help="across-seed spread vs within-run Monte Carlo error of the summaries")
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("compare", help="bit-level comparison of two runs (reproducibility test)")
    p.add_argument("target1", type=Path)
    p.add_argument("target2", type=Path)
    p.add_argument("--out", type=Path, default=None)

    p = sub.add_parser("post", help="posterior summaries, PCA, correlations, predictive bands, settings")
    p.add_argument("target", type=Path, help="run directory (with abc.db, config.resolved.yaml) or a .db")
    p.add_argument("--config", type=Path, default=None, help="configuration (required for a bare .db)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--predictive", type=int, default=200, help="resampled particles for predictive bands (0: skip)")
    p.add_argument("--pca-log", nargs="*", default=[], metavar="NAME",
                   help="also write pca_log.csv with these quantities in natural-log coordinates, e.g. n0 b "
                        "(a ratio-derived n0 = p/b replaces p)")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=12345)

    p = with_config(sub.add_parser("simulate", help="single forward run, optionally with noise -> dataset"))
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--noise-sd", type=float, default=0.0, help="SD of multiplicative Gaussian noise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-dir", type=Path, default=None, help="keep the solver inputs and outputs here")

    p = with_config(sub.add_parser("validate", help="re-simulate particles of a published database"))
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("validation"))
    p.add_argument("--override", action="append", default=[], metavar="NAME=VALUE",
                   help="force a solver value, e.g. n0=0.2851 (diagnostic)")
    p.add_argument("--tag", default="", help="label added to the output file names")

    p = with_config(sub.add_parser("cost", help="predicted and measured forward cost over the prior box"))
    p.add_argument("--time", type=int, default=-1,
                   help="time the N most expensive corners plus the centre and scale_max_centre (-1: no timing)")
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--mc", type=int, default=2000, help="prior draws for the cost distribution")
    p.add_argument("--out", type=Path, default=None)
    return ap


def _post_inputs(args: argparse.Namespace) -> tuple[Config, Path, Path | None, Path]:
    target: Path = args.target
    run_dir = target if target.is_dir() else None
    db = target / "abc.db" if run_dir else target
    cfg_path = args.config or (run_dir / "config.resolved.yaml" if run_dir else None)
    if cfg_path is None:
        raise SystemExit("post on a bare .db needs --config")
    cfg = load_config(cfg_path, args.set, args.root)
    out = args.out or ((run_dir or db.parent) / "post")
    return cfg, db, run_dir, out


def main(argv: Sequence[str] | None = None) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)  # pyabc logs through its own handlers
    args = parser().parse_args(argv)
    if args.command == "status":
        cmd_status(args.target / "abc.db" if args.target.is_dir() else args.target)
        return
    if args.command == "replicates":
        cmd_replicates(args.run_dirs, args.out)
        return
    if args.command == "compare":
        dbs = [t / "abc.db" if t.is_dir() else t for t in (args.target1, args.target2)]
        cmd_compare(dbs[0], dbs[1], args.out)
        return
    if args.command == "post":
        cfg, db, run_dir, out = _post_inputs(args)
        cmd_post(cfg, db, out, args.predictive, args.processes, args.seed, run_dir, args.pca_log)
        return
    cfg = load_config(args.config, args.set, args.root, args.variant, getattr(args, "seed", None)
                      if args.command == "run" else None)
    if args.command == "run":
        cmd_run(cfg)
    elif args.command == "simulate":
        cmd_simulate(cfg, parse_assignments(args.param), args.out, args.noise_sd, args.seed, args.keep_dir)
    elif args.command == "validate":
        cmd_validate(cfg, args.db, args.n, args.processes, args.seed, args.out, parse_assignments(args.override),
                     args.tag)
    elif args.command == "cost":
        cmd_cost(cfg, args.time, args.processes, args.out, args.mc)


if __name__ == "__main__":
    main()
