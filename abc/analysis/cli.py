#!/usr/bin/env python3
"""Analysis and figure pipeline for the ABC-SMC imbibition calibrations.

Run by path (the folder name ``abc`` shadows the standard-library module)::

    python abc/analysis/cli.py figures     RUN_DIR [RUN_DIR ...] --out OUT
    python abc/analysis/cli.py sensitivity RUN_DIR --solver-dir APP --out OUT
    python abc/analysis/cli.py refinement  CONFIG --param a=... --solver BIN --out OUT
    python abc/analysis/cli.py specimens   --out OUT

See ``abc/analysis/README.md``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ABC = Path(__file__).resolve().parent.parent
if str(_ABC) not in sys.path:
    sys.path.insert(0, str(_ABC))


def _run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override an entry of config.resolved.yaml (driver syntax), repeatable")
    p.add_argument("--root", type=Path, default=None, help="repository root for relative paths (default: this repo)")
    p.add_argument("--solver", type=Path, default=None, help="solver binary to use instead of the configured one")
    p.add_argument("--solver-dir", type=Path, default=None,
                   help="folder with locally built binaries, looked up by the configured executable's file name")
    p.add_argument("--repo-templates", action="store_true",
                   help="use the repository templates/observed data instead of the copies in the run directory")
    p.add_argument("--log", nargs="*", default=[], metavar="PARAM",
                   help="analyse these uniform-prior parameters in natural-log coordinates (e.g. n0 b)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    ncpu = max(1, (os.cpu_count() or 2) - 2)

    p = sub.add_parser("figures", help="pair plots, evolution, PCA, predictive bands, ridge, diagnostics, tables")
    p.add_argument("runs", nargs="+", type=Path, help="run directories (abc.db, config.resolved.yaml, run_metadata.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", nargs="*", default=None, help="labels of the runs (default: config name)")
    _run_options(p)
    p.add_argument("--truth", action="append", default=[], metavar="NAME=VALUE",
                   help="true values (synthetic); default: the observed file's JSON sidecar, if any")
    p.add_argument("--limits", choices=("posterior", "prior"), default="posterior", help="pair-plot axis limits")
    p.add_argument("--predictive", type=int, default=-1,
                   help="N > 0: resample N particles and run the solver locally; -1 (default): use "
                        "RUN_DIR/post/predictive_runs.csv if present; 0: skip")
    p.add_argument("--specimens", type=Path, default=None, help="specimen CSV (default: by material)")
    p.add_argument("--replicates", choices=("name", "all", "none"), default="name",
                   help="group runs as replicates by config name without a _seedN/_repN suffix, all together, or not")
    p.add_argument("--processes", type=int, default=ncpu)
    p.add_argument("--seed", type=int, default=20261127)

    p = sub.add_parser("sensitivity", help="FD Jacobians at posterior particles: Brun indices, GN Hessian, angles")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    _run_options(p)
    p.add_argument("--k", type=int, default=30, help="weighted posterior particles (resampled with replacement)")
    p.add_argument("--step", type=float, default=0.01, help="FD step as a fraction of the prior SD")
    p.add_argument("--step-check", type=float, nargs="*", default=[0.003, 0.03],
                   help="further steps evaluated at the first particles to check the FD step (empty: skip)")
    p.add_argument("--step-check-particles", type=int, default=2)
    p.add_argument("--processes", type=int, default=ncpu)
    p.add_argument("--seed", type=int, default=20261127)

    p = sub.add_parser("refinement", help="grid-refinement study at a parameter vector")
    p.add_argument("config", type=Path, help="YAML configuration (driver format), e.g. a run's config.resolved.yaml")
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", required=True,
                   help="either all solver values (e.g. gamma) or the sampled parameters (e.g. eta, log10_c or c)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--solver", type=Path, default=None)
    p.add_argument("--dz", type=float, nargs="+", default=[0.05, 0.025, 0.0125])
    p.add_argument("--run", type=Path, default=None, help="run directory whose final epsilon is the comparison")
    p.add_argument("--epsilon", type=float, default=None, help="comparison tolerance (overrides --run)")
    p.add_argument("--processes", type=int, default=3)

    p = sub.add_parser("specimens", help="individual specimen curves and between-specimen CV")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brick", type=Path, default=None)
    p.add_argument("--ajarte", type=Path, default=None)
    p.add_argument("--epsilon", action="append", default=[], metavar="MATERIAL=EPS",
                   help="final tolerances to compare with the RMS between-specimen CV (e.g. ajarte=5.7e-4)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "figures":
        from analysis.figures import run_figures

        run_figures(args)
    elif args.command == "sensitivity":
        from analysis.sensitivity import run_sensitivity

        run_sensitivity(args)
    elif args.command == "refinement":
        from analysis.refinement import run_refinement

        run_refinement(args)
    elif args.command == "specimens":
        from analysis.specimens import run_specimens

        run_specimens(args)


if __name__ == "__main__":
    main()
