#!/usr/bin/env bash
# Reproduce the figures and tables of the manuscript from the seed-1 runs (see Data in README.md), or repeat a calibration.
#
#   ./reproduce.sh build                    build the two solvers (app/*.sim, with a build record each)
#   ./reproduce.sh figures                  regenerate figures and tables into results/reproduced/ (about 10-20 min)
#   ./reproduce.sh check                    compare the CSV tables in results/reproduced/ with results/reference/
#   ./reproduce.sh quick [N]                repeat the first N (default 3) populations of the Ajarte NN calibration,
#                                           seed 1, and compare them with the stored run (a few minutes)
#   ./reproduce.sh run CONFIG VARIANT SEED  full calibration, e.g. ./reproduce.sh run ajarte_NN vap 1 (into runs_out/)
#
# Environment: PY    Python with the packages of abc/requirements-lock.txt (default: python3)
#              PROCS processes for the forward runs (default: all CPUs; results do not depend on it)
#              ARCH  value of -march for the solvers (default: x86-64 on x86-64 machines, native elsewhere)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
PROCS=${PROCS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
OUT=results/reproduced
A=abc/analysis/cli.py

need_solvers() {
  [ -x app/water_1D_NNo_noseed_incl.sim ] && [ -x app/water_1D_BkPB_noseed.sim ] \
    || { echo "solvers not built: run ./reproduce.sh build first" >&2; exit 1; }
}

build() {
  if [ -z "${ARCH:-}" ]; then
    case "$(uname -m)" in x86_64|amd64) ARCH=x86-64 ;; *) ARCH=native ;; esac
  fi
  abc/build_solvers.sh . "$ARCH"
}

case_figures() {  # CASE RUN LABEL: summaries, correlations, PCA, pair plots, evolution, predictive bands (seed 1)
  echo "== $1"
  $PY $A figures "runs/$2" --out "$OUT/$1/figures" --solver-dir app --predictive 200 --log p b \
      --labels "$3" --replicates none --processes "$PROCS"
}

figures() {
  need_solvers
  case_figures ajarte_NN      ajarte_NN_vap_s1      vap_s1
  case_figures ajarte_BkPB    ajarte_BkPB_vap_s1    s1
  case_figures brick_NN_h03   brick_NN_h03_vap_s1   s1
  case_figures brick_BkPB_h03 brick_BkPB_h03_vap_s1 s1
  case_figures brick_NN       brick_NN_vap_s1       s1
  case_figures brick_BkPB     brick_BkPB_vap_s1     s1
  for m in NN BkPB; do
    for v in nominal_clean nominal_noise01 nominal_noise05; do
      case_figures "synthetic_${m}_$v" "synthetic_${m}_${v}_s1" s1
    done
  done
  echo "== figures and tables across calibrations"
  $PY scripts/porosity_figure.py --runs runs --out $OUT/porosity/FigPorosity.pdf
  $PY scripts/bprime_figure.py --runs runs --out $OUT/bprime
  $PY scripts/correlation_tables.py --base $OUT --out $OUT/correlations/correlation_tables.tex
  $PY scripts/tradeoff_figure.py --clean runs --noisy runs --out $OUT/synthetic/FigSyn_tradeoff.pdf
  for m in NN BkPB; do
    label=$m; [ "$m" = BkPB ] && label=BkP
    $PY scripts/synthetic_predictive_figure.py --model "$label" --out "$OUT/synthetic/FigSyn_predictive_$label.pdf" \
        sigma0=$OUT/synthetic_${m}_nominal_clean/figures/s1/predictive_bands.csv \
        sigma1=$OUT/synthetic_${m}_nominal_noise01/figures/s1/predictive_bands.csv \
        sigma5=$OUT/synthetic_${m}_nominal_noise05/figures/s1/predictive_bands.csv
  done
  $PY scripts/synthetic_table.py --runs runs --out $OUT/synthetic
  $PY scripts/intervals_appendix.py $OUT/synthetic/table_intervals.tex > $OUT/synthetic/table_intervals_appendix.tex
  echo "outputs in $OUT; compare with ./reproduce.sh check"
}

quick() {
  need_solvers
  local n=${1:-3} r=runs_out/quick_ajarte_NN_vap_s1
  rm -rf "$r"
  $PY abc/imbibition_abc.py run abc/configs/ajarte_NN.yaml --variant vap --seed 1 \
      --set abc.max_nr_populations="$n" --set output_dir="$r" --set sampler.n_procs="$PROCS"
  $PY abc/imbibition_abc.py compare runs/ajarte_NN_vap_s1 "$r" --out "$r/compare.json" > /dev/null
  $PY - "$r/compare.json" "$n" <<'PY'
import json, sys
rep, n = json.load(open(sys.argv[1])), int(sys.argv[2])
same = rep["populations_identical"][:n]
ev = [e[:n + 1] for e in rep["evaluations"]]  # the first row is the prior population (t = -1)
print(f"populations 0..{n - 1}: identical to the stored run: {same}; evaluations stored {ev[0]}, repeated {ev[1]}")
if len(same) == n and all(same) and ev[0] == ev[1]:
    print("PASS: bit-identical (same seed, same populations, weights, distances and evaluation counts)")
else:
    print("NOT bit-identical. This is expected unless the solver is built with gcc 11.4 and -march=x86-64 on an "
          "x86-64 Linux machine (the binaries of the paper); elsewhere the last bits of the "
          "solver outputs differ and the populations agree statistically only.")
PY
}

case "${1:-help}" in
  build)   build ;;
  figures) figures ;;
  check)   $PY scripts/compare_outputs.py results/reference $OUT ;;
  quick)   quick "${2:-3}" ;;
  run)     need_solvers; $PY abc/imbibition_abc.py run "abc/configs/$2.yaml" --variant "$3" --seed "$4" \
               --set sampler.n_procs="$PROCS" ;;
  *)       sed -n '2,15p' "$0" ;;
esac
