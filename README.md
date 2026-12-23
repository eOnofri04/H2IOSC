# H2IOSC: imbibition models and their Bayesian calibration

[![DH 2025 (ABC)](https://img.shields.io/badge/DOI-10.2312/dh.20253258-blue)](https://doi.org/10.2312/dh.20253258)
[![DH 2025 (StoneVerse)](https://img.shields.io/badge/DOI-10.2312/DH.20253236-blue)](https://doi.org/10.2312/DH.20253236)
[![arXiv (WRC)](https://img.shields.io/badge/arXiv-2602.23932-b31b1b)](https://arxiv.org/abs/2602.23932)
[![arXiv (ABC)](https://img.shields.io/badge/arXiv-2603.29859-b31b1b)](https://arxiv.org/abs/2603.29859)
[![StoneVerse](https://img.shields.io/badge/WebSite-stoneverse.iac.cnr.it-f2ba49)](https://stoneverse.iac.cnr.it)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-lightgrey.svg)](LICENSE)

This repository holds the forward solvers for capillary imbibition in porous media and the ABC–SMC calibration framework developed within the H2IOSC project, which can also be used through the **StoneVerse** platform (<https://stoneverse.iac.cnr.it>).
It is the code repository of the papers
> **Estimating Cultural Heritage Processes Using Approximate Bayesian Computation**  
> by _Paola Stolfi, [Elia Onofri](https://www.eliaonofri.it), and Gabriella Bretti_  
> _Digital Heritage 2025_, The Eurographics Association, [doi:10.2312/dh.20253258](https://doi.org/10.2312/dh.20253258)

> **StoneVerse: Models and Methods in Cultural Heritage. The Open-Science Platform for Reproducible Modelling of Stone Decay**  
> by _[Elia Onofri](https://www.eliaonofri.it), Sofia Bizzarro, Sandro Tassa, Michela Czech, and Gabriella Bretti_  
> _Digital Heritage 2025_, The Eurographics Association, [doi:10.2312/DH.20253236](https://doi.org/10.2312/DH.20253236)

and of the preprints
> **Structural Identifiability and Comparative Calibration of Water Retention Curves for Imbibition in Porous Media**  
> by _Gabriella Bretti, Maurizio Ceseri, [Elia Onofri](https://www.eliaonofri.it), and Matteo Paoluzzi_  
> [arXiv:2602.23932](https://arxiv.org/abs/2602.23932)

> **Bayesian Methods for the Identification of Model Parameters for Water Transport in Porous Media**  
> by _Paola Stolfi, [Elia Onofri](https://www.eliaonofri.it), and Gabriella Bretti_  
> [arXiv:2603.29859](https://arxiv.org/abs/2603.29859)

_Note._ The current release, tag `ewc-r1`, contains the code of the latter preprint; the versions of the code used for the Digital Heritage papers and for the former preprint are available from the authors upon request.


## Table of Contents

1. [Overview](#overview)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Data](#data)
6. [License](#license)
7. [Citation](#citation)
8. [Acknowledgments](#acknowledgments)


## Overview

Water imbibition in a stone specimen is modelled by a nonlinear diffusion equation for the volumetric water content, with a saturated source at the bottom and a Robin exchange with the environment at the top.
Two forward solvers are provided: the Natalini–Nitsch (NN) model on a vertex-centred grid, and the BkP model in a cell-centred conservative form; both are explicit finite-difference schemes written in C, configured through `ini` files.

The parameters of either model are calibrated against measured imbibition curves by Approximate Bayesian Computation with Sequential Monte Carlo (ABC–SMC, built on pyABC).
A seed-deterministic sampler makes every calibration bit-reproducible for a given seed and binary, independently of the number of processes; the post-processing produces posterior summaries, correlations, principal components, predictive bands, a finite-difference sensitivity check and a grid-refinement study.


## Repository layout

```
├── src/, target/, Makefile    # forward solvers: water_1D_NNo.c (NN), water_1D_BkPB.c (BkP)
├── iniparser/                 # bundled iniparser library (MIT licence)
├── app/, bin/                 # build outputs (executables .sim, objects .o)
├── data/
│   ├── experimentalSetup/     # solver templates: experimental set-up
│   └── modelConfiguration/    # solver templates: model configuration
├── abc/
│   ├── imbibition_abc.py      # ABC-SMC driver (run, status, compare, replicates, post, simulate, validate, cost)
│   ├── deterministic_sampler.py
│   ├── analysis/              # post-processing (cli.py figures, sensitivity, refinement, specimens)
│   ├── configs/               # one configuration per calibration of arXiv:2603.29859
│   ├── build_solvers.sh       # solver build with recorded flags
│   └── requirements-lock.txt  # pinned Python environment of the production runs
├── scripts/                   # figure and table scripts combining several calibrations
├── reproduce.sh               # build, figures and tables, checks, calibrations
├── LICENSE                    # GPL-3.0 licence
└── README.md                  # this file
```


## Installation

- A C compiler (arXiv:2603.29859 used gcc 11.4.0), `make` and CMake; on macOS, the Homebrew packages `argp-standalone` and `libomp` (the Makefile expects `argp-standalone` 1.5.0 under `/opt/homebrew/Cellar`).
- Python ≥ 3.10 with the packages of `abc/requirements-lock.txt` (pyabc 0.12.17, numpy, scipy, pandas, matplotlib, PyYAML).

```sh
python3 -m venv venv && venv/bin/pip install -r abc/requirements-lock.txt
export PY=venv/bin/python
./reproduce.sh build        # app/water_1D_NNo_noseed_incl.sim, app/water_1D_BkPB_noseed.sim (+ build records)
```

Run the driver by path (`python abc/imbibition_abc.py …`): the folder name `abc` shadows the standard-library module, so `python -m` does not work.


## Usage

`./reproduce.sh build` works from this repository alone; the other subcommands (`figures`, `check`, `quick`, `run`) need the data and the calibrations described in [*Data*](#data).

```sh
./reproduce.sh run brick_NN_h03 vap 1        # = $PY abc/imbibition_abc.py run abc/configs/brick_NN_h03.yaml --variant vap --seed 1
```

Each run writes, in `runs_out/<name>_<variant>_s<seed>/`, the database `abc.db`, `config.resolved.yaml`, copies of the templates and of the observed data, `run_metadata.json` and a log of every forward run (`evals/`).
Any configuration entry can be overridden with `--set dotted.key=value` (_e.g._ `--set abc.population_size=200`), and the number of processes (`PROCS`, or `--set sampler.n_procs=N`) does not change the result.

**Bit-reproducibility.**
The sampler seeds every model evaluation from (master seed, population, particle index), so that the populations, weights, distances, tolerances and evaluation counts depend on the seed only, not on timing or on the number of processes.
The solver's floating-point results depend on the binary: the calibrations of arXiv:2603.29859 were run on x86-64 Linux machines with gcc 11.4.0 and `-march=x86-64 -O3` (the default of `./reproduce.sh build` on x86-64), and are bit-identical there; with another compiler or instruction set (_e.g._ arm64), the last bits differ and repeated calibrations agree statistically.

**Method in brief.**
The distance is the mean squared relative error between simulated and observed absorbed water at the observation times; the tolerance schedule is the weighted median of the previous population's distances (`abc.epsilon.alpha = 0.5`); populations have 1000 particles; a run stops when the tolerance decreases by less than 2 % for two consecutive populations, when the acceptance rate falls below 0.005, or after 40 populations.
Porosity is sampled through p = n0·b and b (uniform on a box truncated to the admissible n0), and log-uniform parameters as `log10_<name>`.


## Data

This repository contains code only.
The datasets (`data/dataset/`), the calibrations (`runs/`) and the reference outputs (`results/reference/`) used by `figures`, `check`, `quick` and `run` are not included; they are available from the authors upon reasonable request, and are expected in the repository root.


## License

Copyright (C) 2026 Elia Onofri.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (see `LICENSE`).
It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

The bundled iniparser library (`iniparser/`) is distributed under its own licence (MIT, `iniparser/LICENSE`).


## Citation

If you use this code, please cite it through one of these papers: the first for the models and the forward solvers (StoneVerse), the second for the ABC calibration.

```bibtex
@inproceedings{Onofri_Bizzarro_Tassa_etal_25,
  author    = {Onofri, Elia and Bizzarro, Sofia and Tassa, Sandro and Czech, Michela and Bretti, Gabriella},
  title     = {StoneVerse: Models and Methods in Cultural Heritage. The Open-Science Platform for Reproducible Modelling of Stone Decay},
  booktitle = {Digital Heritage},
  publisher = {The Eurographics Association},
  doi       = {10.2312/DH.20253236},
  year      = {2025}
}

@inproceedings{Stolfi_Onofri_Bretti_25,
  author    = {Stolfi, Paola and Onofri, Elia and Bretti, Gabriella},
  title     = {Estimating Cultural Heritage Processes Using Approximate Bayesian Computation},
  booktitle = {Digital Heritage},
  editor    = {Campana, Stefano and Ferdani, Daniele and Graf, Holger and Guidi, Gabriele and Hegarty, Zackary and Pescarin, Sofia and Remondino, Fabio},
  publisher = {The Eurographics Association},
  isbn      = {978-3-03868-277-6},
  doi       = {10.2312/dh.20253258},
  year      = {2025}
}
```


## Acknowledgments

This work was supported by the PNRR Project H2IOSC, CUP B63C22000730005 (European Union – NextGenerationEU, Mission 4, Component 2, Investment line 3.1), and by the PRIN project MATHPROCULT, Prot. P20228HZWR, CUP B53D23015940001.
