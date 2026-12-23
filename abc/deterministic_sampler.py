"""Seed-deterministic multicore evaluation-parallel sampler for pyabc 0.12.17.

pyabc's ``MulticoreEvalParallelSampler`` reseeds every worker from OS entropy and lets the
assignment of particle ids to workers depend on timing, so a run cannot be repeated.
Its bookkeeping is otherwise deterministic: ids are handed out in increasing order, every
started evaluation completes, and the first ``n`` accepted particles *by id* are kept.

This sampler keeps that bookkeeping and removes the two sources of non-determinism:

- before evaluating particle ``i`` of generation ``t``, numpy's global generator and Python's
  ``random`` are seeded from ``SeedSequence([master_seed, t + 1, i])``, so the proposal (prior or
  kernel draw) of every id is a function of (master seed, t, id) only;
- ``nr_evaluations_`` is ``1 + max(id)`` over the kept particles (not the number of started
  evaluations, which includes a timing-dependent overshoot), and an evaluation budget
  (``max_eval``), when enabled by ``check_max_eval`` (False by default, and in all production runs), is
  enforced on ids, so acceptance rates and the stopping rules are deterministic.

As a consequence, the accepted population, its weights and distances, the epsilon schedule and
the evaluation counts do not depend on the number of processes (see
``rebuttal/runs/reproducibility_test.md``).
The number of processes may therefore change between generations: if ``n_procs_file`` is given,
it is re-read at the start of every generation (a positive integer; otherwise ``n_procs`` is used).
"""

from __future__ import annotations

import random
from ctypes import c_longlong
from multiprocessing import Process, Queue, Value
from pathlib import Path
from typing import Any, Callable

import cloudpickle as pickle
import numpy as np
from pyabc.sampler import MulticoreEvalParallelSampler
from pyabc.sampler.multicorebase import get_if_worker_healthy

DONE = "Done"


def seed_particle(master_seed: int, t: int, particle_id: int) -> None:
    """Seed numpy's global RandomState and ``random`` for one particle evaluation."""
    state = np.random.SeedSequence([int(master_seed), int(t) + 1, int(particle_id)]).generate_state(4)
    np.random.seed(state)
    random.seed(int(state[0]))


def _claim_id(n_eval: Any, check_max_eval: bool, max_eval: float) -> int | None:
    with n_eval.get_lock():
        particle_id = n_eval.value
        if check_max_eval and particle_id >= max_eval:
            return None
        n_eval.value += 1
    return particle_id


def _work(simulate_one: Callable | bytes, queue: Queue, n_eval: Any, n_acc: Any, n: int,
          check_max_eval: bool, max_eval: float, all_accepted: bool, sample_factory: Callable,
          master_seed: int, t: int) -> None:
    if isinstance(simulate_one, bytes):
        simulate_one = pickle.loads(simulate_one)
    sample = sample_factory()
    while n_acc.value < n and (not all_accepted or n_eval.value < n):
        particle_id = _claim_id(n_eval, check_max_eval, max_eval)
        if particle_id is None:
            break
        seed_particle(master_seed, t, particle_id)
        new_sim = simulate_one()
        sample.append(new_sim)
        if new_sim.accepted:
            with n_acc.get_lock():
                n_acc.value += 1
            queue.put((particle_id, sample))
            sample = sample_factory()
    queue.put(DONE)


class DeterministicMulticoreEvalParallelSampler(MulticoreEvalParallelSampler):
    """``MulticoreEvalParallelSampler`` whose results depend on (master seed, t, id) only."""

    def __init__(self, master_seed: int, n_procs: int | None = None, n_procs_file: str | None = None,
                 **kwargs: Any) -> None:
        self.n_procs_file = Path(n_procs_file) if n_procs_file else None  # before super(), which logs n_procs
        super().__init__(n_procs=n_procs, **kwargs)
        self.master_seed = int(master_seed)

    @property
    def n_procs(self) -> int:
        if self.n_procs_file is not None:
            try:
                value = int(self.n_procs_file.read_text().strip())
                if value > 0:
                    return value
            except (OSError, ValueError):
                pass
        return super().n_procs

    def sample_until_n_accepted(self, n, simulate_one, t, *, max_eval=np.inf, all_accepted=False,
                                ana_vars=None):  # noqa: ARG002 (signature of pyabc)
        n_eval, n_acc, queue = Value(c_longlong, 0), Value(c_longlong, 0), Queue()
        payload = pickle.dumps(simulate_one) if self.pickle else simulate_one
        args = (payload, queue, n_eval, n_acc, n, self.check_max_eval, max_eval, all_accepted,
                self._create_empty_sample, self.master_seed, t)
        processes = [Process(target=_work, args=args, daemon=self.daemon) for _ in range(self.n_procs)]
        for proc in processes:
            proc.start()
        id_results, n_done = [], 0
        while n_done < len(processes):
            val = get_if_worker_healthy(processes, queue)
            if val == DONE:
                n_done += 1
            else:
                id_results.append(val)
        for proc in processes:
            proc.join()

        id_results.sort(key=lambda x: x[0])
        kept = id_results[:n]
        sample = self._create_empty_sample()
        for _, result in kept:
            sample += result
        if len(kept) < n:
            sample.ok = False
            # every id below the budget was evaluated, and no other
            self.nr_evaluations_ = int(min(n_eval.value, max_eval))
        else:
            self.nr_evaluations_ = 1 + kept[-1][0]
        return sample
