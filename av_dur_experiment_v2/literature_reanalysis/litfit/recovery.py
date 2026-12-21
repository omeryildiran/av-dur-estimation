"""Model recovery on the binary datasets: could each design tell cue switching from causal inference?
For every participant, one synthetic data set is drawn from a model fitted to that participant (same cells and trial
counts), and all three models are refitted to it with the same starts as for the real data.

Usage (from literature_reanalysis/):  python -m litfit.recovery acerbi2018 switching causal
    -> results/<dataset>/recovery/S.._gen-<gen>_fit-<model>.json and recovery_log.txt"""
from __future__ import annotations

import dataclasses
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import engine as E

FIT_MODELS = ("fusion", "causal", "switching")
N_STARTS = 4


def _module(dataset):
    if dataset == "acerbi2018":
        from . import acerbi2018 as M
    elif dataset == "locke2017":
        from . import locke2017 as M
    else:
        raise ValueError(dataset)
    return M


def units(dataset):
    M = _module(dataset)
    if dataset == "acerbi2018":
        return [(s,) for s in M.SUBJECTS]
    return [(s, ses) for s in M.SUBJECTS for ses in M.SESSIONS]


def _tag(unit):
    return f"S{unit[0]:02d}" if len(unit) == 1 else f"S{unit[0]}_ses{unit[1]}"


def fit_synthetic(dataset, unit, gen, model, seed=1):
    M = _module(dataset)
    gen_prob, c, sp = M.problem(*unit, gen)
    gen_fit = M.load_fit(*unit, gen)
    p = M.predict(gen, gen_fit["params"], c, sp)
    n = c.n.to_numpy()
    rng = np.random.default_rng(zlib.crc32(f"{dataset}:{unit}:{gen}:{seed}".encode()))
    k = rng.binomial(n, p)
    prob, c2, sp2 = M.problem(*unit, model)
    c2 = c2.assign(k=k)                                     # first start from the synthetic unimodal cells

    def nll(theta):
        return -E.binom_ll(M.predict(model, dict(zip(prob.names, theta)), c2, sp2), k, n)
    prob = dataclasses.replace(prob, nll=nll, x0=M._x0(c2, prob.names), key_data=f"{prob.key_data}:gen={gen}:seed={seed}:{int(k.sum())}")
    out = M.OUT / "recovery"
    out.mkdir(exist_ok=True)
    r = E.fit(prob, n_starts=N_STARTS, cache=out / f"{_tag(unit)}_gen-{gen}_fit-{model}.json")
    return r


def _job(args):
    return fit_synthetic(*args)


def table(dataset, gens=("switching", "causal"), crit="aic"):
    """Rows: (unit, generating model); columns: crit per fitted model and the winner."""
    import json
    import pandas as pd
    M = _module(dataset)
    rows = []
    for u in units(dataset):
        for g in gens:
            row = dict(unit=_tag(u), subject=f"S{u[0]}" if dataset == "locke2017" else _tag(u), gen=g)
            for m in FIT_MODELS:
                f = M.OUT / "recovery" / f"{_tag(u)}_gen-{g}_fit-{m}.json"
                row[m] = json.loads(f.read_text())[crit] if f.exists() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def confusion(dataset, gens=("switching", "causal"), crit="aic"):
    t = table(dataset, gens, crit)
    by = "subject" if dataset == "locke2017" else "unit"
    s = t.groupby([by, "gen"])[list(FIT_MODELS)].sum(min_count=len(_module(dataset).SESSIONS) if by == "subject" else 1)
    s = s.dropna()
    s["winner"] = s.idxmin(axis=1)
    return s, s.groupby("gen").winner.value_counts().unstack(fill_value=0)


if __name__ == "__main__":
    dataset, gens = sys.argv[1], sys.argv[2:] or ["switching", "causal"]
    jobs = [(dataset, u, g, m) for m in ("fusion", "switching", "causal") for g in gens for u in units(dataset)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NWORK", 2))) as ex:
        for (d, u, g, m), r in zip(jobs, ex.map(_job, jobs)):
            print(f"{_tag(u)} gen {g:9s} fit {m:9s} {r['aic']:9.2f} near {r['n_near_best']}/{r['n_starts']} "
                  f"{r['seconds']:.0f}s", flush=True)
