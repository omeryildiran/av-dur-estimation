"""Generic maximum-likelihood engine for the literature reanalysis, the same recipe as avdur_analysis/fitting.py:
binomial likelihood over response cells, L-BFGS-B from several starts (the first given, the rest from a
fixed-seed Sobol sequence over plausible ranges), best start = the fit, AIC and BIC per model. Fits are cached
as JSON next to the dataset's results and reused while the data and settings stay the same.

A model is described by a FitProblem: parameter names, bounds, a first start and nll(theta) -> -log L.
Parameter kinds are read from the name prefix: "sigma"/"s_" (log-uniform starts), "lapse", "p_" or "w_"
(probabilities), anything else linear within its bounds.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

EPS = 1e-12


def binom_ll(p, k, n):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(np.sum(k * np.log(p) + (n - k) * np.log1p(-p)))


def _kind(name):
    if name.startswith(("sigma", "s_")):
        return "sigma"
    if name.startswith("lapse"):
        return "lapse"
    if name.startswith(("p_", "w_")):
        return "prob"
    return "linear"


@dataclass
class FitProblem:
    model: str
    names: list
    bounds: list
    x0: np.ndarray
    nll: Callable
    n_obs: int                       # number of trials (for BIC)
    key_data: str = ""               # anything that identifies the data (hashed into the cache key)
    settings: dict = field(default_factory=dict)


def _starts(prob, n_starts, seed):
    x0 = np.clip(np.asarray(prob.x0, float), [b[0] for b in prob.bounds], [b[1] for b in prob.bounds])
    if n_starts <= 1:
        return [x0]
    m = int(np.ceil(np.log2(max(2, n_starts - 1))))
    u = qmc.Sobol(len(prob.names), scramble=True, seed=seed).random_base2(m)[: n_starts - 1]
    out = [x0]
    for row in u:
        x = []
        for ui, n, (lo, hi) in zip(row, prob.names, prob.bounds):
            k = _kind(n)
            if k == "sigma":
                a, b = max(lo, 1e-3), hi
                a, b = a + 0.02 * (b - a), b - 0.3 * (b - a)
                x.append(float(np.exp(np.log(a) + ui * (np.log(b) - np.log(a)))))
            elif k == "lapse":
                x.append(float(lo + ui * min(0.1, hi - lo)))
            elif k == "prob":
                x.append(float(lo + (0.05 + 0.9 * ui) * (hi - lo)))
            else:
                x.append(float(lo + (0.1 + 0.8 * ui) * (hi - lo)))
        out.append(np.array(x))
    return out


def _key(prob, n_starts, seed):
    blob = json.dumps(dict(model=prob.model, names=prob.names, bounds=prob.bounds, data=prob.key_data,
                           settings=prob.settings, n_starts=n_starts, seed=seed), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def fit(prob: FitProblem, n_starts=8, seed=0, cache: Path | None = None, verbose=False):
    """Best of n_starts L-BFGS-B runs. Returns a dict with params, nll, k, aic, bic, n_near_best and all starts."""
    key = _key(prob, n_starts, seed)
    if cache is not None and Path(cache).exists():
        old = json.loads(Path(cache).read_text())
        if old.get("key") == key:
            return old
    t0 = time.time()
    runs = []
    for i, x0 in enumerate(_starts(prob, n_starts, seed)):
        try:
            r = minimize(prob.nll, x0, method="L-BFGS-B", bounds=prob.bounds, options=dict(maxiter=1000))
            runs.append(dict(x0=[float(v) for v in x0], x=[float(v) for v in r.x], nll=float(r.fun),
                             converged=bool(r.success), n_eval=int(r.nfev)))
        except Exception as e:                                   # a start that fails is recorded, not fatal
            runs.append(dict(x0=[float(v) for v in x0], x=None, nll=float("inf"), converged=False, error=str(e)))
        if verbose:
            print(f"  {prob.model} start {i}: nll {runs[-1]['nll']:.2f}", flush=True)
    best = min(runs, key=lambda r: r["nll"])
    k = len(prob.names)
    out = dict(model=prob.model, key=key, params=dict(zip(prob.names, best["x"])), nll=best["nll"], k=k,
               n_obs=int(prob.n_obs), aic=2 * best["nll"] + 2 * k, bic=2 * best["nll"] + k * np.log(prob.n_obs),
               n_near_best=int(sum(r["nll"] < best["nll"] + 0.5 for r in runs)), n_starts=n_starts, seed=seed,
               settings=prob.settings, seconds=round(time.time() - t0, 1), runs=runs)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(out, indent=1))
    return out


def compare(fits: dict, ref="fusion"):
    """Per-model AIC/BIC and the difference from ref (negative = better than ref)."""
    rows = {m: dict(nll=f["nll"], k=f["k"], aic=f["aic"], bic=f["bic"]) for m, f in fits.items()}
    for m in rows:
        rows[m]["dAIC"] = rows[m]["aic"] - rows[ref]["aic"]
        rows[m]["dBIC"] = rows[m]["bic"] - rows[ref]["bic"]
    best = min(rows, key=lambda m: rows[m]["aic"])
    return rows, best
