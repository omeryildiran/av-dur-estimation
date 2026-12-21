"""Order-aware models with contraction of each cue (23 Nov 2026; THE MAIN MODEL since 4 Dec 2026, the one
order model presented): a variant of order_models.py
in which memory contraction acts on the first interval's auditory and visual measurements separately, each
toward its own reference, before the observer combines them.

Why: order_models.py contracts the first interval's final estimate with one (g, ref) for every block, so it
predicts the same PSE shift and sigma ratio between the two orders in the auditory and the visual unimodal
blocks. The data differ by modality for 3 of 4 participants (bootstrap of the unimodal_order fits, 23 Nov:
EK has a strong auditory order effect and none in vision, BQ the reverse, MZ a clear visual one and an
auditory one near zero); only KJ has the same effect in every block.

Model: in the first interval each cue's measurement is contracted toward the standard and shifted before the
estimate is formed,
    m_A' = g_A m_A + (1 - g_A) log 0.5 + b_A,     m_V' = g_V m_V + (1 - g_V) log 0.5 + b_V          (log s)
so m_A' ~ N(g_A mu_A + (1 - g_A) log 0.5 + b_A, g_A sigma_A), and likewise for vision. In a single-cue block g is
the sigma ratio (test second / test first) and b sets the PSE shift between the orders (time-order error: the
first interval seems longer, b > 0, or shorter). Until 5 Dec 2026 this was written m' = g m + (1 - g) ref with a
free reference: the same model for g < 1 (b = (1 - g)(ref - log 0.5)), but ref ran into its bounds where g was
near 1 or the shift large, and on its own it was poorly determined (those fits: model_fits_order_cue_freeref/).
Fixing ref at 500 ms without b (version "nobias") fit 66-508 AIC worse in every participant: the bias is needed.
The observer then
forms that interval's estimate exactly as in models.py (single cue, fusion, switching, causal inference)
with the sensory sigmas sigma_A, sigma_V: it does not know that its memory trace was contracted
(assumption). The second interval is used as it is.
  unimodal blocks: separate (g, b) for audition (both noise levels) and vision.
  main blocks:     the order effect follows from the combination rule. Fusion weights the two contracted
                   cues, switching mixes the two single-cue order effects, causal inference sees a
                   contracted conflict (g_A m_A - g_V m_V) in the first interval.
g_A = g_V = 1 and b = 0 give models.py exactly; g_A = g_V and b_A = b_V give order_models.py (ref = log 0.5 +
b / (1 - g)) for the unimodal
blocks and switching, and for fusion up to the boxcar prior's edge effects (both in check()). Causal
inference differs there, because a contracted conflict changes the posterior of a common cause.
4 parameters more than models.py, 2 more than order_models.py; g in [0.05, 1] as in order_models.py.

Likelihood: the CDF of each interval's estimate on the grid E (as in order_models.py), with the measurement
distribution (mean, sd) kept apart from the observer's sigma; P(test longer) = integral of
(1 - F_test) dF_standard, the first interval's CDF built from the contracted cues. No Monte Carlo
(mc_check() compares with simulation). Fits: results/model_fits_order_cue/<state>/.

Versions (fit(..., fixed=, tag=); fit_all(version=)): "joint" (the main fits: everything fitted to all trials),
"unifixed" (g and b fixed at the single-cue-only fit, fit_unimodal(), the same for all three models; results in
model_fits_order_cue_unifixed/), "nobias" (b_A = b_V = 0).

    python -m avdur_analysis.order_models_cue --workers 7 [--version unifixed]
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

from . import data as D
from . import fitting as F
from . import models as M
from . import order_models as O

FIT_DIR = D.RESULTS / "model_fits_order_cue"
E = O.E
FIRST = O.FIRST
FREEREF_DIR = D.RESULTS / "model_fits_order_cue_freeref"     # the (g, ref) form, until 5 Dec 2026
EXTRA = ("g_a", "b_a", "g_v", "b_v")
B_RANGE = (-2.3, 2.3)        # log units; contains every shift the (g, ref) form could reach
EXTRA_BOUNDS = dict(g_a=(0.05, 1.0), b_a=B_RANGE, g_v=(0.05, 1.0), b_v=B_RANGE,
                    infl=(0.3, 5.0), infl_a=(0.3, 5.0), infl_v=(0.3, 5.0))
INFLATION = dict(infl1=("infl",), infl2=("infl_a", "infl_v"))   # version -> extra bimodal-noise factors
SIGMAS = ("sigma_a_low", "sigma_a_high", "sigma_v")             # held at fit_unimodal() in the two-step versions
design = O.design


# ── CDF of one interval's estimate on E, measurement sd apart from the observer's sigma ─────────────

def contract(mu, s, g, b):
    """Mean and sd of g m + (1 - g) log 0.5 + b for m ~ N(mu, s)."""
    return g * mu + (1 - g) * M.LOG_STD + b, g * s


def cdf_single(mu, s_gen, s_obs):
    """Estimate tn_mean(m, s_obs) with m ~ N(mu, s_gen)."""
    g, m = M._inverse_tn(s_obs)
    f = ndtr((np.interp(E, g, m) - np.asarray(mu, float)[..., None]) / s_gen)
    f[..., -1] = 1.0
    return f


def cdf_fusion(mu_a, sa_gen, mu_v, sv_gen, sa, sv):
    w_a, w_v, sc = M.weights(sa, sv)
    return cdf_single(w_a * mu_a + w_v * mu_v, np.hypot(w_a * sa_gen, w_v * sv_gen), sc)


def cdf_switching(mu_a, sa_gen, mu_v, sv_gen, sa, sv, p_v):
    return (1 - p_v) * cdf_single(mu_a, sa_gen, sa) + p_v * cdf_single(mu_v, sv_gen, sv)


def cdf_causal(cn, mu_a, sa_gen, mu_v, sv_gen):
    """models.CausalNoiseLevel.cdf with measurement sds sa_gen, sv_gen (the observer keeps cn.sa, cn.sv)."""
    mv = mu_v + sv_gen * cn.x
    est = np.maximum.accumulate(M.est_causal_grid(cn.grid, mv, cn.sa, cn.sv, cn.pc, cn.box), axis=1)
    h = np.stack([np.interp(cn.e, row, cn.grid) for row in est])
    f = cn.w @ ndtr((h - mu_a) / sa_gen)
    f[-1] = 1.0
    return f


def p_compare(f_t, f_s):
    """P(est_test > est_standard) from row-paired CDFs on E."""
    surv = 1 - f_t
    return np.sum(0.5 * (surv[:, 1:] + surv[:, :-1]) * np.diff(f_s, axis=1), axis=1) + f_s[:, 0] * surv[:, 0]


# ── cell probabilities ───────────────────────────────────────────────────────

def p_unimodal(log_t, order, s, g, b):
    first = (np.asarray(order) == FIRST).astype(float)

    def make(mu, contracted):
        mu_g, s_g = contract(mu, s, g, b) if contracted else (mu, s)
        return cdf_single(mu_g, s_g, s)
    f_t = O._rows_cdf(np.c_[log_t, first], make)
    f_s = O._rows_cdf(np.c_[np.full(len(first), M.LOG_STD), 1 - first], make)
    return p_compare(f_t, f_s)


def p_main(model, prm, noise, log_t, log_sv, order):
    key = F._noise_key(noise)
    k = prm.get("infl", 1.0)                       # bimodal noise inflation (versions "infl1", "infl2"; 1 = none)
    sa = prm[f"sigma_a_{key}"] * prm.get("infl_a", k)
    sv = prm["sigma_v"] * prm.get("infl_v", k)
    cn = M.CausalNoiseLevel(sa, sv, prm.get("p_c", prm.get(f"p_c_{key}"))) if model == "causal" else None

    def make(mu_a, mu_v, contracted):
        a = contract(mu_a, sa, prm["g_a"], prm["b_a"]) if contracted else (mu_a, sa)
        v = contract(mu_v, sv, prm["g_v"], prm["b_v"]) if contracted else (mu_v, sv)
        if model == "fusion":
            return cdf_fusion(*a, *v, sa, sv)
        if model == "switching":
            return cdf_switching(*a, *v, sa, sv, prm[f"p_switch_{key}"])
        if model == "causal":
            return cdf_causal(cn, *a, *v)
        raise ValueError(model)
    first = (np.asarray(order) == FIRST).astype(float)
    f_t = O._rows_cdf(np.c_[log_t, first], lambda t, c: make(t, t, c))
    f_s = O._rows_cdf(np.c_[log_sv, 1 - first], lambda s, c: make(M.LOG_STD, s, c))
    return p_compare(f_t, f_s)


def param_names(model):
    return F.param_names(model) + list(EXTRA)


def cell_probabilities(model, prm, des):
    prm = dict(dict(g_a=1.0, b_a=0.0, g_v=1.0, b_v=0.0), **prm)
    lam = prm["lapse"]
    out = {}
    if not des.uni_a.empty:
        p = np.empty(len(des.uni_a))
        for noise, c in des.uni_a.groupby("noise"):
            i = des.uni_a.index.get_indexer(c.index)
            p[i] = p_unimodal(c.log_t.to_numpy(), c.order.to_numpy(), prm[f"sigma_a_{F._noise_key(noise)}"],
                              prm["g_a"], prm["b_a"])
        out["uni_a"] = lam / 2 + (1 - lam) * p
    if not des.uni_v.empty:
        out["uni_v"] = lam / 2 + (1 - lam) * p_unimodal(des.uni_v.log_t.to_numpy(), des.uni_v.order.to_numpy(),
                                                        prm["sigma_v"], prm["g_v"], prm["b_v"])
    if not des.main.empty:
        p = np.empty(len(des.main))
        for noise, c in des.main.groupby("noise"):
            i = des.main.index.get_indexer(c.index)
            p[i] = p_main(model, prm, noise, c.log_t.to_numpy(), c.log_sv.to_numpy(), c.order.to_numpy())
        out["main"] = lam / 2 + (1 - lam) * p
    return out


def neg_log_lik(theta, model, des, names, parts=False, fixed=None):
    probs = cell_probabilities(model, dict(fixed or {}, **dict(zip(names, theta))), des)
    ll = {k: F._binom_ll(p, getattr(des, k).k.to_numpy(), getattr(des, k).n.to_numpy()) for k, p in probs.items()}
    return ll if parts else -sum(ll.values())


# ── fit ──────────────────────────────────────────────────────────────────────

def _bounds(names):
    return [EXTRA_BOUNDS[n] if n in EXTRA_BOUNDS else b for n, b in zip(names, F._bounds(names))]


def _starts(des, model, n_starts, seed):
    """Start 1: the order_models.py fit (same g and shift for both cues). Start 2: the (g, ref) fit of this
    model kept from before 5 Dec 2026, converted, if there is one. The rest: the main fits' starts for the shared
    parameters and a spread of (g, b) per cue. Full parameter vectors (param_names(model))."""
    names = F.param_names(model)
    base = F._starts(des, names, n_starts, seed)
    gs = [0.7, 0.5, 0.9, 0.35, 0.8, 0.6, 0.45, 0.95]
    bs = [0.0, -0.1, 0.1, -0.2, 0.05, 0.15, -0.05, 0.2]
    starts = [np.concatenate([x, [gs[i % 8], bs[i % 8], gs[(i + 3) % 8], bs[(i + 5) % 8]]])
              for i, x in enumerate(base)]
    if O.fit_path(des.pid, model, "complete").exists() or O.fit_path(des.pid, model, "partial").exists():
        prm = O.fit(des.pid, model, verbose=False)["params"]
        g, b = prm["g_first"], (1 - prm["g_first"]) * (prm["ref"] - M.LOG_STD)
        starts[0] = np.array([prm[n] for n in names] + [g, b, g, b])
    old = FREEREF_DIR / "complete" / f"{des.pid}_{model}.json"
    if old.exists() and len(starts) > 1:
        p = json.loads(old.read_text())["params"]
        starts[1] = np.array([p[n] for n in names] + [p["g_a"], (1 - p["g_a"]) * (p["ref_a"] - M.LOG_STD),
                                                     p["g_v"], (1 - p["g_v"]) * (p["ref_v"] - M.LOG_STD)])
    return starts


def fit_dir(tag=None):
    return FIT_DIR if not tag else D.RESULTS / f"model_fits_order_cue_{tag}"


def fit_path(pid, model, state, tag=None):
    return fit_dir(tag) / state / f"{pid}_{model}.json"


def _pct(b):
    return float(100 * (np.exp(b) - 1))


def _write_json(path, rec):
    """Write a fit record atomically (a parallel job reading the same file never sees half of it)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    tmp.replace(path)


# ── optimiser ───────────────────────────────────────────────────────────────────────────────────────
# 19 Dec 2026 (user's decision): the main fits and the recovery (recovery_order.py) use BADS (pybads; Acerbi & Ma
# 2017), as in v1 and the lab. Until then everything here used L-BFGS-B with finite-difference gradients (those main
# fits are kept in model_fits_order_cue_lbfgsb/). The other versions (unifixed, nobias, infl*, twostep*) and
# fit_unimodal are still L-BFGS-B fits. To move a version to BADS, add it to VERSION_OPTIMIZER (twostep together
# with twostep_infl*, its base) rather than passing optimizer= to one call: the fits a version starts from are
# loaded with their own version's optimiser, and a BADS fit is saved at the same path as the L-BFGS-B one.
# BADS's result always says success=True (pybads 1.0.5), so "converged" carries no information for BADS fits.
OPTIMIZER = "bads"
VERSION_OPTIMIZER = dict(joint="bads")           # versions not listed keep their saved L-BFGS-B fits
PLAUSIBLE = dict(lapse=(0.001, 0.1), sigma=(0.03, 2.0), prob=(0.01, 0.99), g=(0.3, 0.99), b=(-0.7, 0.7),
                 infl=(0.6, 2.5))


def _kind(name):
    for k in ("lapse", "sigma", "infl"):
        if name.startswith(k):
            return k
    if name.startswith("g_"):
        return "g"
    if name.startswith("b_"):
        return "b"
    if name.startswith("p_"):
        return "prob"
    return None


def minimize_nll(fun, x0, args, names, bounds, optimizer=None, seed=0):
    """One start of one fit: dict(x, nll, converged, n_eval). BADS: plausible box PLAUSIBLE (widened to contain
    the start, so the start is used as given; BADS itself moves a start that lies on a hard bound 0.1% of the
    range inside), deterministic objective (no uncertainty handling), random_seed = seed."""
    optimizer = optimizer or OPTIMIZER
    x0 = np.asarray(x0, float)
    if optimizer == "lbfgsb":
        r = minimize(fun, x0, args=args, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
        return dict(x=[float(v) for v in r.x], nll=float(r.fun), converged=bool(r.success), n_eval=int(r.nfev))
    if optimizer != "bads":
        raise ValueError(f"optimizer must be 'bads' or 'lbfgsb', not {optimizer!r}")
    import logging
    from pybads import BADS
    lb, ub = np.array(bounds, float).T
    plb, pub = lb + 0.05 * (ub - lb), ub - 0.05 * (ub - lb)           # names without an entry in PLAUSIBLE
    for i, n in enumerate(names):
        if _kind(n):
            plb[i], pub[i] = PLAUSIBLE[_kind(n)]
    plb, pub = np.maximum(np.minimum(plb, x0), lb), np.minimum(np.maximum(pub, x0), ub)
    log = logging.getLogger("BADS")             # BADS resets its level; a filter keeps its notes about starts on
    if not any(getattr(f, "_avdur", False) for f in log.filters):        # a hard bound out of the fit logs
        flt = logging.Filter()
        flt.filter = lambda rec: rec.levelno >= logging.ERROR
        flt._avdur = True
        log.addFilter(flt)
    r = BADS(lambda x: fun(np.asarray(x, float).ravel(), *args), x0, lb, ub, plb, pub,
             options=dict(display="off", uncertainty_handling=False, random_seed=int(seed))).optimize()
    x = np.asarray(r["x"], float).ravel()
    return dict(x=[float(v) for v in x], nll=float(fun(x, *args)), converged=bool(r["success"]),
                n_eval=int(r["func_count"]))


def fit(pid, model, n_starts=F.N_STARTS, seed=0, refit=False, verbose=True, fixed=None, tag=None, extra=(),
        base=None, fusion_start=None, optimizer=None):
    """Fit one participant (saved; reused until the data change). fixed: {parameter: value} held fixed (saved
    under model_fits_order_cue_<tag>/; n_params and AIC count the free parameters only). extra: further free
    parameters (INFLATION: bimodal sensory noise = single-cue noise x factor); their starts are 1, and the first
    start is the fit without them (base: its tag, same fixed values; None = the main fit), so the extended model
    never fits worse. fusion_start (default: with extra, and in the two-step
    versions): causal inference also starts at fusion (see below). refit refits this fit only: the fits it starts
    from (base, the same version's fusion fit) are loaded as saved, so refit those first. The fingerprint does not
    record the starts. optimizer: "bads" or "lbfgsb" (None: VERSION_OPTIMIZER for the main fits (tag None), else
    "lbfgsb", so the versions' saved fits are reused; it is part of the fingerprint when it is "bads")."""
    des = design(pid)
    if des.main.empty:
        return None
    if (fixed or extra) and not tag:                 # fit_dir puts tag None or "" in the main folder
        raise ValueError("a fit with fixed or extra parameters needs a tag (it would overwrite the main fit)")
    fixed = {k: float(v) for k, v in (fixed or {}).items()}
    state = "complete" if D.status(pid)["complete"] else "partial"
    full = param_names(model) + list(extra)
    names = [n for n in full if n not in fixed]
    idx = [full.index(n) for n in names]
    optimizer = optimizer or (VERSION_OPTIMIZER["joint"] if not tag else VERSION_OPTIMIZER.get(tag, "lbfgsb"))
    opts = dict(order_model="cue_contraction_bias_v1", e_grid=len(E))
    if optimizer != "lbfgsb":                        # the L-BFGS-B fingerprints stay as they were
        opts["optimizer"] = optimizer
    if fixed:
        opts["fixed"] = fixed
    if extra:
        opts["extra"] = list(extra)
    key = F._key(des, model, names, n_starts, seed, opts)
    path = fit_path(pid, model, state, tag)
    if not refit and path.exists():
        rec = json.loads(path.read_text())
        if rec.get("fingerprint") == key:
            return rec
    t0, bounds, starts = time.time(), _bounds(names), []
    starts0 = [np.r_[x, [1.0] * len(extra)] for x in _starts(des, model, n_starts, seed)]
    if extra:
        main = fit(pid, model, verbose=False, fixed=fixed or None, tag=base)["params"]
        starts0[0] = np.array([main.get(n, 1.0) for n in full])
    if fusion_start is None:      # a default that depends on the version only, not on the order of the fits
        fusion_start = bool(extra) or (tag or "").startswith("twostep")
    if fusion_start:
        # 18 Dec 2026: causal inference also starts (in place of start 2) at the fusion fit of the same version
        # with p_c = 1. That start is fusion itself (same -log L to 2e-3, the grid; models.posterior_common makes
        # p_c = 1 exactly fusion), so causal inference cannot end worse than the fusion it contains. Added after HH's infl2 fit stayed at k = 1 and ended 7 worse than fusion.
        # A first version started at p_c = 0.999, which is not fusion: with precise senses even 0.1% of separate
        # causes splits the large conflicts (HH: 12 worse than fusion at the start). The fusion fit is loaded here
        # with its default starts, so the starts do not depend on the order in which fits are run.
        # Checked on all 18 inflation fits: a refit reproduces every saved fit except HH infl2, whose saved optimum
        # came from the p_c = 0.999 start (-log L 1052.31; from p_c = 1 it ends at 1052.41, AIC +0.2). The main
        # fits do not use this start; started there, none ends more than 0.003 better than its saved fit.
        # The two-step versions (single-cue sigmas fixed) use this start too, with and without the factors.
        if model == "causal" and len(starts0) > 1:
            fp = fit(pid, "fusion", verbose=False, fixed=fixed or None, tag=tag, extra=extra, base=base)["params"]
            starts0[1] = np.array([1.0 if n == "p_c" else fp.get(n, 1.0) for n in full])
    for x0 in starts0:
        x0 = np.clip(np.asarray(x0)[idx], [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize_nll(neg_log_lik, x0, (model, des, names, False, fixed), names, bounds, optimizer,
                         seed + len(starts))
        starts.append(dict(start=[float(v) for v in x0], **r))
        if verbose:
            print(f"[cue fit{' ' + tag if tag else ''}] {pid} {model} ({optimizer}): start {len(starts)}/{n_starts} "
                  f"-log L {r['nll']:.2f}", flush=True)
    best = min(starts, key=lambda s: s["nll"])
    k, n = len(names), des.n_trials
    prm = dict(fixed, **dict(zip(names, best["x"])))
    rec = dict(participant=pid, status=state, model=model, optimizer=optimizer, fingerprint=key, params=prm,
               fixed=sorted(fixed),
               b_a_pct=_pct(prm["b_a"]), b_v_pct=_pct(prm["b_v"]),
               nll=best["nll"], n_params=k, n_trials=n, aic=2 * k + 2 * best["nll"],
               bic=k * np.log(n) + 2 * best["nll"],
               loglik_parts=neg_log_lik(np.array(best["x"]), model, des, names, parts=True, fixed=fixed),
               n_near_best=int(sum(s["nll"] < best["nll"] + 0.5 for s in starts)), starts=starts,
               data_files=des.files, fitted=dt.datetime.now().isoformat(timespec="seconds"),
               seconds=round(time.time() - t0, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    for other in ("complete", "partial"):
        if other != state:
            fit_path(pid, model, other, tag).unlink(missing_ok=True)
    _write_json(path, rec)
    return rec


# ── order parameters from the single-cue blocks alone ──────────────────────────────────────────────────

UNI_DIR = D.RESULTS / "model_fits_order_cue_unimodal"


def fit_unimodal(pid, n_starts=F.N_STARTS, seed=0, refit=False, optimizer="lbfgsb"):
    """lapse, sigma_A low/high, sigma_V, g_A, b_A, g_V, b_V from the single-cue trials only (no combination
    rule involved, so one fit serves all three models). Saved in model_fits_order_cue_unimodal/. Only the
    unifixed and two-step versions use it, so it stays L-BFGS-B with them (optimizer="bads" saves to
    model_fits_order_cue_unimodal_bads/)."""
    des = design(pid)
    uni = F.Design(des.pid, des.uni_a, des.uni_v, des.main.iloc[:0],
                   des.files, int(des.uni_a.n.sum() + des.uni_v.n.sum()))
    names = param_names("fusion")
    opts = dict(order_model="cue_contraction_bias_v1", e_grid=len(E))
    if optimizer != "lbfgsb":
        opts["optimizer"] = optimizer
    key = F._key(uni, "unimodal", names, n_starts, seed, opts)
    path = (UNI_DIR if optimizer == "lbfgsb" else UNI_DIR.with_name(UNI_DIR.name + "_" + optimizer)) / f"{pid}.json"
    if not refit and path.exists():
        rec = json.loads(path.read_text())
        if rec.get("fingerprint") == key:
            return rec
    t0, bounds, starts = time.time(), _bounds(names), []
    for x0 in _starts(uni, "fusion", n_starts, seed):
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize_nll(neg_log_lik, x0, ("fusion", uni, names), names, bounds, optimizer, seed + len(starts))
        starts.append(dict(x=r["x"], nll=r["nll"], converged=r["converged"]))
    best = min(starts, key=lambda s: s["nll"])
    prm = dict(zip(names, best["x"]))
    rec = dict(participant=pid, optimizer=optimizer, fingerprint=key, params=prm, b_a_pct=_pct(prm["b_a"]), b_v_pct=_pct(prm["b_v"]),
               nll=best["nll"], n_trials=uni.n_trials,
               n_near_best=int(sum(s["nll"] < best["nll"] + 0.5 for s in starts)), starts=starts,
               fitted=dt.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t0, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, rec)
    return rec


VERSIONS = ("joint", "unifixed", "nobias", "infl1", "infl2", "twostep", "twostep_infl1", "twostep_infl2")


def fit_version(pid, model, version="joint", **kw):
    """joint: the main fits. unifixed: g, b fixed at fit_unimodal(). nobias: b_A = b_V = 0 (reference 500 ms).
    infl1, infl2: bimodal sensory noise inflated by one factor for both cues, or one per cue (INFLATION).
    twostep, twostep_infl1, twostep_infl2 (18 Dec 2026): the three sigmas fixed at the single-cue blocks' own fit
    (fit_unimodal), then the rest (lapse, g, b, p_c or switching, and the factors) fitted to all trials."""
    if version == "joint":
        return fit(pid, model, **kw)
    if version.startswith("twostep"):
        u = fit_unimodal(pid)["params"]
        sig = {n: u[n] for n in SIGMAS}
        if version == "twostep":
            return fit(pid, model, fixed=sig, tag=version, **kw)
        return fit(pid, model, fixed=sig, tag=version, extra=INFLATION[version.split("_")[1]], base="twostep", **kw)
    if version == "unifixed":
        u = fit_unimodal(pid)["params"]
        return fit(pid, model, fixed={n: u[n] for n in EXTRA}, tag="unifixed", **kw)
    if version == "nobias":
        return fit(pid, model, fixed=dict(b_a=0.0, b_v=0.0), tag="nobias", **kw)
    if version in INFLATION:
        return fit(pid, model, tag=version, extra=INFLATION[version], **kw)
    raise ValueError(version)


def _job(args):
    pid, model, version, refit = args
    return fit_version(pid, model, version, refit=refit, verbose=False)


def fit_all(pids=None, models=M.MODELS, workers=1, refit=False, versions=("joint",)):
    pids = pids or D.analysed_participants()
    for v in versions:
        if v == "unifixed" or v.startswith("twostep"):
            [fit_unimodal(p) for p in pids]
    jobs = [(p, m, v, refit) for v in versions for p in pids for m in models]
    jobs.sort(key=lambda j: j[1] != "causal")           # the slow causal fits first
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_job, jobs))
    else:
        recs = [_job(j) for j in jobs]
    return table([r for r in recs if r is not None and not r.get("fixed")])


def fitted_pids(model="switching"):
    return [p for p in D.analysed_participants() if fit_path(p, model, "complete").exists() or fit_path(p, model, "partial").exists()]


def table(recs=None, tag=None):
    """One row per saved fit, with the AIC of the same model without order and with order_models.py.
    tag: a version's folder ("unifixed", "nobias"); None: the main fits."""
    if recs is None:
        recs = [json.loads(p.read_text()) for p in sorted(fit_dir(tag).glob("*/*.json"))]
    rows = []
    for r in recs:
        base = F.fit(r["participant"], r["model"], verbose=False)
        inter = O.fit(r["participant"], r["model"], verbose=False)
        rows.append(dict(participant=r["participant"], status=r["status"], model=r["model"], nll=r["nll"],
                         aic=r["aic"], aic_no_order=base["aic"], aic_interval=inter["aic"],
                         d_aic_vs_interval=r["aic"] - inter["aic"], n_near_best=r["n_near_best"],
                         seconds=r["seconds"], n_params=r["n_params"], b_a_pct=r["b_a_pct"],
                         b_v_pct=r["b_v_pct"], **r["params"]))
    return pd.DataFrame(rows)


def compare_versions(tag="unifixed"):
    """Robustness check: per participant, AIC difference from fusion under the main (joint) fits and under a version
    ("unifixed": order fixed from the single-cue blocks), and the cost of the version in -log L for each model."""
    a, b = table(), table(tag=tag)
    out = []
    for pid in a.participant.unique():
        row = dict(participant=pid)
        for lab, t in (("joint", a), (tag, b)):
            s = t[t.participant == pid].set_index("model")
            for m in ("causal", "switching"):
                row[f"{lab}_{m}"] = s.aic[m] - s.aic["fusion"]
            row[f"{lab}_best"] = s.aic.idxmin()
        sa, sb = a[a.participant == pid].set_index("model"), b[b.participant == pid].set_index("model")
        for m in M.MODELS:
            row[f"cost_{m}"] = sb.nll[m] - sa.nll[m]
        out.append(row)
    return pd.DataFrame(out)


# ── checks ───────────────────────────────────────────────────────────────────

def check(pid="KJ", g=0.6, ref=float(np.log(0.45))):
    """1. g_A = g_V = 1 gives the main fits' -log L (models.py) at their parameters.
    2. g_A = g_V = g, b_A = b_V = (1 - g)(ref - log 0.5) against order_models.py's cell probabilities with
       (g, ref) (max |difference|).
       They differ only where the boxcar prior bends the estimates (23 Nov, KJ: up to 0.02 in the unimodal
       blocks and 0.03-0.06 in the main blocks, all at 2000 ms tests or 50 ms visual standards; below 0.005
       elsewhere): contracting a measurement and then taking tn_mean is not the same as contracting tn_mean.
    Returns {model: (nll here, nll main fit, max |dP| unimodal, max |dP| main)}."""
    des = design(pid)
    out = {}
    for model in M.MODELS:
        rec = F.fit(pid, model, verbose=False)
        prm = dict(rec["params"])
        names = list(prm)
        nll = neg_log_lik(np.array([prm[n] for n in names]), model, des, names)
        assert abs(nll - rec["nll"]) < 2e-3 * abs(rec["nll"]), (model, nll, rec["nll"])
        b = (1 - g) * (ref - M.LOG_STD)
        here = cell_probabilities(model, dict(prm, g_a=g, b_a=b, g_v=g, b_v=b), des)
        there = O.cell_probabilities(model, dict(prm, g_first=g, ref=ref), des)
        d_uni = max(np.max(np.abs(here[k] - there[k])) for k in ("uni_a", "uni_v") if k in here)
        d_main = float(np.max(np.abs(here["main"] - there["main"])))
        out[model] = (round(nll, 3), round(rec["nll"], 3), float(d_uni), d_main)
    return out


def mc_p(model, prm, noise, log_t, log_sv, order, n=400_000, seed=0):
    """Monte Carlo P(test longer) without lapse for one cell: draw the measurements, contract the first
    interval's cues, form the estimates with models.estimates (observer sigmas)."""
    rng = np.random.default_rng(seed)
    key = F._noise_key(noise)
    sa, sv = prm[f"sigma_a_{key}"], prm["sigma_v"]
    extra = prm.get("p_c", prm.get(f"p_c_{key}")) if model == "causal" else prm.get(f"p_switch_{key}")

    def interval(mu_a, mu_v, contracted):
        ma, mv = rng.normal(mu_a, sa, n), rng.normal(mu_v, sv, n)
        if contracted:
            ma = prm["g_a"] * ma + (1 - prm["g_a"]) * M.LOG_STD + prm["b_a"]
            mv = prm["g_v"] * mv + (1 - prm["g_v"]) * M.LOG_STD + prm["b_v"]
        return M.estimates(model, ma, mv, sa, sv, extra, rng)
    et = interval(log_t, log_t, order == FIRST)
    es = interval(M.LOG_STD, log_sv, order != FIRST)
    return float(np.mean(et > es))


def mc_check(pid="KJ", cells=((0.35, 0.10), (0.65, -0.20), (0.5, 0.45)), noise=None):
    """Quadrature against Monte Carlo at the participant's interval-model parameters with made-up,
    different contractions per cue. Rows: model, test (s), conflict (s), order, quadrature, MC."""
    noise = D.NOISE_HIGH if noise is None else noise
    rows = []
    for model in M.MODELS:
        prm = dict(O.fit(pid, model, verbose=False)["params"], g_a=0.45, b_a=float(0.55 * np.log(0.38 / 0.5)),
                   g_v=0.75, b_v=float(0.25 * np.log(0.65 / 0.5)))
        for t, c in cells:
            for order in (1, 2):
                q = p_main(model, prm, noise, np.array([np.log(t)]), np.array([np.log(0.5 + c)]), np.array([order]))[0]
                rows.append((model, t, c, order, round(float(q), 4), round(mc_p(model, prm, noise, np.log(t),
                                                                              np.log(0.5 + c), order), 4)))
    return pd.DataFrame(rows, columns=["model", "test_s", "conflict_s", "order", "quadrature", "monte_carlo"])


# ── unimodal order effects and figures ───────────────────────────────────────

FIG_DIR = O.FIG_DIR
BLOCKS = ("A_low", "A_high", "V")


def _unimodal_conditions(des):
    """Condition label (block|order) and x (log t - log 0.5) of every unimodal cell, auditory then visual."""
    blk = ["A_low" if np.isclose(n, D.NOISE_LOW) else "A_high" for n in des.uni_a.noise] + ["V"] * len(des.uni_v)
    order = list(des.uni_a.order) + list(des.uni_v.order)
    from . import psychometric as P
    cond = [f"{b}|{P.ORDER_NAMES[int(o)]}" for b, o in zip(blk, order)]
    x = np.r_[des.uni_a.log_t.to_numpy(), des.uni_v.log_t.to_numpy()] - M.LOG_STD
    n = np.r_[des.uni_a.n.to_numpy(), des.uni_v.n.to_numpy()].astype(float)
    return cond, x, n


def _ratios(mu, sigma, conds):
    """PSE ratio (test first / test second) and sigma ratio (test second / test first) per block."""
    out = {}
    for b in BLOCKS:
        f, s = f"{b}|test_first", f"{b}|test_second"
        if f in conds and s in conds:
            i, j = conds.index(f), conds.index(s)
            out[b] = (np.exp(mu[..., i] - mu[..., j]), sigma[..., j] / sigma[..., i])
    return out


def unimodal_order_effects(pids=None, variants=("cue",)):
    """Order effect per unimodal block: data (psychometric.py "unimodal_order", 95% bootstrap interval) and
    each order model's prediction: median and 95% range over fits to data simulated from the model at the
    participant's own trials, fitted the same way (order_models.simulated_fits, "unimodal_order"; lapse groups as
    the data: auditory block, visual block).
    pse_ratio = PSE test first / PSE test second (1: no order effect); sigma_ratio = sigma test second /
    sigma test first (contraction predicts g)."""
    from . import psychometric as P
    pids = pids or [p for p in fitted_pids() if p in O.fitted_pids()]
    rows = []
    for pid in pids:
        summ = P.run(pid, "unimodal_order", verbose=False)
        conds = list(summ.condition)
        boot = P.load_boot(pid, "unimodal_order")
        bc = [str(c) for c in boot["conditions"]]
        point = _ratios(summ.mu.to_numpy(), summ.sigma.to_numpy(), conds)
        draws = _ratios(boot["mu"], boot["sigma"], bc)
        for b, (pr, sr) in point.items():
            (plo, phi), (slo, shi) = (np.percentile(draws[b][0], [2.5, 97.5]), np.percentile(draws[b][1], [2.5, 97.5]))
            rows.append(dict(participant=pid, block=b, source="data", model="", pse_ratio=float(pr), pse_ratio_lo=plo,
                             pse_ratio_hi=phi, sigma_ratio=float(sr), sigma_ratio_lo=slo, sigma_ratio_hi=shi))
        for variant in variants:
            for model in M.MODELS:
                r = O.simulated_fits(pid, model, "unimodal_order", variant=variant)
                for b, (pr, sr) in _ratios(r["draws"]["mu"], r["draws"]["sigma"], r["conditions"]).items():
                    (plo, pm, phi), (slo, sm, shi) = np.percentile(pr, [2.5, 50, 97.5]), np.percentile(sr, [2.5, 50, 97.5])
                    rows.append(dict(participant=pid, block=b, source=variant, model=model, pse_ratio=float(pm),
                                     pse_ratio_lo=float(plo), pse_ratio_hi=float(phi), sigma_ratio=float(sm),
                                     sigma_ratio_lo=float(slo), sigma_ratio_hi=float(shi)))
    return pd.DataFrame(rows)


def _save(fig, name, save):
    return O._save(fig, name, save)


def fig_unimodal_order(t=None, save=True):
    """Unimodal order effects, data against the order model(s) in t (default: the main model, contraction of each
    cue). Columns: participants; rows: PSE ratio (test first / test second) and sigma ratio (test second / test
    first), log axes, 1 = no order effect. Black: data with 95% bootstrap interval; model markers to the right
    (median and 95% range of fits to data simulated from the model, unimodal_order_effects).
    With both variants in t: open = contraction of the interval estimate (left), filled = each cue (right)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from . import style as St
    t = unimodal_order_effects() if t is None else t
    pids = list(dict.fromkeys(t.participant))
    variants = [v for v in ("interval", "cue") if v in set(t.source)]
    places = ({variants[0]: (0.25, True)} if len(variants) == 1 else {"interval": (-0.3, False), "cue": (0.3, True)})
    fig, axes = plt.subplots(2, len(pids), figsize=(3.4 * len(pids) + 1, 7.2), squeeze=False, sharex=True)
    offs = {"fusion": -0.08, "causal": 0.0, "switching": 0.08}
    row_seen = {0: [], 1: []}                       # one y range per row, shared by all participants
    for col, pid in enumerate(pids):
        tp = t[t.participant == pid]
        for row, q in enumerate(("pse_ratio", "sigma_ratio")):
            ax = axes[row, col]
            seen = []
            for i, b in enumerate(BLOCKS):
                d = tp[(tp.block == b) & (tp.source == "data")]
                if d.empty:
                    continue
                r = d.iloc[0]
                ax.errorbar(i, r[q], yerr=[[r[q] - r[f"{q}_lo"]], [r[f"{q}_hi"] - r[q]]], fmt="o", color="black",
                            ms=7, capsize=3, lw=1.3, zorder=4)
                seen += [r[q], r[f"{q}_lo"], r[f"{q}_hi"]]
                for variant, (dx, filled) in places.items():
                    for m in M.MODELS:
                        pm = tp[(tp.block == b) & (tp.source == variant) & (tp.model == m)]
                        if pm.empty:
                            continue
                        sty = St.MODEL_STYLE[m]
                        y = pm[q].iloc[0]
                        lo, hi = (pm[f"{q}_lo"].iloc[0], pm[f"{q}_hi"].iloc[0]) if f"{q}_lo" in pm else (y, y)
                        ax.errorbar(i + dx + offs[m], y, yerr=[[y - lo], [hi - y]], ls="", marker=sty["marker"], ms=7,
                                    color=sty["color"], mfc=sty["color"] if filled else "white", mew=1.4, elinewidth=1.0,
                                    capsize=0, zorder=3)
                        seen.append(y)
            ax.axhline(1, **St.GUIDE)
            row_seen[row] += seen
            ax.set_yscale("log")
            ax.set_xticks(range(len(BLOCKS)))
            ax.set_xticklabels(["Aud.\nlow", "Aud.\nhigh", "Visual"])
            ax.set_xlim(-0.6, len(BLOCKS) - 0.4)
            if row == 0:
                ax.set_title(D.label(pid))
    for row in (0, 1):
        v = np.asarray([s for s in row_seen[row] if np.isfinite(s) and s > 0])
        for ax in axes[row]:
            if len(v):
                ax.set_ylim(min(v.min(), 1) / 1.25, max(v.max(), 1) * 1.25)
            St.plain_log_y(ax)
    axes[0, 0].set_ylabel("PSE ratio, first / second")
    axes[1, 0].set_ylabel("σ ratio, second / first")
    handles = [Line2D([], [], color="black", marker="o", ls="", label="Data (95% CI)")]
    handles += [Line2D([], [], color=St.MODEL_STYLE[m]["color"], marker=St.MODEL_STYLE[m]["marker"], ls="",
                       label=St.MODEL_STYLE[m]["label"]) for m in M.MODELS]
    if len(variants) > 1:
        handles += [Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="Contraction of the interval (left)"),
                    Line2D([], [], color="0.3", marker="o", ls="", label="Contraction of each cue (right)")]
    fig.legend(handles=handles, loc="lower center", ncol=4 if len(variants) == 1 else 3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Unimodal order effects: data and the order models (1 = no order effect)", y=1.0)
    fig.tight_layout()
    return _save(fig, "fig_unimodal_order_effects", save)


def fig_aic_heatmap(save=True):
    """Delta AIC vs forced fusion of the same kind, per participant and summed: A without order, B
    contraction of the interval estimate (order_models.py), C contraction of each cue (this module); A-C
    share one colour scale, negative (red) better than fusion. D: AIC of cue contraction minus interval
    contraction for the same model (negative: contraction of each cue fits better), its own scale."""
    import matplotlib.pyplot as plt
    from . import model_figures as MF
    from . import style as St
    t = table()
    status = t.drop_duplicates("participant").set_index("participant").status
    panels = [("aic_no_order", "Without order"), ("aic_interval", "Interval contraction"),
              ("aic", "Contraction of each cue")]
    dls = []
    for crit, _ in panels:
        dl = MF.delta_aic(t, crit=crit)
        dl.loc["Summed"] = dl.sum()
        dls.append(dl)
    dd = t.pivot(index="participant", columns="model", values="d_aic_vs_interval")
    dd = dd.loc[dls[0].index[:-1], list(dls[0].columns)]
    dd.loc["Summed"] = dd.sum()
    lim = max(10.0, max(np.nanmax(np.abs(d.drop(index="Summed").to_numpy())) for d in dls))
    lim_d = max(10.0, np.nanmax(np.abs(dd.drop(index="Summed").to_numpy())))
    n_r, n_c = dls[0].shape
    fig = plt.figure(figsize=(5.0 + 3.9 * 4, 1.6 + 0.65 * n_r))
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.06, 0.6, 1, 0.06], wspace=0.2)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[0, j], sharey=axes[0]) for j in (1, 2, 5)]
    cax, cax_d = fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[0, 6])

    def draw(ax, dl, lim_, title):
        im = ax.imshow(dl.to_numpy(), cmap="RdBu", vmin=-lim_, vmax=lim_, aspect="auto")
        for (i, j), v in np.ndenumerate(dl.to_numpy()):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=11,
                    
                    color="white" if abs(v) > 0.6 * lim_ else "black")
        ax.axhline(n_r - 1.5, color="black", lw=1.5)
        ax.set_xticks(range(n_c))
        ax.set_xticklabels([St.MODEL_STYLE[m]["label"].replace(" ", "\n") for m in dl.columns])
        ax.set_title(title, fontsize=plt.rcParams["axes.titlesize"] * 0.8)
        return im
    for ax, dl, (_, title) in zip(axes[:3], dls, panels):
        im = draw(ax, dl, lim, title)
    im_d = draw(axes[3], dd, lim_d, "Each cue minus interval")
    axes[0].set_yticks(range(n_r))
    axes[0].set_yticklabels([f"{p} ({status[p]})" if p in status else p for p in dls[0].index])
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.colorbar(im, cax=cax).set_label("ΔAIC vs forced fusion\n(negative: better)")
    fig.colorbar(im_d, cax=cax_d).set_label("ΔAIC, each cue - interval\n(negative: each cue better)")
    St.panel_labels(axes)
    return _save(fig, "fig_aic_heatmap_variants", save)


# ── figures of the main model ────────────────────────────────────────────────

def fig_model_comparison(save=True):
    """Model comparison with order (this model): delta AIC vs forced fusion with the same order terms, per
    participant and summed over participants; negative (red) is better than fusion. Saved as fig_aic_heatmap_cue."""
    import matplotlib.pyplot as plt
    from . import model_figures as MF
    from . import style as St
    dl = MF.delta_aic(table())
    dl.loc["Summed"] = dl.sum()
    lim = max(10.0, np.nanmax(np.abs(dl.drop(index="Summed").to_numpy())))
    n_r, n_c = dl.shape
    fig, ax = plt.subplots(figsize=(2.6 + 1.9 * n_c, 1.4 + 0.65 * n_r))
    im = ax.imshow(dl.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(dl.to_numpy()):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=12,
                
                color="white" if abs(v) > 0.6 * lim else "black")
    ax.axhline(n_r - 1.5, color="black", lw=1.5)
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([St.MODEL_STYLE[m]["label"].replace(" ", "\n") for m in dl.columns])
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(list(dl.index))
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03).set_label("ΔAIC vs forced fusion\n(negative: better)")
    fig.tight_layout()
    return _save(fig, "fig_aic_heatmap_cue", save)


def fig_fit_summary(save=True):
    """This model's fits, one row. A: gain from the order terms, AIC with order minus without, per model (negative:
    better). B, C: contraction weights g_A and g_V (1 = no order effect). D: first-interval bias b_A (filled) and
    b_V (open) in % (positive: the first interval seems longer). The model comparison itself is fig_aic_heatmap
    (a delta-AIC bar panel that repeated it was dropped on 6 Dec 2026). Saved as fig_fit_summary_cue."""
    import matplotlib.pyplot as plt
    from . import model_figures as MF
    from . import style as St
    t = table()
    t = t.assign(d_aic_order=t.aic - t.aic_no_order)
    pids = [p for p in D.analysed_participants() if p in set(t.participant)]
    fig, (axA, axC, axD, axE) = plt.subplots(1, 4, figsize=(17, 4.4))
    x = np.arange(len(pids))
    h = 0.8 / len(M.MODELS)
    for j, m in enumerate(M.MODELS):
        sty = St.MODEL_STYLE[m]
        tm = t[t.model == m].set_index("participant").reindex(pids)
        xx = x + (j - 1) * h
        axA.bar(xx, tm.d_aic_order, width=h, color=sty["color"], alpha=0.85, label=sty["label"])
        axC.scatter(xx, tm.g_a, color=sty["color"], marker=sty["marker"], s=45, zorder=3)
        axD.scatter(xx, tm.g_v, color=sty["color"], marker=sty["marker"], s=45, zorder=3)
        for col, filled, dx in (("b_a_pct", True, -h / 4), ("b_v_pct", False, h / 4)):
            axE.scatter(xx + dx, tm[col], marker=sty["marker"], s=42, edgecolors=sty["color"],
                        facecolors=sty["color"] if filled else "white", linewidths=1.3, zorder=3)
    axA.set_ylabel("ΔAIC: with order − without")
    axA.set_title("Gain from the order terms", fontsize=plt.rcParams["axes.titlesize"] * 0.8)
    axA.legend(fontsize=9, loc="lower left")
    for ax, name in ((axC, "Auditory contraction g_A"), (axD, "Visual contraction g_V")):
        ax.axhline(1, **St.GUIDE)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("g (1 = no contraction)")
        ax.set_title(name, fontsize=plt.rcParams["axes.titlesize"] * 0.8)
    axE.axhline(0, **St.GUIDE)
    axE.set_ylabel("First-interval bias (%)")
    axE.set_title("First-interval bias: b_A filled, b_V open", fontsize=plt.rcParams["axes.titlesize"] * 0.8)
    for ax in (axA, axC, axD, axE):
        ax.set_xticks(x)
        ax.set_xticklabels(pids)
    axA.axhline(0, color="black", lw=1)
    St.panel_labels([axA, axC, axD, axE])
    fig.tight_layout()
    return _save(fig, "fig_fit_summary_cue", save)


def posterior_by_conflict(pid, n_gh=64):
    """Causal inference with order (this model): mean posterior P(C=1) for the standard interval (m_A around
    500 ms, m_V around 500 ms + conflict) at every conflict and noise level, averaged over the standard coming
    second (cues as measured) and first (both cues contracted, m' = g m + (1 - g) log 0.5 + b; the observer keeps its
    sensory sigmas, as in the likelihood). Gauss-Hermite quadrature."""
    prm = fit(pid, "causal", verbose=False)["params"]
    x, w = np.polynomial.hermite.hermgauss(n_gh)
    x, w = np.sqrt(2) * x, w / np.sqrt(np.pi)
    rows = []
    for noise, tag in ((D.NOISE_LOW, "low"), (D.NOISE_HIGH, "high")):
        sa, sv = prm[f"sigma_a_{tag}"], prm["sigma_v"]
        pc = prm.get("p_c", prm.get(f"p_c_{tag}"))
        for c in sorted(design(pid).main.conflict.unique()):
            post = []
            for contracted in (False, True):
                mu_a, s_a = contract(M.LOG_STD, sa, prm["g_a"], prm["b_a"]) if contracted else (M.LOG_STD, sa)
                lv = np.log(D.STANDARD_S + c)
                mu_v, s_v = contract(lv, sv, prm["g_v"], prm["b_v"]) if contracted else (lv, sv)
                post.append(float(w @ M.posterior_common((mu_a + s_a * x)[:, None], (mu_v + s_v * x)[None, :],
                                                         sa, sv, pc) @ w))
            rows.append(dict(participant=pid, noise=noise, conflict_ms=int(round(1000 * c)), posterior=np.mean(post),
                             posterior_standard_second=post[0], posterior_standard_first=post[1], prior=pc))
    return pd.DataFrame(rows)


def bimodal_noise_table(pids=None, versions=("joint",) + tuple(INFLATION)):
    """Shared single-cue / bimodal sigma (the main fits) against inflated bimodal sigma (versions infl1: one factor k
    on sigma_A and sigma_V in bimodal trials; infl2: k_A, k_V), from the saved fits only (nothing is fitted here).
    One row per participant, model and version with AIC, -ln L (also split: ll_single = single-cue trials, ll_main =
    bimodal trials, log likelihoods), the factors, the fitted sigma_V next to sigma_V from the single-cue blocks alone
    (fit_unimodal), and the bimodal visual weight at low and high noise, w_V = (k_A s_A)^2 / ((k_A s_A)^2 +
    (k_V s_V)^2). versions may include the two-step ones ("twostep", "twostep_infl1", "twostep_infl2"); their AIC
    leaves out the three sigmas taken from the single-cue trials, which are in the likelihood too, so compare AIC
    between models within a version only, and versions by -ln L. Missing fits are left out."""
    pids = pids or D.analysed_participants()
    rows = []
    for pid in pids:
        state = "complete" if D.status(pid)["complete"] else "partial"
        sv_uni = fit_unimodal(pid)["params"]["sigma_v"]          # sigma_V from the single-cue blocks alone
        for m in M.MODELS:
            for version in versions:
                f = fit_path(pid, m, state, None if version == "joint" else version)
                if not f.exists():
                    continue
                r = json.loads(f.read_text())
                q = r["params"]
                k = q.get("infl", 1.0)
                ka, kv = q.get("infl_a", k), q.get("infl_v", k)
                lp = r["loglik_parts"]
                row = dict(participant=pid, status=state, model=m, version=version, aic=r["aic"], nll=r["nll"],
                           n_params=r["n_params"], ll_single=lp.get("uni_a", 0.0) + lp.get("uni_v", 0.0),
                           ll_main=lp.get("main", 0.0), k_a=ka, k_v=kv, p_c=q.get("p_c", np.nan),
                           sigma_v=q["sigma_v"], sigma_v_unimodal=sv_uni)
                for nz in ("low", "high"):
                    sa, sv = ka * q[f"sigma_a_{nz}"], kv * q["sigma_v"]
                    row[f"w_v_{nz}"] = sa ** 2 / (sa ** 2 + sv ** 2)
                rows.append(row)
    return pd.DataFrame(rows)


def _summed_ci(d, n_boot=10000, seed=0):
    """Sum over participants and its 95% interval from resampling participants."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].sum(1)
    return d.sum(), *np.percentile(boots, [2.5, 97.5])


TWOSTEP = ("twostep", "twostep_infl1", "twostep_infl2")
TWOSTEP_OF = dict(zip(TWOSTEP, ("joint",) + tuple(INFLATION)))      # two-step version -> joint version, same factors


def fig_bimodal_noise(t=None, save=True):
    """Is the bimodal sensory noise the single-cue noise? Joint fits (all parameters fitted to all trials), A-E. A:
    AIC with inflated bimodal sigma minus AIC with the shared sigma (the main fits), per participant and model; infl1
    filled, infl2 open (negative: inflation fits better after paying for its parameters). B: infl1 factor k. C: infl2
    factors k_A (filled) and k_V (open). D: fitted sigma_V over sigma_V from the single-cue blocks alone, shared
    (filled) and infl2 (open): with shared sigma, fusion and causal inference inflate sigma_V to get the low bimodal
    visual weight and so misfit the visual block. E: summed Delta AIC against forced fusion of the same version, with
    95% intervals from resampling participants. Two-step fits (the three sigmas fixed at the single-cue blocks' fit,
    the rest fitted to all trials; versions twostep, twostep_infl1, twostep_infl2), F-I, drawn when saved. F: as E
    (symlog axis). G, H: as B, C. I: -ln L lost by fixing the sigmas, two-step minus the joint fit with the same
    factors, summed over participants. Only participants with every version of all three models enter B-I; A shows
    every saved pair."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from . import style as St
    t = bimodal_noise_table(versions=("joint",) + tuple(INFLATION) + TWOSTEP) if t is None else t
    pids = list(dict.fromkeys(t.participant))
    a = t.pivot_table(index=["participant", "model"], columns="version", values="aic")
    nll = t.pivot_table(index=["participant", "model"], columns="version", values="nll")
    two = all(v in a.columns for v in TWOSTEP)
    full = [p for p in pids if all((p, m) in a.index and a.loc[(p, m)].notna().all() for m in M.MODELS)]
    offs = {"fusion": -0.22, "causal": 0.0, "switching": 0.22}
    fig, grid = plt.subplots(3 if two else 2, 3, figsize=(17, 15.8 if two else 10.5))
    axes = list(grid.ravel())
    if not two:
        grid[1, 2].axis("off")
    x = {p: i for i, p in enumerate(pids)}
    small = plt.rcParams["axes.titlesize"] * 0.75
    ax = axes[0]
    for m in M.MODELS:
        sty = St.MODEL_STYLE[m]
        for version, filled in (("infl1", True), ("infl2", False)):
            d = a.xs(m, level="model")
            d = (d[version] - d["joint"]).dropna() if version in d else pd.Series(dtype=float)
            ax.scatter([x[p] + offs[m] for p in d.index], d.values, marker=sty["marker"], s=55, zorder=3,
                       facecolors=sty["color"] if filled else "white", edgecolors=sty["color"], linewidths=1.4)
    ax.axhline(0, **St.GUIDE)
    ax.set_ylabel("AIC inflated − AIC shared")
    ax.set_title("A. Joint fits: gain from inflating bimodal σ (one factor filled, k_A, k_V open)", fontsize=small)
    tk = t[t.participant.isin(full)]
    factor_panels = [(axes[1], "infl1", (("k_a", True),), "B. Joint fits: one factor k"),
                     (axes[2], "infl2", (("k_a", True), ("k_v", False)), "C. Joint fits, one per sense: k_A filled, k_V open")]
    if two:
        factor_panels += [(axes[6], "twostep_infl1", (("k_a", True),), "G. Two-step fits: one factor k"),
                          (axes[7], "twostep_infl2", (("k_a", True), ("k_v", False)),
                           "H. Two-step fits, one per sense: k_A filled, k_V open")]
    for ax, version, cols, title in factor_panels:
        for m in M.MODELS:
            sty = St.MODEL_STYLE[m]
            d = tk[(tk.model == m) & (tk.version == version)]
            for col, filled in cols:
                ax.scatter([x[p] + offs[m] for p in d.participant], d[col], marker=sty["marker"], s=55, zorder=3,
                           facecolors=sty["color"] if filled else "white", edgecolors=sty["color"], linewidths=1.4)
        ax.axhline(1, **St.GUIDE)
        ax.set_yscale("log")
        ax.set_ylim(0.25, 6)
        St.plain_log_y(ax)
        ax.set_ylabel("factor on bimodal σ (1 = none)")
        ax.set_title(title, fontsize=small)
    ax = axes[3]
    for m in M.MODELS:
        sty = St.MODEL_STYLE[m]
        for version, filled in (("joint", True), ("infl2", False)):
            d = tk[(tk.model == m) & (tk.version == version)]
            ax.scatter([x[p] + offs[m] for p in d.participant], d.sigma_v / d.sigma_v_unimodal, marker=sty["marker"],
                       s=55, zorder=3, facecolors=sty["color"] if filled else "white", edgecolors=sty["color"],
                       linewidths=1.4)
    ax.axhline(1, **St.GUIDE)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 6)
    St.plain_log_y(ax)
    ax.set_ylabel("fitted σ_V / visual-block σ_V")
    ax.set_title("D. Joint fits, σ_V: shared σ filled, one per sense open", fontsize=small)
    for ax in [axes[k] for k in ((0, 1, 2, 3, 6, 7) if two else (0, 1, 2, 3))]:
        ax.set_xticks(range(len(pids)))
        ax.set_xticklabels(pids)
        ax.set_xlim(-0.6, len(pids) - 0.4)

    def comparison(ax, versions, labels):
        for i, version in enumerate(versions):
            for m, dx in (("causal", -0.12), ("switching", 0.12)):
                d = [a.loc[(p, m), version] - a.loc[(p, "fusion"), version] for p in full]
                s, lo, hi = _summed_ci(d)
                sty = St.MODEL_STYLE[m]
                ax.errorbar(i + dx, s, yerr=[[s - lo], [hi - s]], fmt=sty["marker"], color=sty["color"], ms=8,
                            capsize=4, lw=1.4)
        ax.axhline(0, **St.GUIDE)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel("summed ΔAIC vs fusion")
    comparison(axes[4], ("joint", "infl1", "infl2"), ["shared σ", "one factor", "k_A, k_V"])
    axes[4].set_title(f"E. Joint fits: model comparison (N = {len(full)})", fontsize=small)
    if two:
        ax = axes[5]
        comparison(ax, TWOSTEP, ["no factor", "one factor", "k_A, k_V"])
        ax.set_yscale("symlog", linthresh=100, linscale=0.8)
        ticks = [0, -50, -100, -200, -500, -1000, -2000]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v:g}".replace("-", "−") for v in ticks])
        ax.set_ylim(-3000, 30)
        ax.set_title(f"F. Two-step fits: model comparison (N = {len(full)}; symlog axis)", fontsize=small)
        ax = axes[8]
        for i, version in enumerate(TWOSTEP):
            for m in M.MODELS:
                sty = St.MODEL_STYLE[m]
                c = sum(nll.loc[(p, m), version] - nll.loc[(p, m), TWOSTEP_OF[version]] for p in full)
                ax.scatter(i + offs[m], c, marker=sty["marker"], s=70, zorder=3, color=sty["color"])
        ax.set_yscale("log")
        ax.set_ylim(30, 2000)
        St.plain_log_y(ax)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["no factor", "one factor", "k_A, k_V"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylabel("summed −ln L, two-step − joint")
        ax.set_title("I. Fit lost by taking σ from the single-cue blocks", fontsize=small)
    handles = [Line2D([], [], color=St.MODEL_STYLE[m]["color"], marker=St.MODEL_STYLE[m]["marker"], ls="",
                      label=St.MODEL_STYLE[m]["label"]) for m in M.MODELS]
    handles += [Line2D([], [], color="none", label="filled / open: see panel titles")]
    if two:
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   fontsize=plt.rcParams["legend.fontsize"] * 1.3)
    else:
        fig.tight_layout()
        grid[1, 2].legend(handles=handles, loc="center", frameon=False, fontsize=plt.rcParams["legend.fontsize"] * 1.3)
    return _save(fig, "fig_bimodal_noise", save)


def main(argv=None):
    """python -m avdur_analysis.order_models_cue [--pids KJ] [--models fusion] [--workers 7] [--refit]
    [--versions joint unifixed]"""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pids", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=list(M.MODELS), choices=list(M.MODELS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--versions", nargs="+", default=["joint"], choices=list(VERSIONS))
    a = ap.parse_args(argv)
    t = fit_all(a.pids, tuple(a.models), a.workers, a.refit, tuple(a.versions))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
