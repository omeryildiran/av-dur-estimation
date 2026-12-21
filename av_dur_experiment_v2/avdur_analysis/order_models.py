"""Order-aware observer models (exploratory, 19 Nov 2026): the three models of models.py plus memory
contraction of the first interval, so presentation order is part of the likelihood (reviewer 1).

Why: with the test second, psychometric sigma is 35-80% lower in nearly every condition, and the PSE
moves in opposite directions for the two orders (raw fig5_order). A noisier first interval cannot do
that (the comparison noise is the same whichever interval holds the test).

Internal-reference model (Dyjas, Bausenhart & Ulrich 2012, "internal reference model" of 2IFC): the
estimate of the FIRST interval is pulled toward a remembered reference duration before the comparison,
    e1' = g * e1 + (1 - g) * ref         (g = weight of the first interval's own estimate, ref in log s)
and the second interval's estimate is used as it is. Each model's own estimate e (fusion, switching,
causal inference, or the single cue in the unimodal blocks) is unchanged. So:
    test first:  the test is contracted, curve flatter by 1/g, PSE shifted by (1 - g)(log 0.5 - ref) / g
    test second: the standard is contracted, slope unchanged, a conflict moves the PSE g times as far
g = 1 gives back the models of models.py exactly (checked in check()). g and ref are shared by every block
(unimodal auditory, unimodal visual, main) of a participant: 2 parameters more than models.py.

Likelihood: the CDF of one interval's estimate on a grid over the prior box (single cue and fusion: the
inverse of tn_mean, exact; switching: the mixture of the two single-cue CDFs; causal inference:
models.CausalNoiseLevel.cdf), then P(test longer) = integral of (1 - F_test(phi(y))) dF_standard(y), with
phi(y) = (y - c) / g for test first and g y + c for test second (c = (1 - g) ref). No Monte Carlo.
Cells are (block, noise, conflict, test level, order). Fits: results/model_fits_order/<state>/, apart from
the main fits.
Variant (23 Nov 2026): order_models_cue.py contracts each cue's measurement toward its own reference instead
of the interval estimate (the order effect differs by modality in the unimodal blocks).
MAIN MODEL (4 Dec 2026, user): the contraction of each cue is the one order model presented; this module's
interval contraction is kept as its simpler special case (g_A = g_V, ref_A = ref_V), which fits worse. The
prediction and figure functions below (simulated_summary, fig_pooled, fig_predictions, predicted_curves,
fig_psychometric) take variant=VARIANT = "cue" by default; pass variant="interval" for this module's model.
PREDICTED PSE AND SIGMA (6 Dec 2026, user; as in v1): simulate, then fit. Each model's fit is run through the
experiment N_SIM = 1000 times (simulated_fits, simulated_summary): the main experiment as designed (the same
staircases, trial numbers and balance of test-first and test-second trials in every condition, the order sequence
and the easy trials drawn afresh in each simulated experiment), run with the model answering, so the test durations
follow the model's answers (simulate_designed); the single-cue blocks use the participant's own trials. Every simulated dataset is fitted from scratch with the data's psychometric function and lapse groups. The
line is the median, the band the 95% range: how far an experiment like this one would scatter if the model were
true (trial sampling and staircase placement at the fitted parameters, not parameter uncertainty). The psychometric-curve figures keep each
model's own curve (predicted_curves): a single psychometric function cannot follow the two steps of the switching
curve at large conflicts. predicted_pf and predicted_pf_pooled (expected answers, no spread; the pooled one on a
fixed grid) are no longer used by the figures.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

from . import data as D
from . import fitting as F
from . import models as M

FIT_DIR = D.RESULTS / "model_fits_order"
E = np.linspace(M.BOX[0], M.BOX[1], M.N_E)            # grid of estimates (log s)
EXTRA_BOUNDS = dict(g_first=(0.05, 1.0), ref=M.BOX)
FIRST = 1                                              # order code: 1 test first, 2 test second
VARIANT = "cue"                                        # main order model: contraction of each cue


# ── CDF of one interval's estimate on E ──────────────────────────────────────

def cdf_single(mu, s):
    """Estimate tn_mean(m, s), m ~ N(mu, s): F(e) = Phi((h(e) - mu) / s), h the inverse of tn_mean."""
    g, m = M._inverse_tn(s)
    f = ndtr((np.interp(E, g, m) - np.asarray(mu, float)[..., None]) / s)
    f[..., -1] = 1.0
    return f


def cdf_fusion(mu_a, mu_v, sa, sv):
    w_a, w_v, sc = M.weights(sa, sv)
    return cdf_single(w_a * np.asarray(mu_a) + w_v * np.asarray(mu_v), sc)


def cdf_switching(mu_a, mu_v, sa, sv, p_v):
    return (1 - p_v) * cdf_single(mu_a, sa) + p_v * cdf_single(mu_v, sv)


# ── comparison with contraction of the first interval ────────────────────────

def p_order(f_test, f_std, order, g, ref):
    """P(test estimate > standard estimate) after contraction of the first interval. f_test, f_std: (n, N_E)
    CDFs on E (rows paired); order: (n,) 1 = test first, 2 = test second."""
    c = (1 - g) * ref
    y = 0.5 * (E[1:] + E[:-1])
    df = np.diff(np.concatenate([np.zeros((len(f_std), 1)), f_std], axis=1), axis=1)[:, 1:]
    y0_mass = f_std[:, :1]                                     # mass at the lower edge (practically 0)
    phi = np.where(np.asarray(order)[:, None] == FIRST, (y[None, :] - c) / g, g * y[None, :] + c)
    ft = np.stack([np.interp(phi[i], E, f_test[i], left=0.0, right=1.0) for i in range(len(f_test))])
    ft0 = np.array([np.interp((E[0] - c) / g if o == FIRST else g * E[0] + c, E, f_test[i], left=0.0, right=1.0)
                    for i, o in enumerate(order)])
    return np.sum((1 - ft) * df, axis=1) + (1 - ft0) * y0_mass[:, 0]


def _rows_cdf(keys, make):
    """CDFs for every row from one CDF per unique key (rows share stimulus levels)."""
    uniq, idx = np.unique(np.round(np.asarray(keys, float), 10), axis=0, return_inverse=True)
    return np.stack([make(*np.atleast_1d(k)) for k in uniq])[idx.ravel()]


def p_unimodal_order(log_t, order, s, g, ref):
    f_t = _rows_cdf(log_t, lambda t: cdf_single(t, s))
    f_s = np.repeat(cdf_single(M.LOG_STD, s)[None], len(f_t), axis=0)
    return p_order(f_t, f_s, order, g, ref)


def p_main_order(model, prm, noise, log_t, log_sv, order):
    key = F._noise_key(noise)
    sa, sv = prm[f"sigma_a_{key}"], prm["sigma_v"]
    if model == "fusion":
        cdf = lambda ma, mv: cdf_fusion(ma, mv, sa, sv)
    elif model == "switching":
        p_v = prm[f"p_switch_{key}"]
        cdf = lambda ma, mv: cdf_switching(ma, mv, sa, sv, p_v)
    elif model == "causal":
        cn = M.CausalNoiseLevel(sa, sv, prm.get("p_c", prm.get(f"p_c_{key}")))
        cdf = cn.cdf
    else:
        raise ValueError(model)
    f_t = _rows_cdf(log_t, lambda t: cdf(t, t))
    f_s = _rows_cdf(log_sv, lambda s: cdf(M.LOG_STD, s))
    return p_order(f_t, f_s, order, prm["g_first"], prm["ref"])


# ── design, likelihood, fit ──────────────────────────────────────────────────

def design(pid):
    """Binomial cells as fitting.design, split by presentation order (column order)."""
    uni, _ = D.load_unimodal(pid)
    main, _ = D.load(pid, "main")
    cells = lambda d, by: (d[d["order"].isin([1, 2])].assign(log_t=np.log(d["testDurS"].astype(float)).round(10))
                           .groupby(by + ["order", "log_t"])["chose_test"].agg(k="sum", n="count").reset_index())
    ua = cells(uni[uni.task == "unimodal_auditory"], ["noise"]) if not uni.empty else pd.DataFrame()
    uv = cells(uni[uni.task == "unimodal_visual"], []) if not uni.empty else pd.DataFrame()
    mm = cells(main, ["noise", "conflict"]) if not main.empty else pd.DataFrame()
    if not mm.empty:
        mm["log_sv"] = np.log(D.STANDARD_S + mm["conflict"])
    base = F.design(pid)
    return F.Design(pid, ua, uv, mm, base.files, int(ua.n.sum() + uv.n.sum() + mm.n.sum()))


def param_names(model, order=True):
    return F.param_names(model) + (["g_first", "ref"] if order else [])


def cell_probabilities(model, prm, des):
    prm = dict(prm)
    prm.setdefault("g_first", 1.0)
    prm.setdefault("ref", M.LOG_STD)
    g, ref, lam = prm["g_first"], prm["ref"], prm["lapse"]
    out = {}
    if not des.uni_a.empty:
        p = np.empty(len(des.uni_a))
        for noise, c in des.uni_a.groupby("noise"):
            i = des.uni_a.index.get_indexer(c.index)
            p[i] = p_unimodal_order(c.log_t.to_numpy(), c.order.to_numpy(), prm[f"sigma_a_{F._noise_key(noise)}"], g, ref)
        out["uni_a"] = lam / 2 + (1 - lam) * p
    if not des.uni_v.empty:
        out["uni_v"] = lam / 2 + (1 - lam) * p_unimodal_order(des.uni_v.log_t.to_numpy(), des.uni_v.order.to_numpy(),
                                                              prm["sigma_v"], g, ref)
    if not des.main.empty:
        p = np.empty(len(des.main))
        for noise, c in des.main.groupby("noise"):
            i = des.main.index.get_indexer(c.index)
            p[i] = p_main_order(model, prm, noise, c.log_t.to_numpy(), c.log_sv.to_numpy(), c.order.to_numpy())
        out["main"] = lam / 2 + (1 - lam) * p
    return out


def neg_log_lik(theta, model, des, names, parts=False):
    probs = cell_probabilities(model, dict(zip(names, theta)), des)
    ll = {k: F._binom_ll(p, getattr(des, k).k.to_numpy(), getattr(des, k).n.to_numpy()) for k, p in probs.items()}
    return ll if parts else -sum(ll.values())


def _bounds(names):
    return [EXTRA_BOUNDS[n] if n in EXTRA_BOUNDS else b for n, b in zip(names, F._bounds(names))]


def _starts(des, model, n_starts, seed):
    """The main fits' starts for the shared parameters, plus a spread of (g_first, ref)."""
    base = F._starts(des, F.param_names(model), n_starts, seed)
    gs = [0.7, 0.5, 0.9, 0.35, 0.8, 0.6, 0.45, 0.95]
    refs = M.LOG_STD + np.array([0.0, -0.2, 0.2, -0.4, 0.1, 0.3, -0.1, 0.4])
    return [np.concatenate([b, [gs[i % 8], refs[i % 8]]]) for i, b in enumerate(base)]


def fit_path(pid, model, state):
    return FIT_DIR / state / f"{pid}_{model}.json"


def fit(pid, model, n_starts=F.N_STARTS, seed=0, refit=False, verbose=True):
    """Fit one participant (saved; reused until the data change)."""
    des = design(pid)
    if des.main.empty:
        return None
    state = "complete" if D.status(pid)["complete"] else "partial"
    names = param_names(model)
    key = F._key(des, model, names, n_starts, seed, dict(order_model="contraction_v1", e_grid=len(E)))
    path = fit_path(pid, model, state)
    if not refit and path.exists():
        rec = json.loads(path.read_text())
        if rec.get("fingerprint") == key:
            return rec
    t0, bounds, starts = time.time(), _bounds(names), []
    for x0 in _starts(des, model, n_starts, seed):
        r = minimize(neg_log_lik, x0, args=(model, des, names), method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=500))
        starts.append(dict(start=[float(v) for v in x0], x=[float(v) for v in r.x], nll=float(r.fun),
                           converged=bool(r.success), n_eval=int(r.nfev)))
        if verbose:
            print(f"[order fit] {pid} {model}: start {len(starts)}/{n_starts} -log L {r.fun:.2f}", flush=True)
    best = min(starts, key=lambda s: s["nll"])
    k, n = len(names), des.n_trials
    rec = dict(participant=pid, status=state, model=model, fingerprint=key, params=dict(zip(names, best["x"])),
               ref_ms=float(1000 * np.exp(best["x"][names.index("ref")])), nll=best["nll"], n_params=k,
               n_trials=n, aic=2 * k + 2 * best["nll"], bic=k * np.log(n) + 2 * best["nll"],
               loglik_parts=neg_log_lik(np.array(best["x"]), model, des, names, parts=True),
               n_near_best=int(sum(s["nll"] < best["nll"] + 0.5 for s in starts)), starts=starts,
               data_files=des.files, fitted=dt.datetime.now().isoformat(timespec="seconds"),
               seconds=round(time.time() - t0, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    for other in ("complete", "partial"):
        if other != state:
            fit_path(pid, model, other).unlink(missing_ok=True)
    path.write_text(json.dumps(rec, indent=2))
    return rec


def _job(args):
    return fit(*args)


def fit_all(pids=None, models=M.MODELS, workers=1, refit=False):
    pids = pids or D.analysed_participants()
    jobs = [(p, m, F.N_STARTS, 0, refit) for p in pids for m in models]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_job, jobs))
    else:
        recs = [_job(j) for j in jobs]
    return table([r for r in recs if r is not None])


def table(recs=None):
    """One row per saved order-model fit, with the matching main fit's AIC (no order) for comparison."""
    if recs is None:
        recs = [json.loads(p.read_text()) for p in sorted(FIT_DIR.glob("*/*.json"))]
    rows = []
    for r in recs:
        base = F.fit(r["participant"], r["model"], verbose=False)
        rows.append(dict(participant=r["participant"], status=r["status"], model=r["model"], nll=r["nll"],
                         aic=r["aic"], aic_no_order=base["aic"], d_aic_order=r["aic"] - base["aic"],
                         n_near_best=r["n_near_best"], seconds=r["seconds"], ref_ms=r["ref_ms"], **r["params"]))
    return pd.DataFrame(rows)


def check(pid="KJ", tol=2e-3):
    """g_first = 1 must give the main fits' -log L at their parameters (order-split cells, same P)."""
    des = design(pid)
    out = {}
    for model in M.MODELS:
        rec = F.fit(pid, model, verbose=False)
        prm = dict(rec["params"], g_first=1.0, ref=M.LOG_STD)
        names = list(prm)
        nll = neg_log_lik(np.array([prm[n] for n in names]), model, des, names)
        out[model] = (nll, rec["nll"])
        assert abs(nll - rec["nll"]) < tol * abs(rec["nll"]), (model, nll, rec["nll"])
    return out


def main(argv=None):
    """python -m avdur_analysis.order_models [--pids KJ] [--models fusion] [--workers 6] [--refit]"""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pids", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=list(M.MODELS), choices=list(M.MODELS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args(argv)
    t = fit_all(a.pids, tuple(a.models), a.workers, a.refit)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()


# ── predictions and figure ───────────────────────────────────────────────────

def _variant(variant):
    """The module of an order-model variant: "interval" (this one) or "cue" (order_models_cue.py)."""
    if variant == "cue":
        from . import order_models_cue
        return order_models_cue
    if variant != "interval":
        raise ValueError(variant)
    import sys
    return sys.modules[__name__]


def predicted_pf(pid, model, variant=VARIANT):
    """Psychometric fit (per condition and order) to the order model's expected answers in the main
    experiment, the same way the data are fitted (psychometric.py, lapse per noise level)."""
    from . import psychometric as P
    V = _variant(variant)
    rec = V.fit(pid, model, verbose=False)
    des = V.design(pid)
    p = V.cell_probabilities(model, rec["params"], des)["main"]
    mm = des.main
    noise = np.where(np.isclose(mm.noise, D.NOISE_LOW), "low", "high")
    cond = [f"AV_{n}_{int(round(1000 * c)):+d}|{P.ORDER_NAMES[int(o)]}" for n, c, o in zip(noise, mm.conflict, mm.order)]
    agg = pd.DataFrame(dict(condition=cond, x=mm.log_t - M.LOG_STD, k=mm.n * p, n=mm.n.astype(float)))
    f = P.fit_cells(agg, pd.Series({c: c.split("_")[1] for c in agg.condition.unique()}))
    rows = []
    for c, mu, sig in zip(f.conditions, f.mu, f.sigma):
        base, _, order = c.partition("|")
        rows.append(dict(participant=pid, model=model, noise=D.NOISE_LOW if "_low_" in base else D.NOISE_HIGH,
                         conflict_ms=int(base.split("_")[2]), order=order, sigma=sig,
                         shift_ms=float(P.derived(mu, sig)["shift_ms"])))
    return pd.DataFrame(rows)


POOL_GRID = np.linspace(-1.5, 1.5, 61)                 # x = log(t / 0.5) grid for the pooled prediction


def predicted_pf_pooled(pid, model, variant=VARIANT):
    """The order model's prediction with test first and test second pooled: the average of the two orders'
    predicted curves, P = (P_test_first + P_test_second) / 2, on one fixed grid of test durations (POOL_GRID,
    same n per point), fitted with the psychometric function the data get. Using the same grid for both orders
    and every condition makes the pooled line depend only on the model, not on which test durations the
    staircases happened to present in each order (which made the lines zigzag when fitted at the real trials)."""
    from . import psychometric as P
    V = _variant(variant)
    rec = V.fit(pid, model, verbose=False)
    des = V.design(pid)
    conds = des.main[["noise", "conflict", "log_sv"]].drop_duplicates()
    grid = pd.DataFrame([dict(noise=r.noise, conflict=r.conflict, log_sv=r.log_sv, order=o,
                              log_t=M.LOG_STD + x, k=0.0, n=1.0)
                         for r in conds.itertuples() for o in (1, 2) for x in POOL_GRID])
    des = F.Design(des.pid, des.uni_a, des.uni_v, grid, des.files, des.n_trials)
    p = V.cell_probabilities(model, rec["params"], des)["main"]
    noise = np.where(np.isclose(grid.noise, D.NOISE_LOW), "low", "high")
    cond = [f"AV_{n}_{int(round(1000 * c)):+d}" for n, c in zip(noise, grid.conflict)]
    agg = (pd.DataFrame(dict(condition=cond, x=grid.log_t - M.LOG_STD, k=100 * p, n=100.0))
           .groupby(["condition", "x"], as_index=False)[["k", "n"]].sum())
    f = P.fit_cells(agg, pd.Series({c: c.split("_")[1] for c in agg.condition.unique()}))
    return pd.DataFrame([dict(participant=pid, model=model, noise=D.NOISE_LOW if "_low_" in c else D.NOISE_HIGH,
                              conflict_ms=int(c.split("_")[2]), mu=mu, sigma=sig,
                              shift_ms=float(P.derived(mu, sig)["shift_ms"]))
                         for c, mu, sig in zip(f.conditions, f.mu, f.sigma)])


# ── model predictions the way the data are fitted: simulate, then fit ──────────────────────────────────

N_SIM = 1000                                          # simulated datasets per participant, model and analysis
SIM_ANALYSES = ("main", "main_order", "unimodal_order")


def sim_dir(variant=VARIANT):
    return D.RESULTS / f"model_sim_pf_{variant}"


def model_cells(pid, model, analysis="main", variant=VARIANT):
    """The cells of one of psychometric.py's analyses at the participant's own trials ("main": orders pooled,
    "main_order": per order, "unimodal_order": unimodal blocks per order), each with the model's P("test longer")
    from its fit (lapse included). Returns (cells: condition, x, n, p; lapse key: condition -> lapse group, as in
    the data's fits: one lapse per noise level in the main experiment, one for the auditory block with both noise
    levels and one for the visual block; the model's parameters)."""
    from . import order_models_cue as C
    from . import psychometric as P
    V = _variant(variant)
    prm = V.fit(pid, model, verbose=False)["params"]
    des = V.design(pid)
    prob = V.cell_probabilities(model, prm, des)
    if analysis in ("main", "main_order"):
        mm = des.main
        noise = np.where(np.isclose(mm.noise, D.NOISE_LOW), "low", "high")
        cond = [f"AV_{n}_{int(round(1000 * c)):+d}" for n, c in zip(noise, mm.conflict)]
        if analysis == "main_order":
            cond = [f"{c}|{P.ORDER_NAMES[int(o)]}" for c, o in zip(cond, mm.order)]
        cells = pd.DataFrame(dict(condition=cond, x=mm.log_t.to_numpy() - M.LOG_STD, n=mm.n.to_numpy(float),
                                  p=prob["main"]))
        key = {c: c.split("_")[1] for c in cond}
    elif analysis == "unimodal_order":
        cond, x, n = C._unimodal_conditions(des)
        cells = pd.DataFrame(dict(condition=cond, x=x, n=n, p=np.r_[prob.get("uni_a", []), prob.get("uni_v", [])]))
        key = {c: c[0] for c in cond}                     # "A" (both noise levels) or "V", as psychometric.py ("task")
    else:
        raise ValueError(analysis)
    return cells, pd.Series(key), prm


def _sim_paths(pid, model, analysis, variant):
    stem = f"{pid}_{model}_{analysis}"
    return sim_dir(variant) / f"{stem}.npz", sim_dir(variant) / f"{stem}.json"


# Simulated experiments for the main analyses: the main experiment AS DESIGNED (6 Dec 2026, user), run with the model
# answering. Every condition gets the same staircases (2D1U from 50 ms, 1D3U from 950 ms, 3 parts x 17 trials, step
# reset at each part), the same balance of test-first and test-second trials in a fresh random sequence, and easy
# trials (50 and 2000 ms) dealt over the conditions afresh in each simulated experiment, so the test durations follow
# the model's own answers and nothing differs between conflicts except the model. Fitting the answers at the
# participant's real test durations made the orders-pooled lines bump up and down between conflicts (the pooled curve
# mixes a flat test-first and a steep test-second curve, so its fitted PSE depends on where the trials sit); replaying
# each participant's staircases as they ran halved the bumps but kept those of each condition's own history (order
# sequence, number of easy trials, a few missing trials).
STAIR_STEP = dict(init_step=0.16, step_factor=0.5, n_step_changes=2, ceiling=5.0)   # experiment_settings.STAIRCASE
FRAME_MAX = 400                                       # whole frames covered by the probability table (3.3 s)


def staircase_plan(pid):
    """The participant's main experiment as run (from the analysed trials): one row per trial with noise, conflict
    (s), order, part, kind ("staircase" or "lapse"), staircase id (noise, conflict, rule), its rule, its first
    level, and the trial's own level (used as it is for the lapse trials). Rows in the order each staircase ran.
    Also the frame rate and the floor of the levels."""
    d = D.load(pid, "main")[0]
    d = d[d.order.isin([1, 2])].copy()
    d["part"] = d["block"].astype(str)
    d = d.sort_values(["part", "trial_num"]).reset_index(drop=True)
    d["stair"] = np.where(d.kind == "staircase", d.audNoise.round(4).astype(str) + "|" + d.conflict_nominal.round(4)
                          .astype(str) + "|" + d.current_stair.astype(str), "")
    first = d[d.kind == "staircase"].groupby("stair").delta_dur_percents.first()
    d["start_level"] = d.stair.map(first)
    fr = float(d.frame_rate_hz.median())
    floor = min(-0.9, float(d.loc[d.kind == "staircase", "delta_dur_percents"].min()))
    plan = d[["noise", "conflict", "order", "part", "kind", "stair", "current_stair", "start_level",
              "delta_dur_percents"]].rename(columns={"current_stair": "rule", "delta_dur_percents": "level"})
    return plan, fr, floor


def _probability_table(pid, model, plan, fr, variant):
    """The model's P("test longer") (lapse included) at every whole-frame test duration 1..FRAME_MAX, for each
    (noise, conflict, order) of the main experiment: dict -> array over frames (index 0 = 1 frame). plan: unused."""
    from . import fitting as F_
    V = _variant(variant)
    prm = V.fit(pid, model, verbose=False)["params"]
    des = V.design(pid)
    conds = des.main[["noise", "conflict", "log_sv"]].drop_duplicates()
    frames = np.arange(1, FRAME_MAX + 1)
    grid = pd.DataFrame([dict(noise=r.noise, conflict=r.conflict, log_sv=r.log_sv, order=o, log_t=np.log(f / fr),
                              k=0.0, n=1.0) for r in conds.itertuples() for o in (1, 2) for f in frames])
    p = V.cell_probabilities(model, prm, F_.Design(des.pid, des.uni_a, des.uni_v, grid, des.files, des.n_trials))["main"]
    table = {}
    for (noise, conflict, order), idx in grid.groupby(["noise", "conflict", "order"]).groups.items():
        table[(round(float(noise), 4), round(float(conflict), 4), int(order))] = p[np.asarray(idx)]
    return table


def run_staircases(plan, fr, floor, answer):
    """Run the plan's staircases (the rules of avdur.staircase.Staircase, step reset at each new part) for a batch
    of simulated observers. answer(row_index, frames) -> bool array (one per observer): the answer on that trial at
    those test durations. Returns frames (n_obs x n_rows) of every trial; lapse trials keep their fixed level."""
    n_rows = len(plan)
    out = None
    for sid, g in plan[plan.kind == "staircase"].groupby("stair", sort=False):
        rule = g.rule.iloc[0]
        n_down, n_up = int(rule[0]), int(rule[2])
        level = step = ts = ss = last = rev = rev0 = None
        prev_part = None
        for i, part in zip(g.index, g.part):
            if level is None:
                frames0 = answer.n_obs
                level = np.full(frames0, float(g.start_level.iloc[0]))
                step = np.full(frames0, STAIR_STEP["init_step"])
                ts, ss, last = np.zeros(frames0, int), np.zeros(frames0, int), np.zeros(frames0, int)
                rev, rev0 = np.zeros(frames0, int), np.zeros(frames0, int)
                prev_part = part
            if part != prev_part:                                  # Staircase.reset_step()
                step[:] = STAIR_STEP["init_step"]
                rev0 = rev.copy()
                prev_part = part
            f = np.maximum(np.round(0.5 * (1 + level) * fr), 1).astype(int)
            if out is None:
                out = np.zeros((len(level), n_rows), int)
            out[:, i] = f
            y = answer(i, f)
            ts, ss = np.where(y, ts + 1, 0), np.where(y, 0, ss + 1)
            down, up = y & (ts == n_down), ~y & (ss == n_up)
            ts, ss = np.where(down, 0, ts), np.where(up, 0, ss)
            move = np.where(down, -1, np.where(up, 1, 0))
            moving = move != 0
            is_rev = moving & (last != 0) & (move != last)
            rev = rev + is_rev
            step = np.where(is_rev, STAIR_STEP["init_step"] * STAIR_STEP["step_factor"]
                            ** np.minimum(rev - rev0, STAIR_STEP["n_step_changes"]), step)
            level = np.where(moving, np.clip(level + move * step, floor, STAIR_STEP["ceiling"]), level)
            last = np.where(moving, move, last)
    fixed = plan.kind != "staircase"
    out[:, fixed.to_numpy()] = np.maximum(np.round(0.5 * (1 + plan.level[fixed].to_numpy()) * fr), 1).astype(int)
    return out


def designed_plan(conflicts, noises=(D.NOISE_LOW, D.NOISE_HIGH), parts=None):
    """The main experiment as designed (experiment_settings.TASKS["main"], avdur.design): one row per trial with
    kind ("staircase" or "lapse"), staircase id and rule, starting level, part, cond (index into the noise x
    conflict list, staircase rows; -1 for easy trials, dealt per simulated experiment), pool (staircase rows: 1 if
    the trial is one of its test-first trials in that part, before the per-experiment shuffle), and for easy trials
    their level, order, noise index and slot (dealt over the conditions in turn, as avdur.design). parts: the main
    parts to run (a partial participant: the parts run so far); None: all. Returns (plan, floor, list of (noise,
    conflict))."""
    import experiment_settings as XS
    from avdur import design as AD
    cfg = XS.TASKS["main"]
    floor = cfg["floor"]
    blocks = [b for b in cfg["blocks"] if parts is None or b in parts]
    conds = [(n, c) for n in noises for c in conflicts]
    per_end = AD.n_easy(len(conflicts) * len(cfg["staircases"]) * cfg["trials_per_staircase"]) // 2
    rows = []
    for ci, (n, c) in enumerate(conds):
        for k, rule in enumerate(cfg["staircases"]):
            start = floor if AD.staircase_side(rule) > 0 else XS.STAIRCASE["start_top"]
            for part in blocks:
                pool = AD._orders(cfg["trials_per_staircase"], extra_first=(k % 2 == 0))
                rows += [dict(kind="staircase", stair=f"{ci}|{rule}", rule=rule, start_level=start, part=part, cond=ci,
                              pool=int(o == 1), level=np.nan, order=0, noise_i=-1, slot=-1) for o in pool]
    for ni in range(len(noises)):
        for part in blocks:
            for k, level in enumerate(cfg["lapse_levels"]):
                level = floor if level == "floor" else float(level)
                rows += [dict(kind="lapse", stair="", rule="", start_level=np.nan, part=part, cond=-1, pool=-1,
                              level=level, order=1 + (i + k) % 2, noise_i=ni, slot=(i + k * per_end) % len(conflicts))
                         for i in range(per_end)]
    return pd.DataFrame(rows), floor, conds


def simulate_designed(pid, model, n_sim=N_SIM, seed=0, variant=VARIANT, fr=120.0):
    """n_sim simulated main experiments as designed (designed_plan, run_staircases) with the model as the observer:
    returns frames, answers (n_sim x trials), cond (n_sim x trials, index into conds), order (n_sim x trials), conds,
    the frame rate and a fingerprint of the model's probability table. In each experiment the test-first/second
    sequence of every staircase is reshuffled within each part, and the easy trials of each noise level and part are
    dealt over the conflicts in a fresh random order."""
    V = _variant(variant)
    conflicts = sorted(V.design(pid).main.conflict.unique())
    plan, floor, conds = designed_plan(conflicts, parts=D.status(pid)["main_parts"])
    table = _probability_table(pid, model, None, fr, variant)
    P_ = np.stack([np.stack([table[(round(float(n), 4), round(float(c), 4), o)] for o in (1, 2)]) for n, c in conds])
    rng = np.random.default_rng(seed)
    R = len(plan)
    cond = np.tile(plan.cond.to_numpy(), (n_sim, 1))
    order = np.tile(plan.order.to_numpy(), (n_sim, 1))
    for _, g in plan[plan.kind == "staircase"].groupby(["stair", "part"], sort=False):
        idx = g.index.to_numpy()
        order[:, idx] = 2 - rng.permuted(np.tile(g.pool.to_numpy(), (n_sim, 1)), axis=1)
    lapse = plan[plan.kind == "lapse"]
    for (ni, part), g in lapse.groupby(["noise_i", "part"], sort=False):
        perm = np.argsort(rng.random((n_sim, len(conflicts))), axis=1)      # conflicts in a fresh order
        cond[:, g.index.to_numpy()] = ni * len(conflicts) + perm[:, g.slot.to_numpy()]
    answers = np.zeros((n_sim, R), bool)
    obs = np.arange(n_sim)

    def answer(i, f):
        y = rng.random(n_sim) < P_[cond[obs, i], order[obs, i] - 1, np.minimum(f, FRAME_MAX) - 1]
        answers[:, i] = y
        return y
    answer.n_obs = n_sim
    frames = run_staircases(plan, fr, floor, answer)
    for i in np.flatnonzero((plan.kind == "lapse").to_numpy()):
        answer(i, frames[:, i])
    tab = hashlib.sha1(P_.round(12).tobytes()).hexdigest()
    return frames, answers, cond, order, conds, fr, tab


def check_staircases(pid="BQ"):
    """run_staircases fed the participant's real answers against avdur.staircase.Staircase fed the same answers:
    the levels must agree on every trial. Returns the share of trials where the vectorised version reproduces the
    levels in the data (below 1 where trials are missing from the analysed data or a part ran with older rules)."""
    from avdur.staircase import Staircase
    plan, fr, floor = staircase_plan(pid)
    d = D.load(pid, "main")[0]
    d = d[d.order.isin([1, 2])].copy()
    d["part"] = d["block"].astype(str)
    y_real = d.sort_values(["part", "trial_num"]).chose_test.to_numpy().astype(bool)

    def answer(i, f):
        return np.array([y_real[i]])
    answer.n_obs = 1
    frames = run_staircases(plan, fr, floor, answer)[0]
    ref = np.zeros(len(plan), int)
    for sid, g in plan[plan.kind == "staircase"].groupby("stair", sort=False):
        st = Staircase(g.rule.iloc[0], floor, **STAIR_STEP)
        st.level = float(g.start_level.iloc[0])
        prev = g.part.iloc[0]
        for i, part in zip(g.index, g.part):
            if part != prev:
                st.reset_step()
                prev = part
            ref[i] = max(int(round(0.5 * (1 + st.level) * fr)), 1)
            st.update(bool(y_real[i]))
    stair = (plan.kind == "staircase").to_numpy()
    real = np.maximum(np.round(0.5 * (1 + plan.level.to_numpy()) * fr), 1).astype(int)
    return dict(same_as_class=bool(np.array_equal(frames[stair], ref[stair])),
                reproduces_data=float(np.mean(frames[stair] == real[stair])))


def simulated_fits(pid, model, analysis="main", n_sim=N_SIM, seed=0, variant=VARIANT, refit=False):
    """The model's simulated psychometric fits, with the data's psychometric function and lapse groups, each simulated
    dataset fitted from scratch like the data. "main" and "main_order": n_sim simulated main experiments as designed
    (simulate_designed: the designed staircases run with the model answering), fitted with orders pooled and per order
    (both saved together). "unimodal_order": answers simulated at the participant's own unimodal trials
    (psychometric.simulate_fits). Also the fit to the model's expected answers at the real trials (centre). Saved in
    results/model_sim_pf_<variant>/ and reused while the model's probabilities, the design and the settings are
    unchanged. Returns dict: conditions; centre and draws, each a dict of mu, sigma, lapse (draws: n_sim x
    n_conditions)."""
    from . import psychometric as P
    npz, meta = _sim_paths(pid, model, analysis, variant)
    fp = simulated_fits_fingerprint(pid, model, analysis, n_sim, seed, variant)
    if not refit and meta.exists() and json.loads(meta.read_text()).get("fingerprint") == fp:
        z = np.load(npz)
        return dict(conditions=[str(c) for c in z["conditions"]],
                    centre=dict(mu=z["c_mu"], sigma=z["c_sigma"], lapse=z["c_lapse"]),
                    draws=dict(mu=z["mu"], sigma=z["sigma"], lapse=z["lapse"]))
    if analysis not in ("main", "main_order"):
        cells, key, _ = model_cells(pid, model, analysis, variant)
        f0, draws = P.simulate_fits(cells, key, n_sim, seed)
        return _save_sim(pid, model, analysis, variant, fp, f0, draws, n_sim, seed, P.SIM_METHOD)
    frames, answers, cond, order, conds, fr, _ = simulate_designed(pid, model, n_sim, seed, variant)
    names = np.array([f"AV_{'low' if np.isclose(n, D.NOISE_LOW) else 'high'}_{int(round(1000 * c)):+d}" for n, c in conds],
                     dtype=object)
    onames = np.array(["", P.ORDER_NAMES[1], P.ORDER_NAMES[2]], dtype=object)
    x = np.log(frames / fr / D.STANDARD_S)
    result = None
    for a in ("main", "main_order"):
        c_a, k_a, _ = model_cells(pid, model, a, variant)
        f0 = P.fit_cells(c_a.assign(k=c_a.n * c_a.p)[["condition", "x", "k", "n"]], k_a)     # centre, real trials
        out = np.empty((n_sim, 3, len(f0.conditions)))
        for b in range(n_sim):
            lab = names[cond[b]] if a == "main" else names[cond[b]] + "|" + onames[order[b]]
            agg = (pd.DataFrame(dict(condition=lab, x=x[b], k=answers[b].astype(float), n=1.0))
                   .groupby(["condition", "x"], as_index=False)[["k", "n"]].sum())
            f = P.fit_cells(agg, k_a)
            if f.conditions != f0.conditions:
                raise RuntimeError("conditions changed between simulated experiments")
            out[b] = f.mu, f.sigma, f.lapse
        draws = dict(mu=out[:, 0], sigma=out[:, 1], lapse=out[:, 2])
        r = _save_sim(pid, model, a, variant, simulated_fits_fingerprint(pid, model, a, n_sim, seed, variant), f0,
                      draws, n_sim, seed, "designed")
        if a == analysis:
            result = r
    return result


def simulated_fits_fingerprint(pid, model, analysis, n_sim=N_SIM, seed=0, variant=VARIANT):
    """What simulated_fits' saved result depends on: the model's probabilities (through the cells of the real
    trials), for the main analyses the design, lapse groups, n_sim, seed, settings, method."""
    from . import psychometric as P
    cells, key, _ = model_cells(pid, model, analysis, variant)
    what = dict(cells=hashlib.sha1(cells.round(12).to_csv(index=False).encode()).hexdigest())
    method = P.SIM_METHOD
    if analysis in ("main", "main_order"):
        conflicts = sorted(_variant(variant).design(pid).main.conflict.unique())
        plan = designed_plan(conflicts, parts=D.status(pid)["main_parts"])[0]
        what.update(plan=hashlib.sha1(plan.round(10).to_csv(index=False).encode()).hexdigest(), step=STAIR_STEP,
                    frames=FRAME_MAX)          # the model's probabilities enter through the cells of the real trials
        method = "designed"
    return hashlib.sha1(json.dumps(dict(what, key=sorted(key.items()), n_sim=n_sim, seed=seed, settings=P.FIT_SETTINGS,
                                        method=method), sort_keys=True).encode()).hexdigest()[:12]


def _save_sim(pid, model, analysis, variant, fp, f0, draws, n_sim, seed, method):
    from . import psychometric as P
    npz, meta = _sim_paths(pid, model, analysis, variant)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, conditions=np.array(f0.conditions), c_mu=f0.mu, c_sigma=f0.sigma, c_lapse=f0.lapse,
                        **draws)
    meta.write_text(json.dumps(dict(participant=pid, model=model, analysis=analysis, variant=variant, fingerprint=fp,
                                    n_sim=n_sim, seed=seed, method=method, centre_at_bound=f0.at_bound,
                                    settings=P.FIT_SETTINGS, fitted=dt.datetime.now().isoformat(timespec="seconds")),
                               indent=2))
    return dict(conditions=list(f0.conditions), centre=dict(mu=f0.mu, sigma=f0.sigma, lapse=f0.lapse), draws=draws)


def simulated_summary(pid, model, analysis="main", variant=VARIANT, **kw):
    """One row per condition of the model's simulated psychometric fits (simulated_fits): median and 95% range over
    the simulated datasets (mu, sigma, shift_ms, pse_ms with _lo and _hi), the fit to the expected answers
    (_centre), and the share of datasets whose mu or sigma ended at a bound (frac_at_bound). Columns participant,
    model, condition, base_condition, order ("both" for "main"), and for the main experiment noise, conflict_ms."""
    from . import psychometric as P
    r = simulated_fits(pid, model, analysis, variant=variant, **kw)
    mu, sg = r["draws"]["mu"], r["draws"]["sigma"]
    dr = dict(mu=mu, sigma=sg, **P.derived(mu, sg))
    ce = dict(mu=r["centre"]["mu"], sigma=r["centre"]["sigma"], **P.derived(r["centre"]["mu"], r["centre"]["sigma"]))
    at_bound = ((np.abs(mu - P.MU_BOUNDS[0]) < 1e-4) | (np.abs(mu - P.MU_BOUNDS[1]) < 1e-4)
                | (np.abs(sg - P.SIGMA_BOUNDS[0]) < 1e-4) | (np.abs(sg - P.SIGMA_BOUNDS[1]) < 1e-4))
    rows = []
    for i, c in enumerate(r["conditions"]):
        base, _, order = c.partition("|")
        row = dict(participant=pid, model=model, condition=c, base_condition=base, order=order or "both")
        if base.startswith("AV_"):
            tag, cms = base.split("_")[1:3]
            row.update(noise=D.NOISE_LOW if tag == "low" else D.NOISE_HIGH, conflict_ms=int(cms))
        for name in ("mu", "sigma", "shift_ms", "pse_ms"):
            v = dr[name][:, i]
            row[name] = float(np.median(v))
            row[f"{name}_lo"], row[f"{name}_hi"] = (float(q) for q in np.percentile(v, [2.5, 97.5]))
            row[f"{name}_centre"] = float(ce[name][i])
        row["frac_at_bound"] = float(at_bound[:, i].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _sim_job(args):
    pid, model, analysis, variant, refit = args
    t0 = time.time()
    simulated_fits(pid, model, analysis, variant=variant, refit=refit)
    return f"[simulate] {pid} {model} {analysis}: {time.time() - t0:.1f} s"


def simulate_all(pids=None, models=M.MODELS, analyses=SIM_ANALYSES, variant=VARIANT, refit=False, workers=1):
    """Run (or load) simulated_fits for every participant, model and analysis (workers > 1: in parallel
    processes); prints the time of each."""
    jobs = [(pid, m, a, variant, refit) for pid in pids or fitted_pids("fusion", variant) for m in models for a in analyses]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for line in ex.map(_sim_job, jobs):
                print(line, flush=True)
    else:
        for j in jobs:
            print(_sim_job(j), flush=True)


def fig_pooled(who="all", col="shift_ms", variant=VARIANT, save=True):
    """Order-aware models with the two orders pooled: the same layout as model_figures.fig5_pse_models /
    fig6_sigma_models. Points: the data's main psychometric fits (orders pooled, bootstrap 95% CI). Lines and bands:
    each model's simulated psychometric fits (simulated_summary, "main": the main experiment as designed, run with
    the model answering, fitted the same way; median and 95% range over N_SIM simulated experiments). Saved as fig_pooled_<col>_<who>[_cue]."""
    from . import model_figures as MF
    pids = fitted_pids("fusion", variant)
    ylabel = "PSE shift (ms)" if col == "shift_ms" else "σ (log units, psychometric)"
    note = "Order models (" + ("contraction of each cue" if variant == "cue" else "contraction of the interval") + \
        "), test first and second pooled; lines and bands: median and 95% range of fits to data simulated from each model"
    pred_fn = lambda ps: predictions(ps, M.MODELS, variant, "main")
    return MF._fig_models(col, ylabel, who, "auto", save, f"fig_pooled_{col}", pids=pids, pred_fn=pred_fn,
                          save_fn=lambda fig, name, sv: _save(fig, name + ("_cue" if variant == "cue" else ""), sv),
                          note=note)




def fig_conflict(pids=None, variant=VARIANT, save=True):
    """PSE shift and psychometric sigma against conflict, test first and second pooled, in one figure. Rows:
    participants; columns: PSE low noise | PSE high noise | sigma low | sigma high; square panels with one y range
    for all participants and both noise levels (style.PSE_LIM, SIGMA_LIM; sigma on a log axis; an estimate beyond a limit is an open triangle at the
    edge). Points: the data's main psychometric fits (bootstrap 95% CI). Lines and bands: each model's simulated fits
    (simulated_summary "main": the main experiment as designed, run with the model answering, fitted the same way;
    median and 95% range of 1000 simulated experiments). Saved as fig_conflict_all[_cue]."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from . import psychometric as P
    from . import style as St
    pids = pids or fitted_pids("fusion", variant)
    meas = P.collect("main", pids)
    pred = predictions(pids, M.MODELS, variant, "main")
    cols = [("shift_ms", D.NOISE_LOW), ("shift_ms", D.NOISE_HIGH), ("sigma", D.NOISE_LOW), ("sigma", D.NOISE_HIGH)]
    lims = {(q, n): (St.SIGMA_LIM if q == "sigma" else St.PSE_LIM) for q, n in cols}
    fig, axes = plt.subplots(len(pids), 4, figsize=(13.5, 3.15 * len(pids) + 1.0), squeeze=False)
    for r, pid in enumerate(pids):
        mp, pp = meas[meas.participant == pid], pred[pred.participant == pid]
        for c, (q, noise) in enumerate(cols):
            ax = axes[r, c]
            lo, hi = lims[(q, noise)]
            color = St.NOISE_COLORS[noise]
            for m in M.MODELS:
                b = pp[(pp.model == m) & np.isclose(pp.noise, noise)].sort_values("conflict_ms")
                sty = St.MODEL_STYLE[m]
                ax.fill_between(b.conflict_ms, b[f"{q}_lo"], b[f"{q}_hi"], color=sty["color"], alpha=St.BAND_ALPHA[m],
                                lw=0, zorder=2)
                ax.plot(b.conflict_ms, b[q], color=sty["color"], ls=sty["ls"], lw=St.MODEL_LW, zorder=3)
            d = mp[np.isclose(mp.noise, noise)].sort_values("conflict_ms")
            inside = d[q].between(lo, hi)
            ax.errorbar(d.conflict_ms[inside], d[q][inside], yerr=[d[q][inside] - d[f"{q}_lo"][inside],
                        d[f"{q}_hi"][inside] - d[q][inside]], fmt="o", ms=4.5, color=color, capsize=2, lw=1.0, zorder=5)
            St.clip_marks(ax, d.conflict_ms, d[q], lo, hi, color)
            St.fixed_y(ax, q)
            if q != "sigma":
                ax.axhline(0, **St.GUIDE)
            ax.axvline(0, **St.GUIDE)
            ax.set_xlim(-520, 520)
            ax.set_xticks([-400, -200, 0, 200, 400])
            ax.set_box_aspect(1)
            ax.tick_params(labelsize=9)
            if r == 0:
                what = "PSE shift (ms)" if q == "shift_ms" else "σ (log units)"
                ax.set_title(f"{what}\n{St.NOISE_LABELS[noise].split(' (')[0]}", fontsize=11)
            if r == len(pids) - 1:
                ax.set_xlabel("Conflict (ms)", fontsize=10)
            else:
                ax.set_xticklabels([])
        axes[r, 0].set_ylabel(D.label(pid), fontsize=13)
    handles = [Line2D([], [], color="0.3", marker="o", ls="", label="Data (bootstrap 95% CI)")]
    handles += [Line2D([], [], color=St.MODEL_STYLE[m]["color"], ls=St.MODEL_STYLE[m]["ls"], lw=St.MODEL_LW,
                       label=St.MODEL_STYLE[m]["label"]) for m in M.MODELS]
    handles += [Patch(color="0.5", alpha=0.25, label="95% range of 1000 simulated experiments")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    return _save(fig, "fig_conflict_all" + ("_cue" if variant == "cue" else ""), save)


FIG_DIR = D.RESULTS / "figures" / "order_models"
ORDERS = (("test_first", "Test first"), ("test_second", "Test second"))
TESTED_MS = (50.0, 2000.0)


def _save(fig, name, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{name}.{ext}")
    return fig


def fitted_pids(model="switching", variant=VARIANT):
    V = _variant(variant)
    return [p for p in D.analysed_participants() if V.fit_path(p, model, "complete").exists() or V.fit_path(p, model, "partial").exists()]


def predictions(pids, models=M.MODELS, variant=VARIANT, analysis="main_order"):
    """The models' simulated psychometric fits (simulated_summary) for every participant and model."""
    return pd.concat([simulated_summary(p, m, analysis, variant) for p in pids for m in models], ignore_index=True)


def _ylim(ax, values, log=False):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return
    if log:
        ax.set_yscale("log")
        ax.set_ylim(max(v.min() / 1.6, 0.01), v.max() * 1.6)
        from . import style as St
        St.plain_log_y(ax)
    else:
        pad = 0.15 * (v.max() - v.min()) + 25
        ax.set_ylim(min(v.min(), 0) - pad, max(v.max(), 0) + pad)


def fig_predictions(who="all", col="shift_ms", models=M.MODELS, errorbar="auto", save=True, width=15.0,
                    grid=False, variant=VARIANT):
    """Data and order-model predictions, one column per noise level x order (test first | test second), so
    the flatter test-first curves and the smaller test-second conflict effect are visible directly.
    Points: the data fitted per condition and order (participant: bootstrap 95% CI; group: mean +/- SEM over
    participants). Lines: each model's simulated psychometric fits (simulated_summary, "main_order": the main
    experiment as designed, run with the model answering, fitted the same way; median over N_SIM simulated
    experiments), bands: their
    95% range (group: mean +/- SEM over participants). v1 model colours and line styles. col: "shift_ms" (PSE shift) or "sigma" (psychometric sigma, log axis). One y range for every
    participant and panel (style.PSE_LIM_ORDER / SIGMA_LIM; estimates beyond it are open triangles at the edge); a PSE outside the tested durations (50-2000 ms) is not drawn (the title says how
    many), and intervals may run off the panel. width: figure width in inches (narrower = larger text).
    grid: for one participant or the group, 2 x 2 panels (rows: noise level, columns: order).
    variant: "interval" (contraction of the interval estimate) or "cue" (of each cue, order_models_cue.py)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from . import psychometric as P
    from . import style as St
    pids = fitted_pids(models[0], variant)
    meas = P.collect("main_order", pids)
    meas = meas.assign(ok=meas.pse_ms.between(*TESTED_MS) & meas.at_bound.fillna("").astype(str).eq(""))
    pred = predictions(pids, models, variant)
    group = who == "group"
    rows = ["group"] if group else (pids if who == "all" else [who])
    mode = ("sem" if group else "ci") if errorbar == "auto" else errorbar
    log = col == "sigma"
    grid = grid and len(rows) == 1
    if grid:
        fig, ax2 = plt.subplots(2, 2, figsize=(width, 0.72 * width), sharex=True)
        axes = np.array(list(ax2.ravel()), dtype=object).reshape(1, 4)
    else:
        fig, axes = plt.subplots(len(rows), 4, figsize=(width, width / 15 * 3.5 * len(rows) + 0.6), squeeze=False,
                                 sharex=True)
    for row, who_r in zip(axes, rows):
        sel = pids if who_r == "group" else [who_r]
        mt_all, pr_all = meas[meas.participant.isin(sel)], pred[pred.participant.isin(sel)]
        seen, hidden = [], int((~mt_all.ok).sum())
        for j, (noise, (order, olabel)) in enumerate([(n, o) for n in (D.NOISE_LOW, D.NOISE_HIGH) for o in ORDERS]):
            ax = row[j]
            color = St.NOISE_COLORS[noise]
            mt = mt_all[np.isclose(mt_all.noise, noise) & (mt_all.order == order) & mt_all.ok]
            pr = pr_all[np.isclose(pr_all.noise, noise) & (pr_all.order == order)]
            for m in models:
                pm = pr[pr.model == m]
                line = pm.groupby("conflict_ms")[col].mean()
                sty = St.MODEL_STYLE[m]
                ax.plot(line.index, line.to_numpy(), color=sty["color"], ls=sty["ls"], lw=St.MODEL_LW, zorder=3)
                if not group and f"{col}_lo" in pm:              # simulated 95% range (not used for the y range)
                    b = pm.sort_values("conflict_ms")
                    ax.fill_between(b.conflict_ms, b[f"{col}_lo"], b[f"{col}_hi"], color=sty["color"],
                                    alpha=St.BAND_ALPHA[m], lw=0, zorder=2)
                elif group and len(sel) > 1:
                    g_ = pm.groupby("conflict_ms")[col]
                    sem = (g_.std(ddof=1) / np.sqrt(g_.size())).reindex(line.index)
                    ax.fill_between(line.index, line - sem, line + sem, color=sty["color"], alpha=St.BAND_ALPHA[m], lw=0,
                                    zorder=2)
                seen += list(line.to_numpy())
            mfc = color if order == "test_first" else "white"
            for c, g in mt.groupby("conflict_ms"):
                if group:
                    v = g[col].to_numpy()
                    y = v.mean()
                    e = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 and mode == "sem" else None
                else:
                    r = g.iloc[0]
                    y, e = r[col], [[r[col] - r[f"{col}_lo"]], [r[f"{col}_hi"] - r[col]]]
                lo_, hi_ = St.SIGMA_LIM if log else St.PSE_LIM_ORDER
                if lo_ <= y <= hi_:
                    ax.errorbar(c, y, yerr=e, fmt="o", color=color, mfc=mfc, ms=6, capsize=2, lw=1.1, zorder=4)
                else:
                    St.clip_marks(ax, [c], [y], lo_, hi_, color)
                seen.append(y)
            ax.axvline(0, **St.GUIDE)
            if not log:
                ax.axhline(0, **St.GUIDE)
            if who_r == rows[0]:
                ax.set_title(f"{St.NOISE_LABELS[noise].split(' (')[0]}, {olabel.lower()}",
                             fontsize=plt.rcParams["axes.titlesize"] * 0.8)
        for ax in row:
            St.fixed_y(ax, col, St.PSE_LIM_ORDER)
            ax.set_box_aspect(1)
        label = f"Group (N = {len(pids)})" if group else who_r
        if hidden:
            label += f"\n({hidden} off-range PSEs not drawn)"
        ylab = "PSE shift (ms)" if col == "shift_ms" else "σ (log units, psychometric)"
        row[0].set_ylabel(f"{label}\n{ylab}")
        if grid:
            row[2].set_ylabel(ylab)
        for ax in row[1:]:
            ax.tick_params(labelleft=True)
    for ax in (axes[0][2:] if grid else axes[-1]):
        ax.set_xlabel("Conflict (ms)")
    handles = [Line2D([], [], color="0.3", marker="o", ls="", label="Data, test first"),
               Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="Data, test second")]
    handles += [Line2D([], [], color=St.MODEL_STYLE[m]["color"], ls=St.MODEL_STYLE[m]["ls"], lw=St.MODEL_LW,
                       label=St.MODEL_STYLE[m]["label"] + (" + cue contraction" if variant == "cue" else " + contraction"))
                for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=5 if width >= 14 and not grid else 3,
               bbox_to_anchor=(0.5, -0.06 if grid else -0.02 - (0.03 if width >= 14 else 0.09) / len(rows)))
    bars = "bootstrap 95% CI" if mode == "ci" else "SEM over participants" if mode == "sem" else str(mode)
    title = "Order models, contraction of each cue" if variant == "cue" else "Order models"
    pred = ("median and 95% range of fits to data simulated from each model" if mode == "ci"
            else "mean ± SEM over participants of the models' simulated fits")
    fig.suptitle(f"{title}: data (error bars: {bars}) and predictions (lines and bands: {pred})", y=1.0)
    fig.tight_layout()
    return _save(fig, f"fig_predictions_{col}_{who}" + ("_cue" if variant == "cue" else ""), save)


def fig_fit_summary(save=True, layout="row"):
    """A: how much contraction improves each model (AIC with order minus without; negative: better).
    B: model comparison with order, delta AIC vs forced fusion per participant and summed (95% interval from
    resampling participants). C, D: the fitted contraction weight g_first and reference duration ref.
    layout: "row" (1 x 4) or "grid" (2 x 2, for a page)."""
    import matplotlib.pyplot as plt
    from . import model_figures as MF
    from . import style as St
    t = table()
    pids = [p for p in D.participants() if p in set(t.participant)]
    if layout == "grid":
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1.5, 1, 1]))
    x = np.arange(len(pids))
    h = 0.8 / len(M.MODELS)
    for j, m in enumerate(M.MODELS):
        sty = St.MODEL_STYLE[m]
        tm = t[t.model == m].set_index("participant").reindex(pids)
        axes[0].bar(x + (j - 1) * h, tm.d_aic_order, width=h, color=sty["color"], alpha=0.85, label=sty["label"])
        axes[2].scatter(x + (j - 1) * h, tm.g_first, color=sty["color"], marker=sty["marker"], s=45, zorder=3)
        axes[3].scatter(x + (j - 1) * h, tm.ref_ms, color=sty["color"], marker=sty["marker"], s=45, zorder=3)
    axes[0].set_ylabel("ΔAIC: with order - without")
    axes[0].set_title("Gain from contraction", fontsize=plt.rcParams["axes.titlesize"] * 0.8)
    axes[0].legend(fontsize=10, loc="lower left")
    dl = MF.delta_aic(t).drop(columns="fusion")
    g = MF.group_delta(t).set_index("model").drop(index="fusion")
    xs = np.arange(len(pids) + 1)
    h2 = 0.8 / dl.shape[1]
    for j, m in enumerate(dl.columns):
        sty = St.MODEL_STYLE[m]
        vals = list(dl[m].reindex(pids)) + [g.loc[m, "summed"]]
        xx = xs + (j - (dl.shape[1] - 1) / 2) * h2
        axes[1].bar(xx, vals, width=h2, color=sty["color"], alpha=0.85)
        axes[1].errorbar(xx[-1], g.loc[m, "summed"], yerr=[[g.loc[m, "summed"] - g.loc[m, "lo"]],
                         [g.loc[m, "hi"] - g.loc[m, "summed"]]], color="black", capsize=5, lw=1.4)
    axes[1].axvline(len(pids) - 0.5, color="0.7", lw=1)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(pids + ["Summed"])
    axes[1].set_ylabel("ΔAIC vs forced fusion")
    axes[1].set_title("Models with contraction (negative: better than fusion)",
                      fontsize=plt.rcParams["axes.titlesize"] * 0.8)
    axes[2].axhline(1, **St.GUIDE)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("g_first (1 = no contraction)")
    axes[3].axhline(1000 * D.STANDARD_S, **St.GUIDE)
    axes[3].set_ylabel("Reference duration ref (ms)")
    for ax in (axes[0], axes[2], axes[3]):
        ax.set_xticks(x)
        ax.set_xticklabels(pids)
    for ax in axes[:2]:
        ax.axhline(0, color="black", lw=1)
    St.panel_labels(axes)
    fig.tight_layout()
    return _save(fig, "fig_fit_summary", save)


def fig_aic_heatmap(save=True):
    """Model comparison as delta AIC vs forced fusion, per participant plus the sum over participants:
    A without order (the main fits), B with memory contraction (each model compared with forced fusion that
    also has contraction). Both panels share one colour scale (as in model_figures.fig2_aic_heatmap); negative (red) is better than fusion."""
    import matplotlib.pyplot as plt
    from . import model_figures as MF
    from . import style as St
    t = table()
    status = t.drop_duplicates("participant").set_index("participant").status
    panels = [("aic_no_order", "Without order"), ("aic", "With memory contraction")]
    dls = []
    for crit, _ in panels:
        dl = MF.delta_aic(t, crit=crit)
        dl.loc["Summed"] = dl.sum()
        dls.append(dl)
    lim = max(10.0, max(np.nanmax(np.abs(d.drop(index="Summed").to_numpy())) for d in dls))
    n_r, n_c = dls[0].shape
    fig, axes = plt.subplots(1, 2, figsize=(2.0 + 3.4 * n_c, 1.4 + 0.65 * n_r), sharey=True)
    for ax, dl, (_, title) in zip(axes, dls, panels):
        im = ax.imshow(dl.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), v in np.ndenumerate(dl.to_numpy()):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=12,
                    
                    color="white" if abs(v) > 0.6 * lim else "black")
        ax.axhline(n_r - 1.5, color="black", lw=1.5)
        ax.set_xticks(range(n_c))
        ax.set_xticklabels([St.MODEL_STYLE[m]["label"].replace(" ", "\n") for m in dl.columns])
        ax.set_title(title, fontsize=plt.rcParams["axes.titlesize"] * 0.85)
    axes[0].set_yticks(range(n_r))
    axes[0].set_yticklabels([f"{p} ({status[p]})" if p in status else p for p in dls[0].index])
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label("ΔAIC vs forced fusion\n(negative: better)")
    St.panel_labels(axes)
    return _save(fig, "fig_aic_heatmap", save)


def predicted_curves(pid, model, variant=VARIANT, ms=None):
    """The order model's P("test longer") on a dense grid of test durations (ms) for every condition and order:
    DataFrame noise, conflict_ms, order (1 test first, 2 test second), ms, p (lapse included)."""
    V = _variant(variant)
    ms = np.geomspace(40, 2300, 120) if ms is None else np.asarray(ms, float)
    rec = V.fit(pid, model, verbose=False)
    des = V.design(pid)
    conds = des.main[["noise", "conflict", "log_sv"]].drop_duplicates()
    grid = pd.DataFrame([dict(noise=r.noise, conflict=r.conflict, log_sv=r.log_sv, order=o, log_t=np.log(m / 1000),
                              k=0.0, n=1.0, ms=m) for r in conds.itertuples() for o in (1, 2) for m in ms])
    sub = F.Design(des.pid, des.uni_a, des.uni_v, grid.drop(columns="ms"), des.files, des.n_trials)
    grid["p"] = V.cell_probabilities(model, rec["params"], sub)["main"]
    grid["conflict_ms"] = np.round(1000 * grid.conflict).astype(int)
    return grid[["noise", "conflict_ms", "order", "ms", "p"]]


def fig_psychometric(model, variant=VARIANT, pids=None, save=True):
    """Psychometric curves of one order model with all conflicts overlaid: one row per participant, columns low and
    high auditory noise; test first and second pooled. Points: binned data (orders pooled; shade = conflict, size ~
    trials). Lines: the model's own predicted curve per conflict (predicted_curves: P("test longer") computed from
    each participant's fit, the average of its test-first and test-second curves), deliberately not a psychometric
    function fitted to simulated answers: at large conflicts the switching curve has two steps with a flat stretch
    between them (at the probability of judging the standard by the flash), which a single psychometric function
    cannot follow. Saved as fig_psychometric_<model>[_cue]."""
    import matplotlib.pyplot as plt
    from . import raw_figures as RF
    from . import style as St
    pids = pids or fitted_pids(model, variant)
    noises = (D.NOISE_LOW, D.NOISE_HIGH)
    fig, axes = plt.subplots(len(pids), 2, figsize=(11, 3.9 * len(pids)), squeeze=False, sharex=True, sharey=True)
    for r, (row, pid) in enumerate(zip(axes, pids)):
        trials = D.load(pid, "main")[0]
        trials = trials[trials.order.isin([1, 2])]
        cv = predicted_curves(pid, model, variant).groupby(["noise", "conflict_ms", "ms"], as_index=False).p.mean()
        for ax, noise in zip(row, noises):
            cn = cv[np.isclose(cv.noise, noise)]
            conflicts = sorted(cn.conflict_ms.unique())
            for k, c in enumerate(conflicts):
                color = St.conflict_color(noise, k, len(conflicts))
                line = cn[cn.conflict_ms == c]
                ax.plot(line.ms, line.p, color=color, lw=St.MODEL_LW, zorder=3, label=f"{c:+d}")
                sel = trials[np.isclose(trials.noise, noise) & (trials.conflict_ms == c)]
                RF._points(ax, RF.binned(sel), color, 0.35)
            RF._pf_axes(ax)
            ax.set_title(f"{pid}: {St.NOISE_LABELS[noise].split(' (')[0].lower()}", fontsize=13)
            if r < len(pids) - 1:
                ax.set_xlabel("")
        row[1].set_ylabel("")
    for ax in axes[-1]:
        St.legend_outside(ax, "below", ncol=5, title="Conflict, visual - auditory standard (ms)", fontsize=10,
                          title_fontsize=11)
    fig.suptitle(f"{St.MODEL_STYLE[model]['label']}, order model (" +
                 ("contraction of each cue" if variant == "cue" else "contraction of the interval") +
                 "), test first and second pooled", y=1.0, fontsize=15)
    fig.tight_layout()
    return _save(fig, f"fig_psychometric_{model}" + ("_cue" if variant == "cue" else ""), save)
