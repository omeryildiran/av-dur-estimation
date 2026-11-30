"""Order-aware models with contraction of each cue (exploratory, 23 Nov 2026): a variant of order_models.py
in which memory contraction acts on the first interval's auditory and visual measurements separately, each
toward its own reference, before the observer combines them.

Why: order_models.py contracts the first interval's final estimate with one (g, ref) for every block, so it
predicts the same PSE shift and sigma ratio between the two orders in the auditory and the visual unimodal
blocks. The data differ by modality for 3 of 4 participants (bootstrap of the unimodal_order fits, 23 Nov:
EK has a strong auditory order effect and none in vision, BQ the reverse, MZ a clear visual one and an
auditory one near zero); only KJ has the same effect in every block.

Model: in the first interval each cue's measurement is contracted before the estimate is formed,
    m_A' = g_A m_A + (1 - g_A) ref_A,     m_V' = g_V m_V + (1 - g_V) ref_V          (log s)
so m_A' ~ N(g_A mu_A + c_A, g_A sigma_A), c_A = (1 - g_A) ref_A, and likewise for vision. The observer then
forms that interval's estimate exactly as in models.py (single cue, fusion, switching, causal inference)
with the sensory sigmas sigma_A, sigma_V: it does not know that its memory trace was contracted
(assumption). The second interval is used as it is.
  unimodal blocks: separate (g, ref) for audition (both noise levels) and vision.
  main blocks:     the order effect follows from the combination rule. Fusion weights the two contracted
                   cues, switching mixes the two single-cue order effects, causal inference sees a
                   contracted conflict (g_A m_A - g_V m_V) in the first interval.
g_A = g_V = 1 gives models.py exactly; g_A = g_V and ref_A = ref_V gives order_models.py for the unimodal
blocks and switching, and for fusion up to the boxcar prior's edge effects (both in check()). Causal
inference differs there, because a contracted conflict changes the posterior of a common cause.
4 parameters more than models.py, 2 more than order_models.py; g in [0.05, 1] as in order_models.py.

Likelihood: the CDF of each interval's estimate on the grid E (as in order_models.py), with the measurement
distribution (mean, sd) kept apart from the observer's sigma; P(test longer) = integral of
(1 - F_test) dF_standard, the first interval's CDF built from the contracted cues. No Monte Carlo
(mc_check() compares with simulation). Fits: results/model_fits_order_cue/<state>/.

    python -m avdur_analysis.order_models_cue --workers 7
"""

from __future__ import annotations

import datetime as dt
import json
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
EXTRA = ("g_a", "ref_a", "g_v", "ref_v")
EXTRA_BOUNDS = dict(g_a=(0.05, 1.0), ref_a=M.BOX, g_v=(0.05, 1.0), ref_v=M.BOX)
design = O.design


# ── CDF of one interval's estimate on E, measurement sd apart from the observer's sigma ─────────────

def contract(mu, s, g, ref):
    """Mean and sd of g m + (1 - g) ref for m ~ N(mu, s)."""
    return g * mu + (1 - g) * ref, g * s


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

def p_unimodal(log_t, order, s, g, ref):
    first = (np.asarray(order) == FIRST).astype(float)

    def make(mu, contracted):
        mu_g, s_g = contract(mu, s, g, ref) if contracted else (mu, s)
        return cdf_single(mu_g, s_g, s)
    f_t = O._rows_cdf(np.c_[log_t, first], make)
    f_s = O._rows_cdf(np.c_[np.full(len(first), M.LOG_STD), 1 - first], make)
    return p_compare(f_t, f_s)


def p_main(model, prm, noise, log_t, log_sv, order):
    key = F._noise_key(noise)
    sa, sv = prm[f"sigma_a_{key}"], prm["sigma_v"]
    cn = M.CausalNoiseLevel(sa, sv, prm.get("p_c", prm.get(f"p_c_{key}"))) if model == "causal" else None

    def make(mu_a, mu_v, contracted):
        a = contract(mu_a, sa, prm["g_a"], prm["ref_a"]) if contracted else (mu_a, sa)
        v = contract(mu_v, sv, prm["g_v"], prm["ref_v"]) if contracted else (mu_v, sv)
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
    prm = dict(dict(g_a=1.0, ref_a=M.LOG_STD, g_v=1.0, ref_v=M.LOG_STD), **prm)
    lam = prm["lapse"]
    out = {}
    if not des.uni_a.empty:
        p = np.empty(len(des.uni_a))
        for noise, c in des.uni_a.groupby("noise"):
            i = des.uni_a.index.get_indexer(c.index)
            p[i] = p_unimodal(c.log_t.to_numpy(), c.order.to_numpy(), prm[f"sigma_a_{F._noise_key(noise)}"],
                              prm["g_a"], prm["ref_a"])
        out["uni_a"] = lam / 2 + (1 - lam) * p
    if not des.uni_v.empty:
        out["uni_v"] = lam / 2 + (1 - lam) * p_unimodal(des.uni_v.log_t.to_numpy(), des.uni_v.order.to_numpy(),
                                                        prm["sigma_v"], prm["g_v"], prm["ref_v"])
    if not des.main.empty:
        p = np.empty(len(des.main))
        for noise, c in des.main.groupby("noise"):
            i = des.main.index.get_indexer(c.index)
            p[i] = p_main(model, prm, noise, c.log_t.to_numpy(), c.log_sv.to_numpy(), c.order.to_numpy())
        out["main"] = lam / 2 + (1 - lam) * p
    return out


def neg_log_lik(theta, model, des, names, parts=False):
    probs = cell_probabilities(model, dict(zip(names, theta)), des)
    ll = {k: F._binom_ll(p, getattr(des, k).k.to_numpy(), getattr(des, k).n.to_numpy()) for k, p in probs.items()}
    return ll if parts else -sum(ll.values())


# ── fit ──────────────────────────────────────────────────────────────────────

def _bounds(names):
    return [EXTRA_BOUNDS[n] if n in EXTRA_BOUNDS else b for n, b in zip(names, F._bounds(names))]


def _starts(des, model, n_starts, seed):
    """Start 1: the order_models.py fit (same g and ref for both cues). The rest: the main fits' starts for
    the shared parameters and a spread of (g, ref) per cue."""
    base = F._starts(des, F.param_names(model), n_starts, seed)
    gs = [0.7, 0.5, 0.9, 0.35, 0.8, 0.6, 0.45, 0.95]
    refs = M.LOG_STD + np.array([0.0, -0.2, 0.2, -0.4, 0.1, 0.3, -0.1, 0.4])
    starts = [np.concatenate([b, [gs[i % 8], refs[i % 8], gs[(i + 3) % 8], refs[(i + 5) % 8]]])
              for i, b in enumerate(base)]
    if O.fit_path(des.pid, model, "complete").exists() or O.fit_path(des.pid, model, "partial").exists():
        prm = O.fit(des.pid, model, verbose=False)["params"]
        g, r = prm["g_first"], prm["ref"]
        starts[0] = np.array([prm[n] for n in F.param_names(model)] + [g, r, g, r])
    return starts


def fit_path(pid, model, state):
    return FIT_DIR / state / f"{pid}_{model}.json"


def fit(pid, model, n_starts=F.N_STARTS, seed=0, refit=False, verbose=True):
    """Fit one participant (saved; reused until the data change)."""
    des = design(pid)
    if des.main.empty:
        return None
    state = "complete" if D.status(pid)["complete"] else "partial"
    names = param_names(model)
    key = F._key(des, model, names, n_starts, seed, dict(order_model="cue_contraction_v1", e_grid=len(E)))
    path = fit_path(pid, model, state)
    if not refit and path.exists():
        rec = json.loads(path.read_text())
        if rec.get("fingerprint") == key:
            return rec
    t0, bounds, starts = time.time(), _bounds(names), []
    for x0 in _starts(des, model, n_starts, seed):
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize(neg_log_lik, x0, args=(model, des, names), method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=500))
        starts.append(dict(start=[float(v) for v in x0], x=[float(v) for v in r.x], nll=float(r.fun),
                           converged=bool(r.success), n_eval=int(r.nfev)))
        if verbose:
            print(f"[cue fit] {pid} {model}: start {len(starts)}/{n_starts} -log L {r.fun:.2f}", flush=True)
    best = min(starts, key=lambda s: s["nll"])
    k, n = len(names), des.n_trials
    prm = dict(zip(names, best["x"]))
    rec = dict(participant=pid, status=state, model=model, fingerprint=key, params=prm,
               ref_a_ms=float(1000 * np.exp(prm["ref_a"])), ref_v_ms=float(1000 * np.exp(prm["ref_v"])),
               nll=best["nll"], n_params=k, n_trials=n, aic=2 * k + 2 * best["nll"],
               bic=k * np.log(n) + 2 * best["nll"],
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
    pids = pids or [p for p in D.participants() if D.status(p)["main_parts"]]
    jobs = [(p, m, F.N_STARTS, 0, refit) for p in pids for m in models]
    jobs.sort(key=lambda j: j[1] != "causal")           # the slow causal fits first
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_job, jobs))
    else:
        recs = [_job(j) for j in jobs]
    return table([r for r in recs if r is not None])


def fitted_pids(model="switching"):
    return [p for p in D.participants() if fit_path(p, model, "complete").exists() or fit_path(p, model, "partial").exists()]


def table(recs=None):
    """One row per saved fit, with the AIC of the same model without order and with order_models.py."""
    if recs is None:
        recs = [json.loads(p.read_text()) for p in sorted(FIT_DIR.glob("*/*.json"))]
    rows = []
    for r in recs:
        base = F.fit(r["participant"], r["model"], verbose=False)
        inter = O.fit(r["participant"], r["model"], verbose=False)
        rows.append(dict(participant=r["participant"], status=r["status"], model=r["model"], nll=r["nll"],
                         aic=r["aic"], aic_no_order=base["aic"], aic_interval=inter["aic"],
                         d_aic_vs_interval=r["aic"] - inter["aic"], n_near_best=r["n_near_best"],
                         seconds=r["seconds"], ref_a_ms=r["ref_a_ms"], ref_v_ms=r["ref_v_ms"], **r["params"]))
    return pd.DataFrame(rows)


# ── checks ───────────────────────────────────────────────────────────────────

def check(pid="KJ", g=0.6, ref=float(np.log(0.45))):
    """1. g_A = g_V = 1 gives the main fits' -log L (models.py) at their parameters.
    2. g_A = g_V = g, ref_A = ref_V = ref against order_models.py's cell probabilities (max |difference|).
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
        here = cell_probabilities(model, dict(prm, g_a=g, ref_a=ref, g_v=g, ref_v=ref), des)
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
            ma = prm["g_a"] * ma + (1 - prm["g_a"]) * prm["ref_a"]
            mv = prm["g_v"] * mv + (1 - prm["g_v"]) * prm["ref_v"]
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
        prm = dict(O.fit(pid, model, verbose=False)["params"], g_a=0.45, ref_a=float(np.log(0.38)),
                   g_v=0.75, ref_v=float(np.log(0.65)))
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


def unimodal_order_effects(pids=None):
    """Order effect per unimodal block: data (psychometric.py "unimodal_order", 95% bootstrap interval) and
    each order model's prediction (its expected answers fitted the same way, lapse per block).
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
        des = design(pid)
        cond, x, n = _unimodal_conditions(des)
        lapse_key = pd.Series({c: c.split("|")[0] for c in set(cond)})
        for variant in ("interval", "cue"):
            V = O._variant(variant)
            for model in M.MODELS:
                prob = V.cell_probabilities(model, V.fit(pid, model, verbose=False)["params"], des)
                p = np.r_[prob.get("uni_a", []), prob.get("uni_v", [])]
                f = P.fit_cells(pd.DataFrame(dict(condition=cond, x=x, k=n * p, n=n)), lapse_key)
                for b, (pr, sr) in _ratios(np.asarray(f.mu), np.asarray(f.sigma), list(f.conditions)).items():
                    rows.append(dict(participant=pid, block=b, source=variant, model=model, pse_ratio=float(pr),
                                     sigma_ratio=float(sr)))
    return pd.DataFrame(rows)


def _save(fig, name, save):
    return O._save(fig, name, save)


def fig_unimodal_order(t=None, save=True):
    """Unimodal order effects, data against both order models. Columns: participants; rows: PSE ratio
    (test first / test second) and sigma ratio (test second / test first), log axes, 1 = no order effect.
    Black: data with 95% bootstrap interval. Model markers: open = contraction of the interval estimate
    (order_models.py, one g and ref for every block), filled = contraction of each cue (this module)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from . import style as St
    t = unimodal_order_effects() if t is None else t
    pids = list(dict.fromkeys(t.participant))
    fig, axes = plt.subplots(2, len(pids), figsize=(3.4 * len(pids) + 1, 7.2), squeeze=False, sharex=True)
    offs = {"fusion": -0.08, "causal": 0.0, "switching": 0.08}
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
                for variant, dx, filled in (("interval", -0.3, False), ("cue", 0.3, True)):
                    for m in M.MODELS:
                        pm = tp[(tp.block == b) & (tp.source == variant) & (tp.model == m)]
                        if pm.empty:
                            continue
                        sty = St.MODEL_STYLE[m]
                        ax.plot(i + dx + offs[m], pm[q].iloc[0], ls="", marker=sty["marker"], ms=7, color=sty["color"],
                                mfc=sty["color"] if filled else "white", mew=1.4, zorder=3)
                        seen.append(pm[q].iloc[0])
            ax.axhline(1, **St.GUIDE)
            v = np.asarray([s for s in seen if np.isfinite(s) and s > 0])
            ax.set_yscale("log")
            if len(v):
                ax.set_ylim(min(v.min(), 1) / 1.25, max(v.max(), 1) * 1.25)
            St.plain_log_y(ax)
            ax.set_xticks(range(len(BLOCKS)))
            ax.set_xticklabels(["Aud.\nlow", "Aud.\nhigh", "Visual"])
            ax.set_xlim(-0.6, len(BLOCKS) - 0.4)
            if row == 0:
                ax.set_title(pid)
        axes[0, 0].set_ylabel("PSE test first / PSE test second")
        axes[1, 0].set_ylabel("σ test second / σ test first")
    handles = [Line2D([], [], color="black", marker="o", ls="", label="Data (95% CI)")]
    handles += [Line2D([], [], color=St.MODEL_STYLE[m]["color"], marker=St.MODEL_STYLE[m]["marker"], ls="",
                       label=St.MODEL_STYLE[m]["label"]) for m in M.MODELS]
    handles += [Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="Contraction of the interval (left)"),
                Line2D([], [], color="0.3", marker="o", ls="", label="Contraction of each cue (right)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Unimodal order effects: data and order models (1 = no order effect)", y=1.0)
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
                    fontweight="bold" if dl.index[i] == "Summed" else "normal",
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


def main(argv=None):
    """python -m avdur_analysis.order_models_cue [--pids KJ] [--models fusion] [--workers 7] [--refit]"""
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
