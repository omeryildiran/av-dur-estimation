"""Acerbi, Dokka, Angelaki & Ma (2018, PLoS Comput Biol 14:e1006110), visual-vestibular heading.
Data: github.com/lacerbi/visvest-causinf/data (MIT licence), copied to data_raw/acerbi2018/.

Task (the "implicit" causal-inference task we refit): on each trial the participant is moved (vestibular
heading s_vest) while seeing optic flow (visual heading s_vis, coherence 3 levels per participant) and reports
whether the SELF-MOTION was left or right of straight ahead. Unisensory blocks: vestibular only, and visual only
at each coherence. Disparity s_vest - s_vis in {0, ±5, ±10, ±20, ±40} deg. Unity judgments (a separate
"explicit" task, *_cause.mat) are not used here.

Columns of comp_dataset (VestBMS_convertDataNew.m): 1 trial type (1 vestibular only, 2 visual only, 4 bimodal
left/right), 2 vestibular heading, 3 visual heading, 5 response (1 left, 2 right; 0, 4, 5 missed), 7 visual
noise level (1 = 100% coherence, 2, 3 = lower), 8 coherence (%). Cleaning as the authors: missed trials
dropped, and subject 10's trials with |s_vis - s_vest| = 50 (out of range).

Models (same recipe as the duration study; avdur_analysis/fitting.py):
    every model   lapse; sigma_vest; sigma_vis_1..3 (per coherence); b_vest, b_vis (additive measurement
                  biases, so m ~ N(s + b, sigma)); criterion 0 (straight ahead).
    fusion        bimodal P from the reliability-weighted average.
    causal        + p_c; Gaussian prior N(0, sigma_p) on heading, sigma_p FIXED at the SD of the presented
                  vestibular headings (as the duration study fixes its prior to the test range).
    causal_sp     + p_c and a free sigma_p (robustness check).
    switching     + p_vis_1..3: probability of answering from the visual cue at each coherence.
    switching_rel switching with p_vis fixed to the optimal visual weight (no extra parameter; robustness check).
Noise is constant over heading in every model (Acerbi et al. found it grows with eccentricity; a limitation
shared by all five models here).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from . import engine as E
from . import observers as O

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "acerbi2018"
OUT = ROOT / "results" / "acerbi2018"
SUBJECTS = [1, 2, 3, 4, 6, 8, 10, 11, 12, 13, 16]          # those with left/right data
MODELS = ("fusion", "causal", "switching", "causal_sp", "switching_rel")
LEVELS = (1, 2, 3)


def load(sid):
    X = sio.loadmat(RAW / f"{sid}_causalinf_leftright.mat")["comp_dataset"]
    X = X[~np.isin(X[:, 4], [0, 4, 5]) & np.isin(X[:, 0], [1, 2, 4])]
    X = X[np.isnan(X[:, 2]) | np.isnan(X[:, 1]) | (np.abs(X[:, 2] - X[:, 1]) != 50)]
    kind = np.select([X[:, 0] == 1, X[:, 0] == 2], ["vest", "vis"], "bim")
    df = pd.DataFrame(dict(kind=kind, s_vest=X[:, 1], s_vis=X[:, 2], level=X[:, 6], coh=X[:, 7],
                           right=(X[:, 4] == 2).astype(int), session=X[:, 9]))
    df.loc[df.kind == "vest", ["s_vis", "level", "coh"]] = np.nan
    df.loc[df.kind == "vis", "s_vest"] = np.nan
    return df


def cells(df):
    by = ["kind", "level", "s_vest", "s_vis"]
    return (df.fillna({"level": 0, "s_vest": 999, "s_vis": 999}).groupby(by)["right"]
            .agg(k="sum", n="count").reset_index().replace(999, np.nan))


def param_names(model):
    names = ["lapse", "sigma_vest"] + [f"sigma_vis_{l}" for l in LEVELS] + ["b_vest", "b_vis"]
    if model in ("causal", "causal_sp"):
        names += ["p_c"]
    if model == "causal_sp":
        names += ["sigma_p"]
    if model == "switching":
        names += [f"p_vis_{l}" for l in LEVELS]
    return names


BOUNDS = dict(lapse=(0.0, 0.2), sigma=(0.2, 60.0), b=(-15.0, 15.0), p=(0.0, 1.0), sigma_p=(2.0, 200.0))


def _bounds(names):
    return [BOUNDS["lapse"] if n == "lapse" else BOUNDS["sigma_p"] if n == "sigma_p" else
            BOUNDS["sigma"] if n.startswith("sigma") else BOUNDS["b"] if n.startswith("b_") else BOUNDS["p"]
            for n in names]


def predict_bimodal(model, prm, c, sigma_p_fixed):
    """P(right) without lapse for the bimodal cells c (one DataFrame, any levels)."""
    out = np.empty(len(c))
    for lvl in LEVELS:
        m = (c.level == lvl).to_numpy()
        if not m.any():
            continue
        sx, sy = prm["sigma_vest"], prm[f"sigma_vis_{lvl}"]
        a = c.s_vest.to_numpy()[m] + prm["b_vest"]
        b = c.s_vis.to_numpy()[m] + prm["b_vis"]
        if model == "fusion":
            out[m] = O.p_cat_fusion(a, b, sx, sy)
        elif model.startswith("causal"):
            sp = prm.get("sigma_p", sigma_p_fixed)
            out[m] = O.p_cat_causal(a, b, sx, sy, prm["p_c"], sp=sp)
        elif model == "switching":
            out[m] = O.p_cat_switching(a, b, sx, sy, prm[f"p_vis_{lvl}"])
        elif model == "switching_rel":
            out[m] = O.p_cat_switching(a, b, sx, sy, 1 - O.opt_weight(sx, sy)[0])
        else:
            raise ValueError(model)
    return out


def predict(model, prm, c, sigma_p_fixed):
    """P(right) with lapse for every cell."""
    p = np.empty(len(c))
    v = (c.kind == "vest").to_numpy()
    p[v] = O.p_cat_unimodal(c.s_vest[v] + prm["b_vest"], prm["sigma_vest"])
    for lvl in LEVELS:
        m = ((c.kind == "vis") & (c.level == lvl)).to_numpy()
        p[m] = O.p_cat_unimodal(c.s_vis[m] + prm["b_vis"], prm[f"sigma_vis_{lvl}"])
    bm = (c.kind == "bim").to_numpy()
    p[bm] = predict_bimodal(model, prm, c[bm], sigma_p_fixed)
    return prm["lapse"] / 2 + (1 - prm["lapse"]) * p


def _x0(c, names):
    """First start: per-cue probit fits of the unimodal cells by grid search."""
    def uni(kind, lvl=None):
        d = c[(c.kind == kind) & ((c.level == lvl) if lvl else True)]
        s = d.s_vest if kind == "vest" else d.s_vis
        best = (-np.inf, 5.0, 0.0)
        for sig in np.geomspace(0.5, 40, 40):
            for b in np.linspace(-8, 8, 17):
                ll = E.binom_ll(0.01 + 0.98 * O.p_cat_unimodal(s + b, sig), d.k, d.n)
                best = max(best, (ll, sig, b))
        return best[1], best[2]
    sv, bv = uni("vest")
    vis = {l: uni("vis", l) for l in LEVELS}
    x = dict(lapse=0.02, sigma_vest=sv, b_vest=bv, b_vis=float(np.mean([v[1] for v in vis.values()])),
             p_c=0.5, sigma_p=20.0, **{f"sigma_vis_{l}": vis[l][0] for l in LEVELS},
             **{f"p_vis_{l}": 0.5 for l in LEVELS})
    return np.array([x[n] for n in names])


def problem(sid, model):
    df = load(sid)
    c = cells(df)
    names = param_names(model)
    sp_fixed = float(np.std(df.loc[df.kind == "bim", "s_vest"]))
    k, n = c.k.to_numpy(), c.n.to_numpy()

    def nll(theta):
        return -E.binom_ll(predict(model, dict(zip(names, theta)), c, sp_fixed), k, n)
    return E.FitProblem(model=model, names=names, bounds=_bounds(names), x0=_x0(c, names), nll=nll,
                        n_obs=int(n.sum()), key_data=f"{sid}:{len(df)}:{int(k.sum())}",
                        settings=dict(sigma_p_fixed=sp_fixed, n_gh=O.N_GH)), c, sp_fixed


def fit_one(sid, model, n_starts=8):
    prob, _, _ = problem(sid, model)
    return E.fit(prob, n_starts=n_starts, cache=OUT / "fits" / f"S{sid:02d}_{model}.json")


if __name__ == "__main__":                                  # python -m litfit.acerbi2018 [models...]
    import sys
    from concurrent.futures import ProcessPoolExecutor
    models = sys.argv[1:] or list(MODELS)
    jobs = [(s, m) for m in models for s in SUBJECTS]
    with ProcessPoolExecutor(max_workers=int(__import__("os").environ.get("NWORK", 7))) as ex:
        for (s, m), r in zip(jobs, ex.map(fit_one, *zip(*jobs))):
            print(f"S{s:02d} {m:14s} nll {r['nll']:9.2f} aic {r['aic']:9.2f} near-best {r['n_near_best']}/{r['n_starts']} "
                  f"{r['seconds']:.0f}s", flush=True)


# ── figures ──────────────────────────────────────────────────────────────────

def load_fit(sid, model):
    import json
    f = OUT / "fits" / f"S{sid:02d}_{model}.json"
    return json.loads(f.read_text()) if f.exists() else None


def pse_table(sid, models=("fusion", "causal", "switching")):
    """Per (coherence level, disparity): probit (PSE, sigma) over mean heading, for the data and for each model's
    expected proportions in the same cells (lapse fixed at 0.02 in both)."""
    from . import report as R
    df = load(sid)
    c = cells(df)
    b = c[c.kind == "bim"].copy()
    b["mean"] = (b.s_vest + b.s_vis) / 2
    b["disp"] = b.s_vest - b.s_vis
    preds = {}
    for m in models:
        f = load_fit(sid, m)
        if f is None:
            continue
        sp = f["settings"].get("sigma_p_fixed", 20.0)
        preds[m] = predict(m, f["params"], c, sp)[(c.kind == "bim").to_numpy()]
    rows = []
    for (lvl, dsp), g in b.groupby(["level", "disp"]):
        if g.n.sum() < 30:
            continue
        row = dict(level=lvl, disp=dsp, n=int(g.n.sum()))
        row["pse"], row["sigma"] = R.probit_fit(g["mean"], g.k, g.n)
        for m, p in preds.items():
            pm = p[b.index.get_indexer(g.index)]
            row[f"pse_{m}"], row[f"sigma_{m}"] = R.probit_fit(g["mean"], g.n * pm, g.n)
        rows.append(row)
    return pd.DataFrame(rows)


def figure_pse(models=("fusion", "causal", "switching"), path=None, what="pse"):
    """Rows: participants; columns: visual coherence (high to low). PSE (or sigma) of the mean heading against disparity."""
    import matplotlib.pyplot as plt
    from . import report as R
    S = R.S
    S.setup(0.7)
    fig, axes = plt.subplots(len(SUBJECTS), 3, figsize=(10, 2.1 * len(SUBJECTS)), sharex=True, sharey=True)
    for i, sid in enumerate(SUBJECTS):
        t = pse_table(sid, models)
        coh = load(sid).groupby("level").coh.first()
        for j, lvl in enumerate(LEVELS):
            ax = axes[i, j]
            g = t[t.level == lvl].sort_values("disp")
            ax.plot(g.disp, g[what], "o", color="0.15", ms=4, zorder=3)
            for m in models:
                if f"{what}_{m}" in g:
                    st = R.STYLE[m]
                    ax.plot(g.disp, g[f"{what}_{m}"], color=st["color"], ls=st["ls"], lw=S.MODEL_LW, label=st["label"])
            if what == "pse":
                ax.plot([-40, 40], [20, -20], **S.GUIDE)            # vestibular only: PSE of the mean = -disp / 2
                ax.axhline(0, color="0.8", lw=0.8, zorder=0)
                ax.set_ylim(-25, 25)
            else:
                ax.set_yscale("log")
                ax.set_ylim(1, 60)
            if i == 0:
                ax.set_title(f"Coherence level {lvl}")
            ax.text(0.02, 0.95, f"S{sid:02d}, {coh.get(lvl, np.nan):.0f}%", transform=ax.transAxes, va="top", fontsize=8)
            if i == len(SUBJECTS) - 1:
                ax.set_xlabel("Disparity, vestibular - visual (deg)")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.supylabel("PSE of mean heading (deg)" if what == "pse" else "sigma (deg)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    plt.close(fig)
    return fig
