"""Hong, Badde & Landy (2022, Sci Rep 12:15532), audiovisual spatial localisation, PRE-learning phase only.
Data: osf.io/amrp7 (raw .mat files), copied to data_raw/hong2022/raw/. Built from liu2026.py (same models).

Task: on each bimodal trial a flash (V at -12, -4, 4, 12 deg) and a sound (one of 4 speaker positions, each matched
per participant to the 4 visual positions in a prior alignment task) are presented; a cue says which one to point to
(continuous response, deg). All 16 A x V pairs (disparities 0, ±8, ±16, ±24 deg) x 2 reports x 10, in 2 sessions.
Unimodal localisation: 4 positions x 30 per modality. One visual reliability, so one sigma_v and one p_vis / q.
The sound's location is taken as its matched visual position (index 1..4 -> -12, -4, 4, 12); rho_a rescales it.
All participants with files are used (the paper excluded 3 for inconsistent biases).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.special import ndtr

from . import engine as E
from . import observers as O

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "hong2022" / "raw"
OUT = ROOT / "results" / "hong2022"
SUBJECTS = sorted(int(p.stem.split("sub")[1]) for p in RAW.glob("Unimodal_localization_sub*.mat"))
MODELS = ("fusion", "causal", "switching", "switching_task", "causal_sel", "causal_pm")
LEVELS = (1,)
G_CELLS = 161
_EDGES = np.linspace(-6, 6, G_CELLS + 1)
_MID = 0.5 * (_EDGES[1:] + _EDGES[:-1])
_MASS = np.diff(ndtr(_EDGES)) / np.sum(np.diff(ndtr(_EDGES)))
SQ2PI = np.sqrt(2 * np.pi)


NOMINAL = np.array([-12.0, -4.0, 4.0, 12.0])


def _cell(f, key):
    return sio.loadmat(RAW / f, squeeze_me=True, struct_as_record=False)[key]


def load(sid):
    u = _cell(f"Unimodal_localization_sub{sid}.mat", "Unimodal_localization_data")
    vs, aud = u[2].data, u[3].data
    a_idx = lambda x, dist: np.argmin(np.abs(np.asarray(x)[:, None] - np.asarray(dist)[None, :]), axis=1)
    rows = [pd.DataFrame(dict(kind="UV", level=1, s_a=np.nan, s_v=vs[0], r=vs[2], report="V")),
            pd.DataFrame(dict(kind="UA", level=0, s_a=NOMINAL[a_idx(aud[0], u[3].Distance)], s_v=np.nan, r=aud[1],
                              report="A"))]
    for ses in (1, 2):
        b = _cell(f"BimodalLocalization_pre_sub{sid}_session{ses}.mat", "BimodalLocalization_pre_data")
        rows.append(pd.DataFrame(dict(kind="AV", level=1, s_a=NOMINAL[a_idx(b[3].arrangedLocs_deg, b[3].Distance)],
                                      s_v=b[2].arrangedLocs_deg.astype(float), r=b[4].localization,
                                      report=np.where(b[0].localize_modality == 1, "A", "V"))))
    d = pd.concat(rows, ignore_index=True)
    return d[np.isfinite(d.r)].reset_index(drop=True)


def param_names(model):
    names = ["lapse", "sigma_a"] + [f"sigma_v_{l}" for l in LEVELS] + ["sigma_mot", "sigma_p", "rho_a"]
    if model.startswith("causal"):
        names += ["p_c"]
    elif model == "switching":
        names += [f"p_vis_{l}" for l in LEVELS]
    elif model == "switching_task":
        names += [f"q_a_{l}" for l in LEVELS] + [f"q_v_{l}" for l in LEVELS]
    return names


BOUNDS = dict(lapse=(0.0, 0.2), sigma_a=(0.5, 40.0), sigma_v=(0.3, 40.0), sigma_mot=(0.3, 20.0),
              sigma_p=(2.0, 300.0), rho_a=(0.5, 2.0), prob=(0.0, 1.0))


def _bounds(names):
    out = []
    for n in names:
        key = "sigma_v" if n.startswith("sigma_v") else n if n in BOUNDS else "prob"
        out.append(BOUNDS[key])
    return out


def _npdf(r, mu, sd):
    z = (r - mu) / sd
    return np.exp(-0.5 * z * z) / (SQ2PI * sd)


def density(model, prm, d, cond, span):
    """Response density (lapse included) for every trial of d. cond: condition table for the causal model."""
    sa, smot, sp, rho = prm["sigma_a"], prm["sigma_mot"], prm["sigma_p"], prm["rho_a"]
    aA = sp ** 2 / (sa ** 2 + sp ** 2)
    p = np.empty(len(d))
    lvl = d.level.to_numpy()
    sv_all = np.array([prm.get(f"sigma_v_{l}", np.nan) for l in (1, 2, 3)])
    svt = np.where(lvl > 0, sv_all[np.clip(lvl, 1, 3) - 1], np.nan)
    aV = sp ** 2 / (svt ** 2 + sp ** 2)
    muA, muV, r = rho * d.s_a.to_numpy(), d.s_v.to_numpy(), d.r.to_numpy()
    kind, rep = d.kind.to_numpy(), d.report.to_numpy()
    m = kind == "UA"
    p[m] = _npdf(r[m], aA * muA[m], np.sqrt((aA * sa) ** 2 + smot ** 2))
    m = kind == "UV"
    p[m] = _npdf(r[m], aV[m] * muV[m], np.sqrt((aV[m] * svt[m]) ** 2 + smot ** 2))
    b = kind == "AV"
    gA = lambda mm: _npdf(r[mm], aA * muA[mm], np.sqrt((aA * sa) ** 2 + smot ** 2))
    gV = lambda mm: _npdf(r[mm], aV[mm] * muV[mm], np.sqrt((aV[mm] * svt[mm]) ** 2 + smot ** 2))
    if model == "fusion":
        ia, iv, ip = 1 / sa ** 2, 1 / svt[b] ** 2, 1 / sp ** 2
        ca, cv = ia / (ia + iv + ip), iv / (ia + iv + ip)
        p[b] = _npdf(r[b], ca * muA[b] + cv * muV[b], np.sqrt((ca * sa) ** 2 + (cv * svt[b]) ** 2 + smot ** 2))
    elif model == "switching":
        pv = np.array([prm[f"p_vis_{l}"] for l in LEVELS])[lvl[b] - 1]
        p[b] = pv * gV(b) + (1 - pv) * gA(b)
    elif model == "switching_task":
        qa = np.array([prm[f"q_a_{l}"] for l in LEVELS])[lvl[b] - 1]
        qv = np.array([prm[f"q_v_{l}"] for l in LEVELS])[lvl[b] - 1]
        q_use_v = np.where(rep[b] == "A", qa, 1 - qv)            # probability the reported value comes from vision
        p[b] = q_use_v * gV(b) + (1 - q_use_v) * gA(b)
    elif model.startswith("causal"):
        p[b] = _density_causal(prm, cond, sv_all, rule=model.partition("_")[2] or "avg")
    else:
        raise ValueError(model)
    lam = prm["lapse"]
    return (1 - lam) * p + lam / span


def conditions(d):
    """Unique bimodal conditions (level, s_A, s_V rounded to 0.5 deg, report) and each AV trial's index."""
    b = d[d.kind == "AV"].copy()
    b["s_v_r"] = np.round(b.s_v * 2) / 2
    keys = b[["level", "s_a", "s_v_r", "report"]]
    cond, idx = np.unique(keys.astype(str).agg("|".join, axis=1), return_inverse=True)
    tab = keys.iloc[[np.flatnonzero(idx == j)[0] for j in range(len(cond))]].reset_index(drop=True)
    return dict(tab=tab, idx=idx, r=b.r.to_numpy())


def _density_causal(prm, cond, sv_all, rule="avg"):
    """rule: avg (model averaging), sel (model selection: the fused estimate if p(C=1) > 0.5, else the reported cue's
    own), pm (probability matching: the fused estimate with probability p(C=1), Wozny et al. 2010)."""
    tab, idx, r = cond["tab"], cond["idx"], cond["r"]
    sa, sp, smot, rho, pc = prm["sigma_a"], prm["sigma_p"], prm["sigma_mot"], prm["rho_a"], prm["p_c"]
    out = np.empty(len(r))
    for lvl in LEVELS:
        sv = sv_all[lvl - 1]
        for rep in ("A", "V"):
            cm = ((tab.level == lvl) & (tab.report == rep)).to_numpy()
            if not cm.any():
                continue
            mu_a, mu_v = rho * tab.s_a.to_numpy()[cm], tab.s_v_r.to_numpy()[cm]
            mu_r, s_r, mu_o, s_o = (mu_a, sa, mu_v, sv) if rep == "A" else (mu_v, sv, mu_a, sa)
            m_r = mu_r[:, None] + s_r * _MID[None, :]                         # (C, G)
            m_o = mu_o[:, None] + s_o * O.GH_X[None, :]                       # (C, K)
            mr, mo = m_r[:, None, :], m_o[:, :, None]
            ir, io, ip = 1 / s_r ** 2, 1 / s_o ** 2, 1 / sp ** 2
            e1 = (mr * ir + mo * io) / (ir + io + ip)                          # fused (prior mean 0)
            e2 = mr * ir / (ir + ip) + 0 * mo                                 # reported cue alone
            pi = O.post_common(mr, mo, s_r, s_o, pc, 0.0, sp)                 # (C, K, G)
            if rule == "sel":
                pi = (pi > 0.5).astype(float)
            w = O.GH_W[:, None] * _MASS[None, :]                              # (K, G)
            cidx = np.flatnonzero(cm)
            remap = -np.ones(len(tab), int)
            remap[cidx] = np.arange(len(cidx))
            tm = np.isin(idx, cidx)
            j, rr = remap[idx[tm]], r[tm][:, None, None]
            if rule == "pm":
                dens = pi[j] * _npdf(rr, e1[j], smot) + (1 - pi[j]) * _npdf(rr, e2[j], smot)
            else:
                dens = _npdf(rr, pi[j] * e1[j] + (1 - pi[j]) * e2[j], smot)   # (N, K, G)
            out[tm] = np.einsum("nkg,kg->n", dens, w)
    return out


def _x0(d, names):
    ua, uv = d[d.kind == "UA"], d[d.kind == "UV"]
    sa = float(np.std(ua.r - ua.s_a))
    x = dict(lapse=0.02, sigma_a=max(sa, 1.0), sigma_mot=1.0, sigma_p=30.0, rho_a=1.0, p_c=0.5,
             **{f"sigma_v_{l}": max(float(np.std((uv.r - uv.s_v)[uv.level == l])), 0.5) for l in LEVELS},
             **{f"p_vis_{l}": 0.5 for l in LEVELS}, **{f"q_{c}_{l}": 0.2 for c in "av" for l in LEVELS})
    return np.array([x[n] for n in names])


def problem(sid, model):
    d = load(sid)
    names = param_names(model)
    cond = conditions(d) if model.startswith("causal") else None
    span = float(d.r.max() - d.r.min() + 10)

    def nll(theta):
        p = density(model, dict(zip(names, theta)), d, cond, span)
        return -float(np.sum(np.log(np.maximum(p, 1e-300))))
    return E.FitProblem(model=model, names=names, bounds=_bounds(names), x0=_x0(d, names), nll=nll, n_obs=len(d),
                        key_data=f"{sid}:{len(d)}:{d.r.sum():.4f}", settings=dict(span=span, g=G_CELLS, k=O.N_GH)), d


def fit_one(sid, model, n_starts=6):
    prob, _ = problem(sid, model)
    return E.fit(prob, n_starts=n_starts, cache=OUT / "fits" / f"S{sid:02d}_{model}.json")


if __name__ == "__main__":
    import os
    import sys
    from concurrent.futures import ProcessPoolExecutor
    models = sys.argv[1:] or list(MODELS)
    jobs = [(s, m) for m in models for s in SUBJECTS]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NWORK", 7))) as ex:
        for (s, m), r in zip(jobs, ex.map(fit_one, *zip(*jobs))):
            print(f"S{s:02d} {m:15s} nll {r['nll']:9.2f} aic {r['aic']:9.2f} near-best {r['n_near_best']}/{r['n_starts']} "
                  f"{r['seconds']:.0f}s", flush=True)


# ── figures ──────────────────────────────────────────────────────────────────

DISP_EDGES = np.array([-40, -25, -15, -7.5, -2.5, 2.5, 7.5, 15, 25, 40])


def load_fit(sid, model):
    import json
    f = OUT / "fits" / f"S{sid:02d}_{model}.json"
    return json.loads(f.read_text()) if f.exists() else None


def expected_response(model, prm, d, span_mid):
    """Expected reported location for each bimodal trial of d (lapse responses at the middle of the range)."""
    b = d[d.kind == "AV"]
    sa, sp, rho = prm["sigma_a"], prm["sigma_p"], prm["rho_a"]
    lvl = b.level.to_numpy()
    sv = np.array([prm[f"sigma_v_{l}"] for l in LEVELS])[lvl - 1]
    muA, muV, rep = rho * b.s_a.to_numpy(), b.s_v.to_numpy(), b.report.to_numpy()
    aA, aV = sp ** 2 / (sa ** 2 + sp ** 2), sp ** 2 / (sv ** 2 + sp ** 2)
    eA, eV = aA * muA, aV * muV
    if model == "fusion":
        ia, iv, ip = 1 / sa ** 2, 1 / sv ** 2, 1 / sp ** 2
        e = (ia * muA + iv * muV) / (ia + iv + ip)
    elif model == "switching":
        pv = np.array([prm[f"p_vis_{l}"] for l in LEVELS])[lvl - 1]
        e = pv * eV + (1 - pv) * eA
    elif model == "switching_task":
        qa = np.array([prm[f"q_a_{l}"] for l in LEVELS])[lvl - 1]
        qv = np.array([prm[f"q_v_{l}"] for l in LEVELS])[lvl - 1]
        pv = np.where(rep == "A", qa, 1 - qv)
        e = pv * eV + (1 - pv) * eA
    else:                                                        # causal: quadrature mean of the estimate
        e = np.empty(len(b))
        for i, (ma, mv, s_v, r_) in enumerate(zip(muA, muV, sv, rep)):
            mu_r, s_r, mu_o, s_o = (ma, sa, mv, s_v) if r_ == "A" else (mv, s_v, ma, sa)
            m_r = mu_r + s_r * _MID
            m_o = mu_o + s_o * O.GH_X
            est = O.est_causal(m_r[None, :], m_o[:, None], s_r, s_o, prm["p_c"], 0.0, sp)
            e[i] = np.sum(O.GH_W[:, None] * _MASS[None, :] * est)
    return (1 - prm["lapse"]) * e + prm["lapse"] * span_mid


def bias_table(sid, models=("fusion", "causal", "switching", "switching_task")):
    """Mean localisation bias (response - the reported stimulus) per disparity bin, report and reliability."""
    d = load(sid)
    b = d[d.kind == "AV"].copy()
    b["disp"] = b.s_v - b.s_a                                     # visual minus auditory location
    b["bin"] = pd.cut(b.disp, DISP_EDGES)
    target = np.where(b.report == "A", b.s_a, b.s_v)
    b["bias"] = b.r - target
    mid = float((d.r.max() + d.r.min()) / 2)
    for m in models:
        f = load_fit(sid, m)
        if f is not None:
            b[f"bias_{m}"] = expected_response(m, f["params"], d, mid) - target
    cols = ["disp", "bias"] + [c for c in b if c.startswith("bias_")]
    return b.groupby(["report", "level", "bin"], observed=True)[cols].mean().reset_index()


def figure_bias(models=("fusion", "causal", "switching"), subjects=SUBJECTS, path=None):
    """Rows: participants; columns: report auditory at visual reliability 1-3, report visual at 1-3."""
    import matplotlib.pyplot as plt
    from . import report as R
    S = R.S
    S.setup(0.6)
    fig, axes = plt.subplots(len(subjects), 6, figsize=(15, 1.9 * len(subjects)), sharex=True, sharey=True)
    for i, sid in enumerate(subjects):
        t = bias_table(sid, models)
        for j, (rep, lvl) in enumerate([(r, l) for r in "AV" for l in LEVELS]):
            ax = axes[i, j]
            g = t[(t.report == rep) & (t.level == lvl)]
            ax.plot(g.disp, g.bias, "o", color="0.15", ms=3.5, zorder=3)
            for m in models:
                if f"bias_{m}" in g:
                    st = R.STYLE[m]
                    ax.plot(g.disp, g[f"bias_{m}"], color=st["color"], ls=st["ls"], lw=S.MODEL_LW * 0.8, label=st["label"])
            sign = 1 if rep == "A" else -1
            ax.plot([-35, 35], [sign * -35, sign * 35], **S.GUIDE)       # full capture by the other cue
            ax.axhline(0, color="0.8", lw=0.8, zorder=0)
            ax.set_ylim(-25, 25)
            if i == 0:
                ax.set_title(f"Report {'auditory' if rep == 'A' else 'visual'}, vis. rel. {lvl}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"S{sid:02d}\nbias (deg)")
            if i == len(subjects) - 1:
                ax.set_xlabel("s_V - s_A (deg)")
    axes[0, 0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    plt.close(fig)
    return fig


def simulate(model, prm, d, nrep=40, seed=0):
    """nrep simulated responses for every bimodal trial of d (shape: trials x nrep), lapse included."""
    rng = np.random.default_rng(seed)
    b = d[d.kind == "AV"]
    n = len(b)
    sa, sp, smot, rho = prm["sigma_a"], prm["sigma_p"], prm["sigma_mot"], prm["rho_a"]
    lvl = b.level.to_numpy()
    sv = np.array([prm[f"sigma_v_{l}"] for l in LEVELS])[lvl - 1][:, None]
    mA = rho * b.s_a.to_numpy()[:, None] + sa * rng.standard_normal((n, nrep))
    mV = b.s_v.to_numpy()[:, None] + sv * rng.standard_normal((n, nrep))
    repA = (b.report.to_numpy() == "A")[:, None]
    ia, iv, ip = 1 / sa ** 2, 1 / sv ** 2, 1 / sp ** 2
    eA, eV = mA * ia / (ia + ip), mV * iv / (iv + ip)
    fused = (mA * ia + mV * iv) / (ia + iv + ip)
    own, other = np.where(repA, eA, eV), np.where(repA, eV, eA)
    u = rng.random((n, nrep))
    if model == "fusion":
        est = fused
    elif model == "switching":
        pv = np.array([prm[f"p_vis_{l}"] for l in LEVELS])[lvl - 1][:, None]
        est = np.where(u < pv, eV, eA)
    elif model == "switching_task":
        qa = np.array([prm[f"q_a_{l}"] for l in LEVELS])[lvl - 1][:, None]
        qv = np.array([prm[f"q_v_{l}"] for l in LEVELS])[lvl - 1][:, None]
        est = np.where(u < np.where(repA, qa, qv), other, own)
    elif model.startswith("causal"):
        m_r, m_o = np.where(repA, mA, mV), np.where(repA, mV, mA)
        s_r, s_o = np.where(repA, sa, sv), np.where(repA, sv, sa)
        pi = O.post_common(m_r, m_o, s_r, s_o, prm["p_c"], 0.0, sp)
        rule = model.partition("_")[2] or "avg"
        pi = (pi > 0.5).astype(float) if rule == "sel" else (u < pi).astype(float) if rule == "pm" else pi
        est = pi * fused + (1 - pi) * own
    else:
        raise ValueError(model)
    r = est + smot * rng.standard_normal((n, nrep))
    lapse = rng.random((n, nrep)) < prm["lapse"]
    span = (d.r.min() - 5, d.r.max() + 5)
    return np.where(lapse, rng.uniform(*span, (n, nrep)), r)


CAPTURE_BINS = np.arange(-1.0, 2.0001, 0.1)


def capture_table(sid, models, min_disp=15.0):
    """Histogram of the capture index (r - reported stimulus) / (other stimulus - reported stimulus) on bimodal trials
    with |s_V - s_A| >= min_disp: 0 = the reported cue's location, 1 = the other cue's. Data and each model's
    simulated responses, per report, as proportions per bin."""
    d = load(sid)
    b = d[d.kind == "AV"]
    own = np.where(b.report == "A", b.s_a, b.s_v)
    oth = np.where(b.report == "A", b.s_v, b.s_a)
    keep = np.abs(oth - own) >= min_disp
    out = {}
    for rep in "AV":
        m = keep & (b.report.to_numpy() == rep)
        ci = (b.r.to_numpy()[m] - own[m]) / (oth[m] - own[m])
        out[(rep, "data")] = np.histogram(np.clip(ci, -1, 2), CAPTURE_BINS)[0] / m.sum()
        for mod in models:
            f = load_fit(sid, mod)
            if f is None:
                continue
            rs = simulate(mod, f["params"], d)
            cim = (rs[m] - own[m, None]) / (oth[m, None] - own[m, None])
            out[(rep, mod)] = np.histogram(np.clip(cim, -1, 2), CAPTURE_BINS)[0] / cim.size
        out[(rep, "n")] = int(m.sum())
    return out


def figure_capture(models=("causal", "causal_pm", "switching_task"), subjects=SUBJECTS, path=None, min_disp=15.0):
    """Rows: participants; columns: report auditory, report visual. Distribution of the capture index on trials with a
    large disparity. Two peaks (at 0 and 1) mean the response came from one cue or the other."""
    import matplotlib.pyplot as plt
    from . import report as R
    S = R.S
    S.setup(0.6)
    mid = 0.5 * (CAPTURE_BINS[1:] + CAPTURE_BINS[:-1])
    fig, axes = plt.subplots(len(subjects), 2, figsize=(7.5, 1.6 * len(subjects)), sharex=True, sharey=True)
    for i, sid in enumerate(subjects):
        t = capture_table(sid, models, min_disp)
        for j, rep in enumerate("AV"):
            ax = axes[i, j]
            ax.bar(mid, t[(rep, "data")], width=0.1, color="0.8", edgecolor="0.6", lw=0.4, label="Data")
            for mod in models:
                if (rep, mod) in t:
                    st = R.STYLE[mod]
                    ax.plot(mid, t[(rep, mod)], color=st["color"], ls=st["ls"], lw=S.MODEL_LW * 0.8, label=st["label"])
            for x in (0, 1):
                ax.axvline(x, **S.GUIDE)
            ax.set_ylim(0, 0.35)
            ax.text(0.98, 0.92, f"S{sid:02d}, n = {t[(rep, 'n')]}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
            if i == 0:
                ax.set_title(f"Report {'auditory' if rep == 'A' else 'visual'}, |disparity| >= {min_disp:.0f} deg", fontsize=8)
            if i == len(subjects) - 1:
                ax.set_xlabel("Capture index (0 = reported cue, 1 = other cue)")
    axes[0, 0].legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    fig.supylabel("Proportion of trials")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    plt.close(fig)
    return fig
