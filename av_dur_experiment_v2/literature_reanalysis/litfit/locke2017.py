"""Locke & Landy (2017, PLoS ONE 12:e0183776), "Temporal causal inference with stochastic audiovisual sequences",
Experiment 1. Data: archive.nyu.edu/handle/2451/39647 (public domain), copied to data_raw/locke2017/.

Task: 2IFC rate discrimination. A standard (8 events/s) and a comparison sequence (8 + stimLvl events/s); the
participant reports whether the comparison was faster. Visual-only, auditory-only and audiovisual trials are
interleaved; 200 trials per modality in each of 4 sessions: 1 no conflict, 2 spatial conflict, 3 temporal
conflict (auditory and visual event times generated independently), 4 both. The auditory and visual RATES are
always equal, so there is no rate conflict: the data test precision (does the audiovisual psychometric function
get steeper than the better single cue?), not weights.

Models, fitted to each session separately (linear rate units, stimLvl rounded to 0.1 event/s):
    every model   lapse, sigma_a, sigma_v (single-interval, so the unimodal psychometric sigma is sqrt 2 larger),
                  b_a, b_v, b_av (PSE offsets of the three trial types, a shift of stimLvl).
    fusion        P_AV = Phi((x - b_av) / (sqrt 2 sigma_c)).
    causal        + p_c. Model averaging; under separate causes the observer reports the AUDITORY rate (audition
                  dominates temporal rate; an assumption). Gaussian prior on rate centred on the standard with
                  sigma_p fixed at the SD of the presented comparison rates.
    switching     + p_vis: each interval independently uses the visual estimate with probability p_vis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import observers as O

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "locke2017"
OUT = ROOT / "results" / "locke2017"
MODELS = ("fusion", "causal", "switching")
SESSIONS = {1: "no conflict", 2: "spatial", 3: "temporal", 4: "spatiotemporal"}
BOUNDS = dict(lapse=(0.0, 0.2), sigma=(0.05, 8.0), b=(-3.0, 3.0), p=(0.0, 1.0))


def load():
    d = pd.read_csv(RAW / "Exp1_rawData.txt", sep=r"\s+")
    d["x"] = d.stimLvl.round(1)
    d["mod"] = d.modality.map({1: "V", 2: "A", 3: "AV"})
    return d


SUBJECTS = sorted(load().sID.unique().tolist())


def cells(d):
    return d.groupby(["mod", "x"])["response"].agg(k="sum", n="count").reset_index()


def param_names(model):
    names = ["lapse", "sigma_a", "sigma_v", "b_a", "b_v", "b_av"]
    return names + (["p_c"] if model == "causal" else ["p_vis"] if model == "switching" else [])


def _bounds(names):
    return [BOUNDS["lapse"] if n == "lapse" else BOUNDS["sigma"] if n.startswith("sigma")
            else BOUNDS["b"] if n.startswith("b_") else BOUNDS["p"] for n in names]


def predict(model, prm, c, sp):
    p = np.empty(len(c))
    sa, sv = prm["sigma_a"], prm["sigma_v"]
    for mod, s, b in (("A", sa, "b_a"), ("V", sv, "b_v")):
        m = (c["mod"] == mod).to_numpy()
        p[m] = O.ndtr((c.x[m] - prm[b]) / (O.SQRT2 * s))
    m = (c["mod"] == "AV").to_numpy()
    x = c.x.to_numpy()[m] - prm["b_av"]
    z = np.zeros_like(x)
    if model == "fusion":
        p[m] = O.p2_fusion(x, x, z, z, sa, sv)
    elif model == "switching":
        p[m] = O.p2_switching(x, x, z, z, sa, sv, prm["p_vis"])
    else:
        lim = float(np.max(np.abs(x))) + 4 * sp
        p[m] = O.Causal2IFC(sa, sv, prm["p_c"], 0.0, sp, lim=lim).p(x, x, z, z)
    return prm["lapse"] / 2 + (1 - prm["lapse"]) * p


def _x0(c, names):
    def uni(mod):
        d = c[c["mod"] == mod]
        best = (-np.inf, 1.0, 0.0)
        for s in np.geomspace(0.1, 6, 40):
            for b in np.linspace(-1.5, 1.5, 13):
                best = max(best, (E.binom_ll(0.01 + 0.98 * O.ndtr((d.x - b) / (O.SQRT2 * s)), d.k, d.n), s, b))
        return best[1], best[2]
    (sa, ba), (sv, bv) = uni("A"), uni("V")
    x = dict(lapse=0.02, sigma_a=sa, sigma_v=sv, b_a=ba, b_v=bv, b_av=(ba + bv) / 2, p_c=0.5, p_vis=0.5)
    return np.array([x[n] for n in names])


def problem(sid, session, model):
    d = load()
    d = d[(d.sID == sid) & (d.session == session)]
    c = cells(d)
    names = param_names(model)
    sp = float(np.std(d.stimLvl))
    k, n = c.k.to_numpy(), c.n.to_numpy()

    def nll(theta):
        return -E.binom_ll(predict(model, dict(zip(names, theta)), c, sp), k, n)
    return E.FitProblem(model=model, names=names, bounds=_bounds(names), x0=_x0(c, names), nll=nll,
                        n_obs=int(n.sum()), key_data=f"{sid}:{session}:{len(d)}:{int(k.sum())}",
                        settings=dict(sigma_p=sp)), c, sp


def fit_one(sid, session, model, n_starts=8):
    prob, _, _ = problem(sid, session, model)
    return E.fit(prob, n_starts=n_starts, cache=OUT / "fits" / f"S{sid}_ses{session}_{model}.json")


if __name__ == "__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    models = sys.argv[1:] or list(MODELS)
    jobs = [(s, ses, m) for m in models for s in SUBJECTS for ses in SESSIONS]
    with ProcessPoolExecutor(max_workers=int(__import__("os").environ.get("NWORK", 7))) as ex:
        for (s, ses, m), r in zip(jobs, ex.map(fit_one, *zip(*jobs))):
            print(f"S{s} ses{ses} {m:10s} nll {r['nll']:8.2f} aic {r['aic']:8.2f} "
                  f"near-best {r['n_near_best']}/{r['n_starts']} {r['seconds']:.0f}s", flush=True)


# ── figures ──────────────────────────────────────────────────────────────────

def load_fit(sid, session, model):
    import json
    f = OUT / "fits" / f"S{sid}_ses{session}_{model}.json"
    return json.loads(f.read_text()) if f.exists() else None


def sigma_table(models=MODELS):
    """Psychometric sigma (events/s) per participant and session: data fits per modality (lapse 0.02) and each model's
    audiovisual curve fitted the same way."""
    from . import report as R
    d = load()
    xs = np.round(np.arange(-6, 6.01, 0.1), 1)
    rows = []
    for (sid, ses), g in d.groupby(["sID", "session"]):
        c = cells(g)
        row = dict(sid=sid, session=ses)
        for mod in ("A", "V", "AV"):
            cm = c[c["mod"] == mod]
            row[f"pse_{mod}"], row[f"sigma_{mod}"] = R.probit_fit(cm.x, cm.k, cm.n)
        for m in models:
            f = load_fit(sid, ses, m)
            if f is None:
                continue
            grid = pd.DataFrame({"mod": "AV", "x": xs, "k": 0, "n": 100})
            p = predict(m, f["params"], grid, f["settings"]["sigma_p"])
            row[f"pse_{m}"], row[f"sigma_{m}"] = R.probit_fit(xs, 100 * p, np.full(len(xs), 100))
        rows.append(row)
    return pd.DataFrame(rows)


def figure_sigma(t, models=MODELS, path=None):
    import matplotlib.pyplot as plt
    from . import report as R
    S = R.S
    S.setup(0.7)
    subs = sorted(t.sid.unique())
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), sharex=True, sharey=True)
    for ax, sid in zip(axes.ravel(), subs):
        g = t[t.sid == sid].sort_values("session")
        x = g.session.to_numpy()
        ax.plot(x - 0.12, g.sigma_A, "s", color=S.NOISE_COLORS[S.D.NOISE_LOW], ms=5, label="Auditory only")
        ax.plot(x + 0.12, g.sigma_V, "D", color=S.VISUAL_COLOR, ms=5, label="Visual only")
        ax.plot(x, g.sigma_AV, "o", color="0.55", ms=8, mec="0.2", label="Audiovisual", zorder=4)
        for m in models:
            if f"sigma_{m}" in g:
                st = R.STYLE[m]
                ax.plot(x, g[f"sigma_{m}"], color=st["color"], ls=st["ls"], lw=S.MODEL_LW, label=st["label"])
        ax.set_title(f"S{sid}")
        ax.set_yscale("log")
        ax.set_ylim(0.4, 4)
        ax.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks([1, 2, 3, 4], ["none", "spat.", "temp.", "both"])
    for ax in axes[:, 0]:
        ax.set_ylabel("Psychometric sigma (events/s)")
    for ax in axes[1]:
        ax.set_xlabel("Session (conflict type)")
    axes[0, 0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    plt.close(fig)
    return fig
