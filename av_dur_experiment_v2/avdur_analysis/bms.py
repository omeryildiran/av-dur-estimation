"""Random-effects Bayesian model selection at the group level (19 Dec 2026): expected model frequencies,
exceedance probabilities (Stephan, Penny, Daunizeau, Moran & Friston 2009, NeuroImage 46:1004) and protected
exceedance probabilities (Rigoux, Stephan, Friston & Daunizeau 2014, NeuroImage 84:971).

Each participant's log model evidence is approximated from the maximum-likelihood fits:
    "bic":  ln p(y | m) ~ ln L - (k / 2) ln n        (-BIC / 2)
    "aic":  ln p(y | m) ~ ln L - k                    (-AIC / 2)
The variational scheme follows spm_BMS.m / VBA_groupBMC.m: a Dirichlet(alpha) posterior over model frequencies,
starting from alpha0 = 1 (a flat prior). The Bayesian omnibus risk (BOR) is the posterior probability that all
models are equally frequent in the population, from the free energies of that null (F0) and of the full model (F1):
BOR = 1 / (1 + exp(F1 - F0)); protected EP = EP (1 - BOR) + BOR / K.

    python -m avdur_analysis.bms
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.special import digamma, gammaln, logsumexp

from . import data as D
from . import models as M

N_SAMPLES = 1_000_000
SEED = 0


def vb_bms(lme, alpha0=None, tol=1e-8, max_iter=10_000):
    """lme: (participants x models) log evidences. Returns dict(alpha, r (expected frequencies), g (posterior
    model probabilities per participant), F1 (free energy of the full model))."""
    lme = np.asarray(lme, float)
    if not np.all(np.isfinite(lme)):
        raise ValueError("log evidence has missing or non-finite values (a participant without all models?)")
    n, k = lme.shape
    alpha0 = np.ones(k) if alpha0 is None else np.asarray(alpha0, float)
    alpha = alpha0.copy()
    for _ in range(max_iter):
        elogr = digamma(alpha) - digamma(alpha.sum())
        log_u = lme + elogr
        g = np.exp(log_u - logsumexp(log_u, axis=1, keepdims=True))
        new = alpha0 + g.sum(0)
        done = np.max(np.abs(new - alpha)) < tol
        alpha = new
        if done:
            break
    elogr = digamma(alpha) - digamma(alpha.sum())
    log_u = lme + elogr
    g = np.exp(log_u - logsumexp(log_u, axis=1, keepdims=True))
    # free energy (spm_BMS.m, as in Rigoux et al. 2014): E[ln joint] + entropy of q(r) + entropy of q(m)
    elj = gammaln(alpha0.sum()) - gammaln(alpha0).sum() + np.sum((alpha0 - 1) * elogr) + np.sum(g * (elogr + lme))
    sqf = gammaln(alpha).sum() - gammaln(alpha.sum()) - np.sum((alpha - 1) * elogr)
    sqm = -np.sum(g * np.log(g + np.finfo(float).tiny))
    return dict(alpha=alpha, r=alpha / alpha.sum(), g=g, F1=float(elj + sqf + sqm))


def free_energy_null(lme):
    """F0: every participant's model drawn with probability 1/K (all models equally frequent)."""
    lme = np.asarray(lme, float)
    return float(np.sum(logsumexp(lme, axis=1) - np.log(lme.shape[1])))


def exceedance(alpha, n_samples=N_SAMPLES, seed=SEED):
    """P(r_k > r_j for all j != k) under Dirichlet(alpha), by sampling (two models: exact, beta CDF)."""
    alpha = np.asarray(alpha, float)
    if len(alpha) == 2:
        from scipy.stats import beta
        p = float(beta.sf(0.5, alpha[0], alpha[1]))
        return np.array([p, 1 - p])
    r = np.random.default_rng(seed).dirichlet(alpha, n_samples)
    return np.bincount(r.argmax(1), minlength=len(alpha)) / n_samples


def group_bms(lme, names=None, n_samples=N_SAMPLES, seed=SEED):
    """Expected frequencies, EP, BOR and protected EP for a (participants x models) array or DataFrame."""
    if isinstance(lme, pd.DataFrame):
        names = list(lme.columns)
        lme = lme.to_numpy(float)
    vb = vb_bms(lme)
    f0 = free_energy_null(lme)
    bor = float(1 / (1 + np.exp(vb["F1"] - f0)))
    ep = exceedance(vb["alpha"], n_samples, seed)
    k = lme.shape[1]
    return dict(models=list(names) if names is not None else list(range(k)), alpha=vb["alpha"], r=vb["r"], ep=ep,
                bor=bor, pxp=ep * (1 - bor) + bor / k, F1=vb["F1"], F0=f0, g=vb["g"])


# ── the main order models (order_models_cue) ───────────────────────────────────────────────────────────

def log_evidence(criterion="bic", tag=None, models=M.MODELS):
    """(participants x models) approximate log evidence from the saved order_models_cue fits."""
    from . import order_models_cue as C
    if criterion not in ("aic", "bic"):
        raise ValueError(f"criterion must be 'aic' or 'bic', not {criterion!r}")
    rows, optimizers = {}, set()
    for path in sorted(C.fit_dir(tag).glob("*/*.json")):
        r = json.loads(path.read_text())
        if r["model"] not in models:
            continue
        optimizers.add(r.get("optimizer", "lbfgsb"))
        ll, k, n = -r["nll"], r["n_params"], r["n_trials"]
        rows.setdefault(r["participant"], {})[r["model"]] = ll - (k / 2 * np.log(n) if criterion == "bic" else k)
    if len(optimizers) > 1:
        raise RuntimeError(f"{C.fit_dir(tag)} mixes fits by {sorted(optimizers)} (a refit still running?)")
    t = pd.DataFrame(rows).T.reindex(columns=list(models))
    t = t.loc[[p for p in D.analysed_participants() if p in t.index]]      # the participants of the heat map
    if t.isna().any().any():
        raise RuntimeError(f"missing fits: {t[t.isna().any(axis=1)].index.tolist()}")
    return t


def table(tag=None, criteria=("aic", "bic")):
    out = []
    for crit in criteria:
        res = group_bms(log_evidence(crit, tag))
        for i, m in enumerate(res["models"]):
            out.append(dict(criterion=crit, model=m, alpha=res["alpha"][i], expected_frequency=res["r"][i],
                            ep=res["ep"][i], bor=res["bor"], pxp=res["pxp"][i]))
    return pd.DataFrame(out)


def fig_pxp(tag=None, save=True):
    """A: each participant's posterior model probabilities (AIC-based log evidence, from the group-level fit; rows
    as in the delta-AIC heat map). B: protected exceedance probability of each model, AIC- and BIC-based, with the
    Bayesian omnibus risk. Saved as order_models/fig_pxp_cue."""
    import matplotlib.pyplot as plt
    from . import order_models_cue as C
    from . import style as St
    res = {c: group_bms(log_evidence(c, tag)) for c in ("aic", "bic")}
    lme = log_evidence("aic", tag)
    models = res["aic"]["models"]
    status = {json.loads(p.read_text())["participant"]: json.loads(p.read_text())["status"]
              for p in C.fit_dir(tag).glob("*/*_fusion.json")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 1.4 + 0.65 * (len(lme) + 1)),
                               gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
    g = res["aic"]["g"]
    left = np.zeros(len(lme))
    for j, m in enumerate(models):
        a.barh(range(len(lme)), g[:, j], left=left, color=St.MODEL_STYLE[m]["color"], edgecolor="white",
               label=St.MODEL_STYLE[m]["label"], height=0.75)
        left += g[:, j]
    a.set_yticks(range(len(lme)))
    a.set_yticklabels([f"{p} ({status.get(p, '')})" for p in lme.index])
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.set_xlabel("Posterior model probability (AIC)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10)
    x = np.arange(len(models))
    from matplotlib.patches import Patch
    handles = []
    for off, crit, hatch in ((-0.2, "aic", None), (0.2, "bic", "//")):
        r = res[crit]
        b.bar(x + off, r["pxp"], width=0.38, color=[St.MODEL_STYLE[m]["color"] for m in models],
              hatch=hatch, edgecolor="white" if hatch is None else "0.85", lw=0.5)
        for xi, v in zip(x + off, r["pxp"]):
            b.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        handles.append(Patch(facecolor="0.55", hatch=hatch, edgecolor="white" if hatch is None else "0.85",
                             label=f"{crit.upper()}: BOR = {r['bor']:.2f}"))
    b.set_xticks(x)
    b.set_xticklabels([St.MODEL_STYLE[m]["label"].replace(" ", "\n") for m in models])
    b.set_ylim(0, 1.05)
    b.set_ylabel("Protected exceedance probability")
    b.axhline(1 / len(models), **St.GUIDE)
    b.legend(handles=handles, loc="upper left", frameon=False, fontsize=10)
    St.panel_labels([a, b])
    if save:
        out = D.RESULTS / "figures" / "order_models"
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_pxp_cue{'' if not tag else '_' + tag}.{ext}", bbox_inches="tight")
    return fig


def main():
    pd.set_option("display.width", 200)
    for crit in ("aic", "bic"):
        lme = log_evidence(crit)
        print(f"\nlog evidence ({crit}), {len(lme)} participants:\n{lme.round(2)}")
        res = group_bms(lme)
        print(f"posterior model probabilities per participant:\n"
              f"{pd.DataFrame(res['g'], index=lme.index, columns=res['models']).round(3)}")
    print("\n" + table().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
