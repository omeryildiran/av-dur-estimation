"""Bayesian fits of the joint models with VBMC (variational Bayesian Monte Carlo; Acerbi 2018, PyVBMC: Huggins et
al. 2023), next to the maximum-likelihood fits of fitting.py. Exploratory (Dec 2026); explained step by step in
docs/vbmc_guide/.

What it adds to the ML fit, per participant and model:
    - a posterior over the parameters (not one best point), so a parameter at a bound (p_c = 1) gets an interval
      of the values the data allow;
    - an estimate of the log model evidence log p(data | model) (the ELBO), for comparing models by Bayes factors
      instead of AIC.

Same likelihood as fitting.py (fitting.neg_log_lik, exact / quadrature, lapse shared). Parameters are sampled
in this space, with these priors (uniform within the bounds, so the log prior is a constant):
    lapse            Uniform(0, 0.2)                      (the ML bounds)
    log sigma_*      Uniform(log 0.01, log 4)              (log-uniform in sigma: no preferred scale)
    p_c, p_switch_*  Uniform(0, 1)
Fusion and causal inference share the lapse and sigma priors, so their evidences differ only through p_c.
p_c can instead be sampled as u = log10(1 - p_c) ~ Uniform(-6, 0) (pc_prior="log1m"): the ML fits put p_c within
1e-3 of 1, where a uniform prior has almost no mass, and the Bayes factor depends on this choice (guide, section 6).
PLAUSIBLE: where VBMC starts looking (not part of the prior). The start x0 is the ML fit.

    python -m avdur_analysis.vbmc_fits --pids HH --models fusion causal

Results: results/vbmc/<pid>_<model>.json (ELBO, its SD, posterior summaries, VBMC diagnostics) and
<pid>_<model>_samples.npz (posterior samples in natural units).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import data as D
from . import fitting as F

OUT_DIR = D.RESULTS / "vbmc"
FIG_DIR = D.RESULTS / "figures" / "vbmc"
LOG_SIGMA = (float(np.log(0.01)), float(np.log(4.0)))
BOUNDS = dict(lapse=(0.0, 0.2), sigma=LOG_SIGMA, prob=(0.0, 1.0), log1m=(-6.0, 0.0))
PLAUSIBLE = dict(lapse=(0.002, 0.1), sigma=(float(np.log(0.03)), float(np.log(2.0))), prob=(0.02, 0.98),
                 log1m=(-5.0, -0.5))
N_SAMPLES = 50_000
LOG1M = (-6.0, 0.0)                    # log10(1 - p_c) range for pc_prior="log1m"
PC_PRIOR = "uniform"                   # module default; fit(..., pc_prior=...) overrides


def kind(name, pc_prior=None):
    if name.startswith("p_c") and (pc_prior or PC_PRIOR) == "log1m":
        return "log1m"
    return "lapse" if name.startswith("lapse") else "sigma" if name.startswith("sigma") else "prob"


def to_natural(theta, names):
    """Sampling space -> model parameters (exp of the log sigmas; p_c = 1 - 10^u)."""
    theta = np.asarray(theta, float)
    f = {"sigma": np.exp, "log1m": lambda u: 1 - 10.0 ** u}
    return np.array([f.get(kind(n), lambda v: v)(v) for v, n in zip(theta.T, names)]).T


def to_sampling(x, names):
    f = {"sigma": np.log, "log1m": lambda p: np.log10(max(1 - p, 10.0 ** LOG1M[0] * 1.01))}
    return np.array([f.get(kind(n), lambda v: v)(v) for v, n in zip(x, names)])


def log_prior_const(names):
    """log of the uniform prior density: -sum log(width) over the parameters."""
    return -float(sum(np.log(BOUNDS[kind(n)][1] - BOUNDS[kind(n)][0]) for n in names))


def make_log_joint(model, des, names):
    """log p(data | theta) + log p(theta), theta in the sampling space (what VBMC integrates)."""
    lp = log_prior_const(names)

    def log_joint(theta):
        return -F.neg_log_lik(to_natural(np.ravel(theta), names), model, des, names) + lp
    return log_joint


def ml_fit(pid, model):
    """The saved ML fit of fitting.py (the start of VBMC and the reference in the figures)."""
    state = "complete" if D.status(pid)["complete"] else "partial"
    rec = json.loads(F.fit_path(pid, model, state).read_text())
    return rec


def _tag(model, pc_prior, seed=0):
    return model + ("_pclog" if model == "causal" and pc_prior == "log1m" else "") + (f"_seed{seed}" if seed else "")


def fit(pid, model, seed=0, verbose=True, pc_prior="uniform"):
    """Run VBMC for one participant and model; save and return the summary. pc_prior: "uniform" or "log1m"."""
    global PC_PRIOR
    PC_PRIOR = pc_prior
    from pyvbmc import VBMC
    des = F.design(pid)
    names = F.param_names(model)
    lb = np.array([BOUNDS[kind(n)][0] for n in names])
    ub = np.array([BOUNDS[kind(n)][1] for n in names])
    plb = np.array([PLAUSIBLE[kind(n)][0] for n in names])
    pub = np.array([PLAUSIBLE[kind(n)][1] for n in names])
    ml = ml_fit(pid, model)
    x0 = np.clip(to_sampling([ml["params"][n] for n in names], names), plb, pub)
    np.random.seed(seed)
    t0 = time.time()
    vbmc = VBMC(make_log_joint(model, des, names), x0[None, :], lb[None, :], ub[None, :], plb[None, :],
                pub[None, :], options=dict(display="off" if not verbose else "iter"))
    vp, results = vbmc.optimize()
    seconds = time.time() - t0
    theta, _ = vp.sample(N_SAMPLES)
    x = to_natural(theta, names)
    summ = {n: dict(median=float(np.median(x[:, i])), lo=float(np.percentile(x[:, i], 2.5)),
                    hi=float(np.percentile(x[:, i], 97.5)), mean=float(x[:, i].mean()), ml=float(ml["params"][n]))
            for i, n in enumerate(names)}
    rec = dict(participant=pid, model=model, pc_prior=pc_prior if model == "causal" else None, names=names, elbo=float(results["elbo"]),
               elbo_sd=float(results["elbo_sd"]), success=bool(results["success_flag"]),
               n_eval=int(results["func_count"]), iterations=int(results["iterations"]), seconds=round(seconds, 1),
               ml_nll=float(ml["nll"]), ml_aic=float(ml["aic"]), ml_bic=float(ml["bic"]), log_prior=log_prior_const(names),
               posterior=summ, priors=dict(lapse="Uniform(0, 0.2)", sigma="log-uniform(0.01, 4)",
                                          p_c="Uniform(0, 1)" if pc_prior == "uniform" else "log10(1-p_c) ~ Uniform(-6, 0)"),
               data_files=des.files, n_trials=des.n_trials, seed=seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = _tag(model, pc_prior, seed)
    (OUT_DIR / f"{pid}_{tag}.json").write_text(json.dumps(rec, indent=1))
    np.savez_compressed(OUT_DIR / f"{pid}_{tag}_samples.npz", names=np.array(names), samples=x)
    PC_PRIOR = "uniform"
    if verbose:
        print(f"[vbmc] {pid} {tag}: ELBO {rec['elbo']:.2f} +/- {rec['elbo_sd']:.2f}, {rec['n_eval']} evaluations, "
              f"{seconds:.0f} s, stable={rec['success']}")
    return rec


def load(pid, model):
    p = OUT_DIR / f"{pid}_{model}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    s = np.load(OUT_DIR / f"{pid}_{model}_samples.npz")
    rec["samples"] = s["samples"]
    return rec


def compare(pid, models=("fusion", "causal")):
    """ELBO (log evidence) and ML criteria side by side; differences relative to the first model.
    Positive delta log evidence = evidence for that model over the first; AIC/BIC: negative = better."""
    rows = []
    for m in models:
        r = load(pid, m)
        if r is None:
            continue
        rows.append(dict(model=m, elbo=r["elbo"], elbo_sd=r["elbo_sd"], ml_loglik=-r["ml_nll"], aic=r["ml_aic"],
                         bic=r["ml_bic"], n_eval=r["n_eval"], seconds=r["seconds"], stable=r["success"]))
    import pandas as pd
    t = pd.DataFrame(rows)
    if len(t):
        t["d_log_evidence"] = t.elbo - t.elbo.iloc[0]
        t["d_aic"] = t.aic - t.aic.iloc[0]
        t["d_bic"] = t.bic - t.bic.iloc[0]
    return t


LABELS = dict(lapse="lapse λ", sigma_a_low="σ_A low", sigma_a_high="σ_A high", sigma_v="σ_V", p_c="p_c",
              p_switch_low="p_switch low", p_switch_high="p_switch high")


def fig_posteriors(pid, models=("fusion", "causal"), save=True):
    """Posterior marginals (histograms of VBMC samples) for each parameter and model; vertical lines: ML fit.
    Last panel: the posterior of p_c (causal inference) on its own axis."""
    import matplotlib.pyplot as plt
    from . import style as St
    recs = {m: load(pid, m) for m in models}
    recs = {m: r for m, r in recs.items() if r is not None}
    names = list(dict.fromkeys(n for r in recs.values() for n in r["names"]))
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2))
    for ax, n in zip(np.atleast_1d(axes), names):
        for m, r in recs.items():
            if n not in r["names"]:
                continue
            style = dict(St.MODEL_STYLE[m.split("_")[0]])
            if "pclog" in m:
                style.update(color="#c27ba0", label=style["label"] + ", log(1-p_c) prior")
            v = r["samples"][:, r["names"].index(n)]
            ax.hist(v, bins=60, density=True, histtype="step", lw=1.6, color=style["color"], label=style["label"])
            ax.axvline(r["posterior"][n]["ml"], color=style["color"], ls="--", lw=1)
        ax.set_xlabel(LABELS.get(n, n))
        ax.set_yticks([])
    np.atleast_1d(axes)[0].set_ylabel("Posterior density")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    if "p_c" in names:                        # p_c piles up at 1: show 1 - p_c on a log axis instead
        ax = np.atleast_1d(axes)[names.index("p_c")]
        ax.cla()
        for m, r in recs.items():
            if "p_c" not in r["names"]:
                continue
            style = dict(St.MODEL_STYLE[m.split("_")[0]])
            if "pclog" in m:
                style.update(color="#c27ba0", label=style["label"] + ", log(1-p_c) prior")
            q = np.clip(1 - r["samples"][:, r["names"].index("p_c")], 1e-7, 1)
            ax.hist(np.log10(q), bins=60, density=True, histtype="step", lw=1.6, color=style["color"], label=style["label"])
            ax.axvline(np.log10(max(1 - r["posterior"]["p_c"]["ml"], 1e-7)), color=style["color"], ls="--", lw=1)
        ax.set_xlabel("log10(1 - p_c)")
        ax.set_yticks([])
        ax.legend(fontsize=7)
    fig.suptitle(f"{pid}: VBMC posteriors (lines: posterior samples; dashed: ML fit)", y=1.03)
    fig.tight_layout()
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"posteriors_{pid}.{ext}")
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pids", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=["fusion", "causal"])
    ap.add_argument("--figure-models", nargs="+", default=None, help="saved fits to compare and draw (default --models)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pc-prior", default="uniform", choices=["uniform", "log1m"])
    a = ap.parse_args(argv)
    for pid in a.pids or D.complete_participants():
        for m in a.models:
            fit(pid, m, seed=a.seed, verbose=False, pc_prior=a.pc_prior)
        shown = a.figure_models or a.models
        print(compare(pid, shown).round(2).to_string())
        fig_posteriors(pid, shown)


if __name__ == "__main__":
    main()
