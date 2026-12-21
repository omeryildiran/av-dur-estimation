"""Model and parameter recovery for the order-aware models: by default the main order model, contraction of each
cue (order_models_cue.py); --variant interval for contraction of the interval (order_models.py). The same scheme as
recovery.py:

    python -m avdur_analysis.recovery_order --n 50 --workers 7
    python -m avdur_analysis.recovery_order --variant interval --n 50

Each synthetic dataset has the cells (stimuli, presentation order and trial counts) of a randomly chosen complete
participant, with answers drawn from a generating order model whose parameters come from group-level distributions
of the real order-model fits of every analysed participant, partial ones included (D.analysed_participants(); nine
on 19 Dec 2026) (recovery.group_distribution's rules; the contraction weights g logit-normal, the
first-interval biases b of the cue model (and the interval model's reference) normal on the log scale).
Runs before 5 Dec 2026 used the cue model's (g, ref) form; parameter_table() converts them to b = (1 - g)(ref - log 0.5). Every dataset is fitted with all three order models (best AIC = recovered
model), and the generating model's own fit gives the parameter recovery, so one run gives both figures.
Results are appended to results/recovery_order[_cue][_bads]/<model>.jsonl (stop and resume freely).
Starts (N_STARTS = 3, the variant's _starts): the design participant's own interval-model fit and its pre-5-Dec
free-reference fit where it exists (the same for every dataset on that design; never the true parameters), plus a Sobol point.

Optimiser (19 Dec 2026): BADS (OPTIMIZER; order_models_cue.minimize_nll), as the main fits. The runs before were
L-BFGS-B and are kept apart: results/recovery_order_cue/ (4 Dec 2026, the cue model's (g, ref) form, generating
distributions from the (g, ref) fits, and causal fits at p_c = 1 scored with the old clip, see models.py).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D
from . import fitting as F
from . import models as M
from . import recovery as R
from . import style as St

N_STARTS = 3
OPTIMIZER = "bads"
G_RANGE = (0.05, 0.99)
B_CLIP = (-1.0, 1.0)       # drawn first-interval biases, log units
VARIANT = "cue"            # the main order model since 4 Dec 2026 (contraction of each cue)


def _variant(variant):
    from . import order_models as O
    return O._variant(variant)


def out_dir(variant, optimizer=None):
    optimizer = optimizer or OPTIMIZER
    return D.RESULTS / ("recovery_order" + ("_cue" if variant == "cue" else "") +
                        ("" if optimizer == "lbfgsb" else f"_{optimizer}"))


def _suffix(variant):
    return "_order" + ("_cue" if variant == "cue" else "") + ("" if OPTIMIZER == "lbfgsb" else f"_{OPTIMIZER}")


def group_distribution(model, variant=VARIANT):
    V = _variant(variant)
    table = V.fit_all(models=[model])
    table = table[table.model == model]
    dist = {}
    for name in V.param_names(model):
        v = table[name].to_numpy(float)
        if name.startswith("lapse"):
            dist[name] = ("uniform", *R.LAPSE_RANGE)
        elif name.startswith("sigma"):
            lv = np.log(v)
            dist[name] = ("lognormal", float(lv.mean()), float(max(lv.std(ddof=1), R.SIGMA_SD_MIN)))
        elif name.startswith("ref"):                       # already a log duration
            dist[name] = ("normal", float(v.mean()), float(max(v.std(ddof=1), 0.2)))
        elif name.startswith("b_"):                        # first-interval bias, log units
            dist[name] = ("normal", float(v.mean()), float(max(v.std(ddof=1), 0.05)))
        else:                                              # probabilities and contraction weights
            c = np.clip(v, 0.02, 0.98)
            lv = np.log(c / (1 - c))
            dist[name] = ("logitnormal", float(lv.mean()), float(max(lv.std(ddof=1), R.LOGIT_SD_MIN)))
    return dist


def draw(dist, rng):
    out = R.draw({k: v for k, v in dist.items() if v[0] != "normal"}, rng)
    for name, (kind, a, b) in dist.items():
        if kind == "normal":
            lo, hi = (M.BOX[0] + 0.1, M.BOX[1] - 0.1) if name.startswith("ref") else B_CLIP
            out[name] = float(np.clip(rng.normal(a, b), lo, hi))
        elif name.startswith("g"):
            out[name] = float(np.clip(out[name], *G_RANGE))
    return out


def simulate(V, des, model, prm, rng):
    probs = V.cell_probabilities(model, prm, des)
    new = {}
    for part in ("uni_a", "uni_v", "main"):
        frame = getattr(des, part)
        if part in probs:
            frame = frame.copy()
            frame["k"] = rng.binomial(frame["n"].to_numpy(int), probs[part])
        new[part] = frame
    return F.Design(des.pid, new["uni_a"], new["uni_v"], new["main"], des.files, des.n_trials)


def fit_design(V, des, model, n_starts=N_STARTS, seed=0, optimizer=None):
    from . import order_models_cue as C
    names = V.param_names(model)
    bounds = V._bounds(names)
    lo, hi = [b[0] for b in bounds], [b[1] for b in bounds]
    res = [C.minimize_nll(V.neg_log_lik, np.clip(x0, lo, hi), (model, des, names), names, bounds,
                          optimizer or OPTIMIZER, seed + i)
           for i, x0 in enumerate(V._starts(des, model, n_starts, seed))]
    best = min(res, key=lambda r: r["nll"])
    return dict(zip(names, best["x"])), best["nll"], [r["nll"] for r in res]


def _one(variant, gen, seed, dist):
    V = _variant(variant)
    rng = np.random.default_rng(seed)
    pids = D.complete_participants()
    pid = pids[rng.integers(len(pids))]
    true = draw(dist, rng)
    sim = simulate(V, V.design(pid), gen, true, rng)
    fits = {}
    for m in M.MODELS:
        t0 = time.time()
        prm, nll, starts = fit_design(V, sim, m, seed=seed)
        k = len(prm)
        fits[m] = dict(params=prm, nll=nll, aic=2 * k + 2 * nll, bic=k * np.log(sim.n_trials) + 2 * nll,
                       starts=starts, seconds=round(time.time() - t0, 1))
    return dict(kind="model", variant=variant, optimizer=OPTIMIZER, generating=gen, seed=int(seed), design=pid,
                true=true, fits=fits)


def run(n=50, variant=VARIANT, workers=None, seed0=21000):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out = out_dir(variant)
    out.mkdir(parents=True, exist_ok=True)
    per_model = []
    for gi, gen in enumerate(M.MODELS):
        path = out / f"{gen}.jsonl"
        done = {json.loads(line)["seed"] for line in path.read_text().splitlines()} if path.exists() else set()
        dist = group_distribution(gen, variant)
        seeds = [s for s in range(seed0 + 10000 * gi, seed0 + 10000 * gi + 10 * n) if s not in done][: max(0, n - len(done))]
        per_model.append([(variant, gen, s, dist) for s in seeds])
    # interleave the generating models, so partial results are balanced across them at any time
    jobs = [j for group in zip(*[g + [None] * (max(map(len, per_model)) - len(g)) for g in per_model])
            for j in group if j is not None]
    print(f"[recovery_order] {variant}: {len(jobs)} datasets on {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_one, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            with open(out / f"{res['generating']}.jsonl", "a") as fh:
                fh.write(json.dumps(res) + "\n")
            print(f"[recovery_order] {i}/{len(jobs)} ({res['generating']}, design {res['design']}, "
                  f"{sum(v['seconds'] for v in res['fits'].values()):.0f} s)", flush=True)


def load(variant=VARIANT):
    rows = []
    for path in sorted(out_dir(variant).glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def confusion(variant=VARIANT, crit="aic"):
    t = pd.DataFrame([dict(generating=r["generating"], best=min(r["fits"], key=lambda m: r["fits"][m][crit]))
                      for r in load(variant)])
    if t.empty:
        return t
    return pd.crosstab(t.generating, t.best).reindex(index=M.MODELS, columns=M.MODELS, fill_value=0)


def _as_bias(p):
    """The cue model's (g, ref) form (runs before 5 Dec 2026) as (g, b): b = (1 - g)(ref - log 0.5)."""
    if "ref_a" not in p:
        return p
    p = dict(p)
    for c in "av":
        p[f"b_{c}"] = (1 - p[f"g_{c}"]) * (p.pop(f"ref_{c}") - M.LOG_STD)
    return p


def parameter_table(variant=VARIANT):
    rows = []
    for r in load(variant):
        true, fit = r["true"], r["fits"][r["generating"]]["params"]
        if variant == "cue":
            true, fit = _as_bias(true), _as_bias(fit)
        rows += [dict(model=r["generating"], parameter=k, true=v, recovered=fit[k], seed=r["seed"])
                 for k, v in true.items()]
    return pd.DataFrame(rows)


LABELS = dict(R.LABELS, g_first="g (first interval)", ref="ref (log s)", g_a="g_A", b_a="b_A (log)",
              g_v="g_V", b_v="b_V (log)")


def fig_model_recovery(variant=VARIANT, crit="aic", save=True):
    c = confusion(variant, crit)
    if c.empty:
        raise FileNotFoundError(f"no results: python -m avdur_analysis.recovery_order --variant {variant}")
    c = c[c.sum(1) > 0]
    prop = c.div(c.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(prop.to_numpy(), cmap="Greys", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(prop.to_numpy()):
        ax.text(j, i, f"{v:.2f}\n({c.iloc[i, j]})", ha="center", va="center", fontsize=12,
                color="white" if v > 0.6 else "black")
    ax.set_xticks(range(prop.shape[1]))
    ax.set_xticklabels([St.MODEL_STYLE[m]["label"] for m in prop.columns], rotation=15)
    ax.set_yticks(range(prop.shape[0]))
    ax.set_yticklabels([St.MODEL_STYLE[m]["label"] for m in prop.index])
    ax.set_xlabel(f"Best order model ({crit.upper()})")
    ax.set_ylabel("Generating order model")
    ax.set_title("Order models (" + ("contraction of each cue" if variant == "cue" else "contraction of the interval")
                 + ")", fontsize=12)
    fig.colorbar(im, ax=ax, label="Proportion")
    fig.tight_layout()
    return R._save(fig, f"fig_model_recovery_{crit}{_suffix(variant)}", save)


def fig_parameter_recovery(variant=VARIANT, save=True):
    V = _variant(variant)
    t = parameter_table(variant)
    if t.empty:
        raise FileNotFoundError(f"no results: python -m avdur_analysis.recovery_order --variant {variant}")
    models = [m for m in M.MODELS if m in set(t.model)]
    cols = list(dict.fromkeys(p for m in models for p in V.param_names(m)))
    fig, axes = plt.subplots(len(models), len(cols), figsize=(2.8 * len(cols), 2.9 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, p in enumerate(cols):
            ax = axes[i, j]
            s = t[(t.model == m) & (t.parameter == p)]
            if s.empty:
                ax.set_visible(False)
                continue
            lo, hi = min(s.true.min(), s.recovered.min()), max(s.true.max(), s.recovered.max())
            pad = 0.05 * (hi - lo + 1e-9)
            xx = np.linspace(lo - pad, hi + pad, 50)
            ax.plot(xx, xx, "k--", lw=1)
            ax.scatter(s.true, s.recovered, s=14, color=St.MODEL_STYLE[m]["color"], alpha=0.7)
            r = np.corrcoef(s.true, s.recovered)[0, 1] if len(s) > 2 else np.nan
            rmse = np.sqrt(np.mean((s.true - s.recovered) ** 2))
            ax.text(0.04, 0.96, f"r = {r:.2f}\nRMSE = {rmse:.3f}", transform=ax.transAxes, va="top", fontsize=9,
                    bbox=dict(fc="white", ec="0.7", lw=0.5))
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(f"true {LABELS.get(p, p)}", fontsize=10)
            ax.set_ylabel("recovered", fontsize=10)
            ax.tick_params(labelsize=9)
        axes[i, 0].annotate(St.MODEL_STYLE[m]["label"], xy=(-0.55, 0.5), xycoords="axes fraction", rotation=90,
                            va="center", ha="center", fontsize=13)
    n = t.groupby("model").seed.nunique().to_dict()
    fig.suptitle("Parameter recovery, order models (" +
                 ("contraction of each cue" if variant == "cue" else "contraction of the interval") + "; " +
                 ", ".join(f"{St.MODEL_STYLE[m]['label']}: N = {n[m]}" for m in models) + ")", y=1.01, fontsize=14)
    fig.tight_layout()
    return R._save(fig, f"fig_parameter_recovery{_suffix(variant)}", save)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50, help="datasets per generating model")
    ap.add_argument("--variant", choices=("interval", "cue"), default=VARIANT)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    run(args.n, args.variant, args.workers)


if __name__ == "__main__":
    main()
