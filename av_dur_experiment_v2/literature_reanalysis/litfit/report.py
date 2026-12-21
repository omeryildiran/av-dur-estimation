"""Tables and figures for the literature reanalysis, in the duration study's style (avdur_analysis.style: model colours,
thicker model lines, no bold, the same y range for every participant)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from avdur_analysis import style as S        # noqa: E402

MAIN = ("fusion", "causal", "switching")
EXTRA_STYLE = {"causal_sp": dict(color="#b07cc6", ls="-.", marker="o", label="Causal inference, free prior"),
               "switching_rel": dict(color="#5a6fa8", ls=(0, (1, 1)), marker="^", label="Switching, p = optimal weight"),
               "switching_task": dict(color="#5a6fa8", ls="-.", marker="v", label="Switching, task-aware"),
               "causal_sel": dict(color="#c9a0dc", ls="--", marker="s", label="Causal inference, model selection"),
               "causal_pm": dict(color="#8e5aa8", ls=(0, (3, 1, 1, 1)), marker="D", label="Causal inference, prob. matching")}
STYLE = {**S.MODEL_STYLE, **EXTRA_STYLE}


def load_fits(dataset, pattern="*.json"):
    rows = []
    for f in sorted((ROOT / "results" / dataset / "fits").glob(pattern)):
        r = json.loads(f.read_text())
        rows.append(dict(file=f.stem, model=r["model"], nll=r["nll"], k=r["k"], n=r["n_obs"], aic=r["aic"],
                         bic=r["bic"], near=r["n_near_best"], starts=r["n_starts"], **{f"prm_{k}": v for k, v in r["params"].items()}))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["unit"] = [f[: -len(m) - 1] for f, m in zip(df.file, df.model)]
    return df


def table(df, models=MAIN, by="unit", crit="aic"):
    """Wide table: crit per unit and model, differences from fusion, and the best model."""
    t = df[df.model.isin(models)].pivot_table(index=by, columns="model", values=crit, aggfunc="sum")[list(models)]
    out = t.sub(t["fusion"], axis=0).drop(columns="fusion").add_prefix("d_")
    out["best"] = t.idxmin(axis=1)
    out["margin"] = t.apply(lambda r: np.sort(r.values)[1] - np.sort(r.values)[0], axis=1)
    return out


def fig_delta(df, title, path, models=MAIN, crit="aic", by="unit", ymax=200):
    """Per participant: crit of each model minus the best model's (0 = best)."""
    t = df[df.model.isin(models)].pivot_table(index=by, columns="model", values=crit, aggfunc="sum")[list(models)]
    d = t.sub(t.min(axis=1), axis=0)
    S.setup(0.8)
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(d) * len(models) / 3, 3.6))
    x = np.arange(len(d))
    wbar = 0.8 / len(models)
    for i, m in enumerate(models):
        st = STYLE[m]
        ax.bar(x + (i - (len(models) - 1) / 2) * wbar, d[m].clip(upper=ymax), wbar, color=st["color"], label=st["label"],
               alpha=0.85)
    ax.set_xticks(x, d.index, rotation=0)
    ax.set_ylabel(f"Δ{crit.upper()} from the best model")
    ax.set_ylim(0, ymax)
    ax.axhline(4, **S.GUIDE)
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=len(models))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return d


def probit_fit(x, k, n, lapse=0.02):
    """ML cumulative Gaussian (mu, sigma) with a fixed lapse; k may be expected counts (model curves)."""
    x, k, n = map(lambda a: np.asarray(a, float), (x, k, n))

    def nll(th):
        p = lapse / 2 + (1 - lapse) * ndtr((x - th[0]) / np.exp(th[1]))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(p) + (n - k) * np.log1p(-p))
    best = min((minimize(nll, [m0, np.log(s0)], method="Nelder-Mead") for m0 in (-10, 0, 10) for s0 in (3, 15)),
               key=lambda r: r.fun)
    return float(best.x[0]), float(np.exp(best.x[1]))
