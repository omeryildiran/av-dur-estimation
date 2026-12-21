"""Tables and figures from the cached fits. Run from literature_reanalysis/:  python -m litfit.figures acerbi2018 locke2017 liu2026
Writes results/<dataset>/figures/*.png and results/<dataset>/model_table.csv."""
import sys

import pandas as pd

from . import report as R

CRIT = "aic"


def acerbi():
    from . import acerbi2018 as A
    out = A.OUT / "figures"
    out.mkdir(exist_ok=True)
    df = R.load_fits("acerbi2018")
    t = R.table(df, A.MODELS, crit=CRIT)
    t.to_csv(A.OUT / "model_table.csv", float_format="%.2f")
    R.fig_delta(df, "Heading (Acerbi et al. 2018), left/right", out / "delta_aic_main.png", models=R.MAIN, crit=CRIT)
    R.fig_delta(df, "Heading, with robustness variants", out / "delta_aic_all.png", models=A.MODELS, crit=CRIT)
    A.figure_pse(R.MAIN, out / "pse_by_disparity.png", what="pse")
    return t


def locke():
    from . import locke2017 as L
    out = L.OUT / "figures"
    out.mkdir(exist_ok=True)
    df = R.load_fits("locke2017")
    df["subject"] = df.unit.str.split("_").str[0]
    t = R.table(df, L.MODELS, by="unit", crit=CRIT)
    t.to_csv(L.OUT / "model_table_by_session.csv", float_format="%.2f")
    ts = R.table(df, L.MODELS, by="subject", crit=CRIT)        # AIC summed over the 4 sessions
    ts.to_csv(L.OUT / "model_table.csv", float_format="%.2f")
    R.fig_delta(df, "Rate (Locke & Landy 2017), summed over sessions", out / "delta_aic_main.png", models=L.MODELS,
                crit=CRIT, by="subject", ymax=25)
    st = L.sigma_table(L.MODELS)
    st.to_csv(L.OUT / "sigma_table.csv", float_format="%.3f")
    L.figure_sigma(st, L.MODELS, out / "sigma_by_session.png")
    return ts


def liu():
    from . import liu2026 as U
    out = U.OUT / "figures"
    out.mkdir(exist_ok=True)
    df = R.load_fits("liu2026")
    t = R.table(df, U.MODELS, crit=CRIT)
    t.to_csv(U.OUT / "model_table.csv", float_format="%.2f")
    R.fig_delta(df, "Localization (Liu et al. 2026)", out / "delta_aic_main.png", models=R.MAIN, crit=CRIT)
    R.fig_delta(df, "Localization, with per-report switching", out / "delta_aic_all.png", models=U.MODELS, crit=CRIT)
    U.figure_bias(R.MAIN, path=out / "bias_by_disparity.png")
    U.figure_capture(path=out / "capture_large_disparity.png")
    return t


def hong():
    from . import hong2022 as H
    out = H.OUT / "figures"
    out.mkdir(exist_ok=True)
    df = R.load_fits("hong2022")
    models = ("fusion", "causal", "causal_pm", "switching", "switching_task")
    t = R.table(df, models, crit=CRIT)
    t.to_csv(H.OUT / "model_table.csv", float_format="%.2f")
    R.fig_delta(df, "Localization (Hong et al. 2022), pre-learning", out / "delta_aic_main.png", models=R.MAIN, crit=CRIT)
    R.fig_delta(df, "Localization (Hong et al. 2022), more variants", out / "delta_aic_all.png", models=models, crit=CRIT)
    H.figure_capture(path=out / "capture_large_disparity.png")
    return t


RUN = dict(acerbi2018=acerbi, locke2017=locke, liu2026=liu, hong2022=hong)
BY = dict(acerbi2018="unit", locke2017="subject", liu2026="unit", hong2022="unit")


def summary(models=R.MAIN, crit=CRIT):
    """One row per dataset: participants, how many each model wins among `models`, head-to-head counts
    (AIC lower by more than 4 counts as a win), and AIC summed over participants relative to fusion."""
    rows = []
    for name, by in BY.items():
        df = R.load_fits(name)
        if df.empty:
            continue
        df["subject"] = df.unit.str.split("_").str[0]
        t = df[df.model.isin(models)].pivot_table(index=by, columns="model", values=crit, aggfunc="sum")
        if not set(models) <= set(t.columns):
            continue
        t = t[list(models)].dropna()
        if t.empty:
            continue
        row = dict(dataset=name, n=len(t))
        best = t.idxmin(axis=1)
        for m in models:
            row[f"best_{m}"] = int((best == m).sum())
        d_sf = t["switching"] - t["fusion"]
        d_sc = t["switching"] - t["causal"]
        row["switch_beats_fusion"] = int((d_sf < -4).sum())
        row["fusion_beats_switch"] = int((d_sf > 4).sum())
        row["switch_beats_causal"] = int((d_sc < -4).sum())
        row["causal_beats_switch"] = int((d_sc > 4).sum())
        for m in models[1:]:
            row[f"sum_d_{m}"] = round(float((t[m] - t["fusion"]).sum()), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("dataset")

if __name__ == "__main__":
    for name in sys.argv[1:] or RUN:
        t = RUN[name]()
        print(name)
        print(t.round(1).to_string())
        print(t.best.value_counts().to_string(), "\n")
