"""Article figure: unimodal results (manuscript_v2, Figure "unimodal_data_fits"). A: pooled answers and the average
fitted psychometric function per condition; B: JND in ms (box plots, one point per participant); C, D: sigma and
PSE fitted separately for test-first and test-second trials, one line per participant. Reads the saved psychometric
fits (results/psychometric/) and the cleaned trials.

    python -m avdur_analysis.unimodal_figure manuscript_v2/assets/figures/unimodal_results.pdf
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
from . import data as D, raw_figures as R, style as St

pids = D.analysed_participants()
tab = lambda a: pd.concat([pd.read_csv(p) for p in (D.RESULTS / "psychometric").glob(f"*/*_{a}.csv")]).query("participant in @pids")
u, o = tab("unimodal"), tab("unimodal_order")
assert sorted(u.participant.unique()) == sorted(pids) and len(o) == 6 * len(pids), (len(u), len(o))
CONDS = ["A_low", "V", "A_high"]; COL = {c: St.UNIMODAL_STYLE[c]["color"] for c in CONDS}
NAME = {"A_low": "Low-noise\nauditory", "V": "Visual", "A_high": "High-noise\nauditory"}
St.setup(scale=0.72)
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9.4, 7.2), gridspec_kw=dict(width_ratios=[1.25, 1], hspace=0.36, wspace=0.3))

trials = pd.concat([D.load_unimodal(p)[0] for p in pids]); ms = np.geomspace(40, 2300, 300)
edges = np.log(np.array([40, 75, 270, 340, 410, 470, 530, 600, 680, 780, 1000, 2300]) / 500)
for i, k in enumerate(CONDS):
    a.plot(ms, R._curve_ms(u[u.condition == k], ms), color=COL[k], lw=2.4, zorder=3)
    t = trials[trials.condition == k]; g = t.groupby(np.digitize(t.x, edges)).agg(x=("x", "mean"), p=("chose_test", "mean"), n=("x", "size"))
    a.errorbar(500 * np.exp(g.x) * (1 + 0.015 * (i - 1)), g.p, yerr=np.sqrt(g.p * (1 - g.p) / g.n), fmt="o", color=COL[k], ms=5.5, mec="white", mew=0.5, elinewidth=1.3, capsize=2.5, zorder=4)
St.duration_axis(a); a.axvline(500, **St.GUIDE); a.axhline(0.5, **St.GUIDE); a.set_ylim(-0.03, 1.03); a.set_yticks([0, 0.25, 0.5, 0.75, 1]); a.set_yticklabels(["0", "", "0.5", "", "1"])
a.set_xlabel("Test duration (ms)"); a.set_ylabel("p(“test longer”)")
a.legend(handles=[Line2D([], [], color=COL[k], lw=2.4, label=NAME[k].replace("\n", " ")) for k in CONDS], loc="upper left", frameon=False, handlelength=1.6)

rng = np.random.default_rng(3)
for i, k in enumerate(CONDS):
    v = u[u.condition == k].jnd_ms.to_numpy()
    b.boxplot([v], positions=[i], widths=0.52, showfliers=False, patch_artist=True, boxprops=dict(facecolor=(*matplotlib.colors.to_rgb(COL[k]), 0.25), edgecolor=COL[k]),
              medianprops=dict(color=COL[k], lw=2.4), whiskerprops=dict(color=COL[k]), capprops=dict(color=COL[k]))
    b.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=26, color=COL[k], edgecolors="white", linewidths=0.6, zorder=4)
# the marks show the tests on sigma, as in the text
s = u.pivot(index="participant", columns="condition", values="sigma")
for x1, x2, y in ((0, 1, 250), (1, 2, 400), (0, 2, 455)):
    p = wilcoxon(s[CONDS[x1]], s[CONDS[x2]], method="exact").pvalue; print(CONDS[x1], CONDS[x2], round(p, 4))
    b.plot([x1 + 0.03, x1 + 0.03, x2 - 0.03, x2 - 0.03], [y - 10, y, y, y - 10], color="0.2", lw=1.2)
    m = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 / 3 else "n.s."
    b.text((x1 + x2) / 2, y + (4 if m == "n.s." else -6), m, ha="center", va="bottom", fontsize=plt.rcParams["font.size"] * 0.9)
b.set_ylim(0, 500); b.set_ylabel("JND (ms)")

for ax, col, lim, lab in ((c, "sigma", (0.03, 3), "σ of the psychometric function"), (d, "pse_ms", (300, 1300), "PSE (ms)")):
    w = o.pivot(index="participant", columns=["base_condition", "order"], values=col)
    assert w.to_numpy().min() >= lim[0] and w.to_numpy().max() <= lim[1], (col, w.to_numpy().min(), w.to_numpy().max())
    for i, k in enumerate(CONDS):
        y1, y2 = w[(k, "test_first")].to_numpy(), w[(k, "test_second")].to_numpy()
        for p, q in zip(y1, y2): ax.plot([i - 0.2, i + 0.2], [p, q], color=COL[k], lw=1.1, alpha=0.45, zorder=2)
        ax.scatter(np.full(len(y1), i - 0.2), y1, s=24, color=COL[k], zorder=3); ax.scatter(np.full(len(y2), i + 0.2), y2, s=24, facecolors="white", edgecolors=COL[k], linewidths=1.3, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(*lim); ax.set_ylabel(lab)
St.plain_log_y(c)
d.set_yticks([300, 400, 500, 700, 1000]); d.set_yticklabels(["300", "400", "500", "700", "1000"]); d.minorticks_off(); d.axhline(500, **St.GUIDE)
for ax in (b, c, d): ax.set_xticks(range(3)); ax.set_xticklabels([NAME[k] for k in CONDS]); ax.set_xlim(-0.55, 2.55)
c.legend(handles=[Line2D([], [], color="0.3", marker="o", ls="", mfc=f, label=l) for f, l in (("0.3", "Test first"), ("white", "Test second"))], loc="lower right", frameon=False, handletextpad=0.2)
for ax, l, x in ((a, "A", -0.13), (b, "B", -0.2), (c, "C", -0.13), (d, "D", -0.2)): ax.text(x, 1.07, l, transform=ax.transAxes, va="top", fontsize=plt.rcParams["axes.titlesize"] * 1.25)
fig.savefig(sys.argv[1], bbox_inches="tight")
