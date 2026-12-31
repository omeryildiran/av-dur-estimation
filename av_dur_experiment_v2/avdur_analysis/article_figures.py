"""Article figures for the main experiment and the models (manuscript_v2). Everything is read from saved results: the
psychometric fits (results/psychometric/), the main model fits (results/model_fits_order_cue/), the fits to simulated
experiments (results/model_sim_pf_cue/) and the recovery runs (results/recovery_order_cue_bads_lapse10/); nothing is fitted or
simulated here. Participants are labelled with
their IDs in lower case. unimodal_scheme and conflict_scheme (the illustrations of the
tasks) use the experiment's own timing and sound code instead.

    python -m avdur_analysis.article_figures manuscript_v2/assets/figures [name ...]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Patch, Polygon, Rectangle
from . import data as D, raw_figures as R, style as St

NOISES = ((D.NOISE_LOW, "Low auditory noise"), (D.NOISE_HIGH, "High auditory noise"))
MODELS = ("fusion", "causal", "switching")
CONFLICTS = (-450, -250, -167, -83, 0, 83, 167, 250, 450)
CTICKS = (-450, 0, 450)
pids = D.analysed_participants()
label = {p: p.lower() for p in pids}


def psychometric(analysis):
    t = pd.concat([pd.read_csv(p) for p in (D.RESULTS / "psychometric").glob(f"*/*_{analysis}.csv")]).query("participant in @pids")
    assert set(t.participant) == set(pids), analysis
    return t.reset_index(drop=True)


def model_fits():
    return {(r["participant"], r["model"]): r for r in
            (json.loads(p.read_text()) for p in (D.RESULTS / "model_fits_order_cue").glob("*/*.json")) if r["participant"] in pids}


def simulated(analysis="main"):
    """Median and 95% range of the psychometric fits to the 1000 simulated experiments (saved by order_models)."""
    rows = []
    for p in pids:
        for m in MODELS:
            z = np.load(D.RESULTS / "model_sim_pf_cue" / f"{p}_{m}_{analysis}.npz")
            for i, c in enumerate(z["conditions"]):
                _, tag, cms = str(c).split("_")
                row = dict(participant=p, model=m, noise=D.NOISE_LOW if tag == "low" else D.NOISE_HIGH, conflict_ms=int(cms))
                for k, v in (("shift_ms", 500 * (np.exp(z["mu"][:, i]) - 1)), ("sigma", z["sigma"][:, i])):
                    row[k], (row[k + "_lo"], row[k + "_hi"]) = np.median(v), np.percentile(v, [2.5, 97.5])
                rows.append(row)
    return pd.DataFrame(rows)


def noise(t, n): return t[np.isclose(t.noise, n)]
def wide(t, col): return t.pivot(index="participant", columns="conflict_ms", values=col).loc[pids, list(CONFLICTS)]


def conflict_axis(ax, label=True):
    ax.set_xlim(-510, 510); ax.set_xticks(CTICKS); ax.set_xticklabels([str(c).replace("-", "−") for c in CTICKS]); ax.axvline(0, **St.GUIDE)
    if label: ax.set_xlabel("Audiovisual conflict (ms)")


def points(ax, x, y, e, color, ms=7.5):
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor=color, elinewidth=1.6, capsize=4, capthick=1.6, zorder=4); ax.plot(x, y, "o", color=color, ms=ms, mec="white", mew=0.6, zorder=6)


def letters(axes, x=-0.15, y=1.1):
    for ax, l in zip(np.ravel(axes), "ABCDEFGH"): ax.text(x, y, l, transform=ax.transAxes, va="top", fontsize=plt.rcParams["axes.titlesize"] * 1.15)


class Trial:
    """What the two illustrations of the tasks share (Figures 1 and 2). They are drawn in points at their printed size (one column of
    the article) and on the same time axis: a 500-ms standard, 450 ms, and a 350-ms test, with the gaps and sounds of the experiment."""
    W, k, left, test = 259.4, 0.0929, -418, 350; t1 = 950; t2 = t1 + test; right, end = t2 + 198, W - 20              # ms from the onset of the standard; points per ms; end: place of the question
    green, band, black, grey = "#3aa76d", "#e3f3ea", St.VISUAL_COLOR, "0.4"; big, mid, small = 9, 8, 6.8

    def __init__(self, H):
        plt.rcParams.update({"pdf.fonttype": 42, "savefig.pad_inches": 0}); self.fig = plt.figure(figsize=(self.W / 72, H / 72)); self.H = H
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, self.W); self.ax.set_ylim(0, H); self.ax.axis("off")

    def x(self, ms): return 39 + self.k * (np.asarray(ms, float) - self.left)
    def write(self, px, py, s, size=mid, ha="center", **kw): self.ax.text(px, py, s, fontsize=size, ha=ha, va=kw.pop("va", "center"), **kw)
    def arrow(self, a, b, y, style, size): self.ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle=style, lw=0.7, color=self.grey, shrinkA=0, shrinkB=0, mutation_scale=size))
    def uniform(self, lo, hi): v = self.gaps.pop(0); assert lo <= v <= hi; return v          # in place of the random generator: pre, ISI and post (s)

    def schedule(self, task, conflict=0.0):
        from avdur.schedule import make_schedule
        self.gaps = [-self.left / 1000, (self.t1 - 500) / 1000, (self.right - self.t2) / 1000]; return make_schedule(task, 2, self.test / 1000, conflict, 0.0, self, 120)

    def bands(self, top, low, color=band):
        for a, b in ((0, 500), (self.t1, self.t2)): self.ax.add_patch(Rectangle((self.x(a), low), self.k * (b - a), top - low, fc=color, ec="none", zorder=0))

    def header(self):
        for a, b, name in ((0, 500, "Standard (500 ms)"), (self.t1, self.t2, "Test (varying)")): self.write(self.x((a + b) / 2), self.H - 6, name, self.big); self.arrow(self.x(a) - 1, self.x(b) + 1, self.H - 15, "<->", 5)

    def sound(self, wave, y, scale, color, **kw):
        """A sound that starts at the first frame of the trial: its lowest and highest value in steps of 6 ms."""
        import experiment_settings as XS
        t = np.arange(len(wave)) / XS.SAMPLE_RATE * 1000 + self.left0; e = np.arange(self.left, self.right, 6.0); lo, hi = (np.array([f(wave[(t >= v) & (t < v + 6)]) for v in e]) for f in (np.min, np.max))
        g = scale or 13 / max(-lo.min(), hi.max()); self.ax.fill_between(self.x(e + 3), y + g * lo, y + g * hi, color=color, **{**dict(lw=0.2, zorder=3), **kw})

    def screens(self, y, places):
        for px, disk in places:
            self.ax.add_patch(Rectangle((px - 8.5, y - 8.5), 17, 17, fc="#808080", ec="none", zorder=5))
            if disk: self.ax.add_patch(Circle((px, y), 4.3, fc=disk, ec=self.black, lw=0.8, zorder=6))

    def disk_row(self, s, y):
        """When the disk is filled, timed from the onset of its own interval; returns (on, off) of the standard."""
        self.ax.plot(self.x([self.left, self.right]), [y, y], color="0.72", lw=0.6, zorder=1, solid_capstyle="butt"); out = []
        for i, t0 in enumerate((0, self.t1)):
            on, off = ((v - s.interval_frames(i)[0]) * 1000 / 120 for v in s.visual[i]); out.append((on, off)); self.ax.add_patch(Rectangle((self.x(t0 + on), y - 3.6), self.k * (off - on), 7.2, fc=self.black, ec="none", zorder=4))
        return out[0]

    def speaker(self, px, py, s=0.72):
        self.ax.add_patch(Polygon([(px + a * s, py + b * s) for a, b in ((0, -1.9), (2.6, -1.9), (6, -5), (6, 5), (2.6, 1.9), (0, 1.9))], fc=self.black, ec=self.black, lw=0.4, joinstyle="round", zorder=8))
        for r in (3.4, 6.2): self.ax.add_patch(Arc((px + 6.4 * s, py), 2 * r * s, 2 * r * s, theta1=-42, theta2=42, color=self.black, lw=0.8, zorder=8))

    def time(self, y): self.arrow(self.x(self.left), self.x(self.right) + 1, y, "-|>", 6); self.write(self.x(self.right) + 4, y, "Time", self.small, "left", color=self.grey)
    seen = property(lambda self: ((self.x(-322), "none"), (self.x(250), self.black), (self.x(838), "none"), (self.x((self.t1 + self.t2) / 2), self.black), (self.x(self.t2 + 102), "none")))          # the disk at these times, whatever the conflict


def unimodal_scheme():
    """The two single-cue tasks, to scale. A: signal and background noise of one trial at the two noise levels, with the amplitudes that were
    played. B: the screen during a visual trial and when the disk is filled."""
    import experiment_settings as XS
    from avdur.audio import AudioGenerator
    f = Trial(162); ax, H, low = f.ax, f.H, 11; s = f.schedule("unimodal_auditory"); f.left0 = -s.interval_frames(0)[0] * 1000 / 120
    f.header(); f.bands(H - 18, H - 91); gen = AudioGenerator(); raw = AudioGenerator(output_gain=1.0, clip_protect=False); signal = raw.trial_sound(s, 0.0, 7); scale = None
    for y, n, name in ((H - 36, XS.NOISE_LOW, "Low\nnoise"), (H - 73, XS.NOISE_HIGH, "High\nnoise")):
        g = gen.gain_for(n); noise = raw.trial_sound(s, n, 7) - signal; scale = scale or 16 / (g * np.abs(signal).max())          # same seed: the difference is the background
        f.sound(signal, y, scale * g, f.green); f.sound(noise, y, scale * g, f.black, zorder=4, alpha=0.85, lw=0); f.write(f.x(f.left) - 4, y, name, ha="right", linespacing=1.1)
    for y, c, name in ((H - 23, f.green, "Signal"), (H - 33, f.black, "Noise")): ax.add_patch(Rectangle((f.end - 17, y - 2.6), 5.2, 5.2, fc=c, ec="none")); f.write(f.end - 9, y, name, ha="left")
    f.write(f.end, H - 56, "Which\nsound was\nlonger?", linespacing=1.15)
    y = H - 116; f.bands(y + 13, low + 6, "0.93"); f.screens(y, f.seen); f.disk_row(f.schedule("unimodal_visual"), low + 13); f.write(f.x(f.left) - 4, y, "Screen", ha="right"); f.write(f.x(f.left) - 4, low + 13, "Disk\nfilled", ha="right", linespacing=1.1)
    f.write(f.end, y - 4, "Which\ninterval was\nlonger?", 7.5, linespacing=1.15); f.time(low - 5)
    for py, name, task in ((H - 6, "A", "Auditory"), (H - 99, "B", "Visual")): f.write(0, py, name, 11, "left"); f.write(11, py, task, f.big, "left")
    return f.fig


def conflict_scheme():
    """The main task, to scale: the sound of a trial, the screen, and when the disk is filled for each of the nine conflicts."""
    import experiment_settings as XS
    from avdur.audio import AudioGenerator
    f = Trial(191); ax, x, H = f.ax, f.x, f.H; sound, screens = H - 34, H - 60; rows = {c: H - 88 - 10.2 * i - 2.4 * ((c >= 0) + (c > 0)) for i, c in enumerate(CONFLICTS)}; low = rows[450] - 6.8
    f.bands(H - 18, low); f.header(); s = f.schedule("main"); f.left0 = -s.interval_frames(0)[0] * 1000 / 120; f.sound(AudioGenerator().trial_sound(s, D.NOISE_LOW, seed=7), sound, None, f.green)      # a low-noise trial
    f.screens(screens, f.seen + ((f.end, None),)); f.speaker(f.end - 4.8, screens); f.write(f.end, screens - 12, "Which\nsound was\nlonger?", va="top", linespacing=1.15)
    exact = {round(1000 * c): c for c in XS.TASKS["main"]["blocks"]["part1"]}; assert sorted(exact) == sorted(CONFLICTS)
    for c in CONFLICTS:
        y = rows[c]; on, off = f.disk_row(f.schedule("main", exact[c]), y); f.write(x(f.left) - 4, y, (f"{c:+d}" if c else "0").replace("-", "−") + " ms", ha="right")
        if c in CTICKS: f.write(x(250), y + 7.4 if c < 0 else y - 0.2, f"{off - on:.0f} ms", f.small, color=f.black if c < 0 else "white", zorder=5)      # above the short bar, inside the others
    f.write(x(f.left) - 4, rows[-450] + 11, "Conflict", ha="right"); f.write(12, sound, "Sound", ha="left"); f.write(12, screens, "Disk", ha="left"); f.speaker(0.5, sound, 0.68); ax.add_patch(Circle((4.6, screens), 3.7, fc=f.black, ec=f.black, lw=0.8))
    f.time(low - 5.5)
    return f.fig


def conflict_psychometric():
    """Pooled answers and the average fitted function per conflict, low and high auditory noise."""
    t, trials = psychometric("main"), pd.concat([D.load(p, "main")[0] for p in pids])
    edges = np.log(np.array([40, 75, 270, 340, 410, 470, 530, 600, 680, 780, 1000, 1500, 2300]) / 500); ms = np.geomspace(40, 2300, 300)
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 3.0), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (n, title) in zip(axes, NOISES):
        for k, c in enumerate(CONFLICTS):
            col = St.conflict_color(n, k, len(CONFLICTS)); r = noise(t, n); ax.plot(ms, R._curve_ms(r[r.conflict_ms == c], ms), color=col, lw=1.6, zorder=3)
            d = trials[np.isclose(trials.noise, n) & (trials.conflict_ms == c)]; g = d.assign(ms=500 * np.exp(d.x)).groupby(np.digitize(d.x, edges)).agg(ms=("ms", "mean"), p=("chose_test", "mean"), n=("x", "size")).query("n >= 10")
            ax.scatter(g.ms, g.p, s=0.24 * g.n, color=col, edgecolors="white", linewidths=0.35, alpha=0.9, zorder=4)
        St.duration_axis(ax); ax.set_xticks([50, 100, 200, 500, 2000]); ax.set_xticklabels(["50", "100", "200", "500", "2000"]); ax.axvline(500, **St.GUIDE); ax.axhline(0.5, **St.GUIDE); ax.set_ylim(-0.03, 1.03); ax.set_yticks([0, 0.5, 1]); ax.set_xlabel("Test duration (ms)"); ax.set_title(title)
    axes[0].set_ylabel("p(“test longer”)"); letters(axes, x=-0.13)
    k = fig.add_axes([0.2, -0.24, 0.7, 0.1]); k.set_xlim(-0.5, 8.5); k.set_ylim(0, 2); k.axis("off"); fs = plt.rcParams["font.size"] * 0.8           # colour key under the panels
    for i, c in enumerate(CONFLICTS):
        for y, n in ((1, D.NOISE_LOW), (0, D.NOISE_HIGH)): k.add_patch(Rectangle((i - 0.45, y + 0.1), 0.9, 0.8, color=St.conflict_color(n, i, len(CONFLICTS)), lw=0))
        k.text(i, 2.15, f"{c:+d}".replace("-", "−") if c else "0", ha="center", va="bottom", fontsize=fs)
    k.text(-0.7, 2.15, "Conflict (ms)", ha="right", va="bottom", fontsize=fs); k.text(-0.7, 1.5, "Low noise", ha="right", va="center", fontsize=fs); k.text(-0.7, 0.5, "High noise", ha="right", va="center", fontsize=fs)
    return fig


def conflict_pse():
    """A, B: PSE shift against conflict, every participant (thin lines) and the group mean with SEM. C, D: influence of vision, the
    change of the log PSE from no conflict as a share of the log difference between the visual duration and 500 ms."""
    t = psychometric("main"); fig, axes = plt.subplots(2, 2, figsize=(5.9, 6.1), sharey="row", gridspec_kw=dict(wspace=0.14, hspace=0.48)); c0 = [c for c in CONFLICTS if c]; far = np.linspace(-450, -250, 41)
    for (ax, bx), (n, title) in zip(axes.T, NOISES):
        w = wide(noise(t, n), "shift_ms"); assert w.abs().to_numpy().max() < 400, w; col = St.NOISE_COLORS[n]
        for p in pids: ax.plot(CONFLICTS, w.loc[p], color=col, lw=0.8, alpha=0.3, zorder=2)
        points(ax, CONFLICTS, w.mean(), w.sem(), col, ms=5.5); ax.plot(CONFLICTS, w.mean(), color=col, lw=2, zorder=4)
        ax.axhline(0, **St.GUIDE); conflict_axis(ax); ax.set_ylim(-400, 400); ax.set_yticks(range(-400, 401, 200)); ax.set_yticklabels([str(v).replace("-", "−") for v in range(-400, 401, 200)]); ax.set_title(title)
        l = np.log(1 + w / 500); v = pd.DataFrame({c: (l[c] - l[0]) / np.log(1 + c / 500) for c in c0}); assert v.min().min() > -1 and v.max().max() < 2, v
        if np.isclose(n, D.NOISE_HIGH): ax.plot(far, [(500 * np.exp(l[0] + v[-250] * np.log(1 + c / 500)) - 500).mean() for c in far], ls="--", color="0.25", lw=1.5, zorder=5)      # the influence at -250 ms, continued
        for side in ([c for c in c0 if c < 0], [c for c in c0 if c > 0]):
            for p in pids: bx.plot(side, v.loc[p, side], color=col, lw=0.8, alpha=0.3, zorder=2, clip_on=True)
            bx.plot(side, v[side].mean(), color=col, lw=2, zorder=4)
        points(bx, c0, v.mean(), v.sem(), col, ms=5.5); bx.axhline(0, **St.GUIDE); conflict_axis(bx); bx.set_ylim(-0.4, 1.2); bx.set_yticks([0, 0.5, 1])
    axes[0, 0].set_ylabel("PSE shift (ms)"); axes[1, 0].set_ylabel("Influence of vision"); letters(axes, x=-0.13, y=1.17)
    return fig


def conflict_order():
    """Main experiment, test-first and test-second trials fitted separately: PSE shift and sigma (median and quartiles over participants)."""
    t = psychometric("main_order"); assert len(t) == 2 * 2 * len(CONFLICTS) * len(pids) and t[["shift_ms", "sigma"]].notna().all(axis=None)          # every fit is used
    fig, axes = plt.subplots(2, 2, figsize=(5.9, 5.4), sharey="row", gridspec_kw=dict(wspace=0.14, hspace=0.42))
    for j, (n, title) in enumerate(NOISES):
        for order, mfc, ls, dx in (("test_first", St.NOISE_COLORS[n], "-", -7), ("test_second", "white", "--", 7)):
            g = noise(t, n).query("order == @order").groupby("conflict_ms"); x = np.array(CONFLICTS) + dx; kw = dict(color=St.NOISE_COLORS[n], mfc=mfc, ls=ls, marker="o", ms=5, lw=1.6, elinewidth=1.1)
            for ax, s in ((axes[0, j], g.shift_ms), (axes[1, j], g.sigma)): ax.errorbar(x, s.median(), yerr=[s.median() - s.quantile(.25), s.quantile(.75) - s.median()], capsize=3, **kw)
        axes[0, j].axhline(0, **St.GUIDE); axes[0, j].set_title(title); St.fixed_y(axes[1, j], "sigma"); axes[1, j].set_ylim(0.05, 2.5)
        for ax in axes[:, j]: conflict_axis(ax)
    axes[0, 0].set_ylabel("PSE shift (ms)"); axes[1, 0].set_ylabel("σ"); letters(axes, x=-0.13)
    axes[0, 0].legend(handles=[Line2D([], [], color="0.3", marker="o", ls=l, mfc=f, label=a) for a, l, f in (("Test first", "-", "0.3"), ("Test second", "--", "white"))], loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0)
    return fig


def optimal_integration():
    """Observed bimodal sigma without conflict against the optimal prediction from the unimodal sigmas (psychometric sigmas)."""
    u, m = psychometric("unimodal").pivot(index="participant", columns="condition", values="sigma").loc[pids], psychometric("main").query("conflict_ms == 0")
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 3.1), gridspec_kw=dict(wspace=0.3))
    for ax, (n, title), a in zip(axes, NOISES, ("A_low", "A_high")):
        opt = u[a] * u.V / np.hypot(u[a], u.V); obs = noise(m, n).set_index("participant").sigma.loc[pids]; ax.plot([0.05, 2], [0.05, 2], **St.GUIDE)
        ax.scatter(opt, obs, s=30, color=St.NOISE_COLORS[n], edgecolors="white", linewidths=0.7, zorder=3); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.07, 1.5); ax.set_ylim(0.07, 1.5)
        assert min(opt.min(), obs.min()) > 0.07 and max(opt.max(), obs.max()) < 1.5; ax.set_aspect("equal")
        for s, x in (("set_xticks", ax.set_xticklabels), ("set_yticks", ax.set_yticklabels)): getattr(ax, s)([0.1, 0.2, 0.5, 1]); x(["0.1", "0.2", "0.5", "1"])
        ax.minorticks_off(); ax.set_title(title); ax.set_xlabel("Predicted σ (optimal)")
    axes[0].set_ylabel("Observed σ (bimodal)"); letters(axes, x=-0.15)
    return fig


def model_handles(data=True):
    return [Line2D([], [], color="0.3", marker="o", ls="", label="Data")] * data + [Line2D([], [], color=s["color"], ls=s["ls"], lw=2.4, marker=s["marker"], mfc="white", ms=6, label=s["label"]) for s in St.MODEL_STYLE.values()]


def models_pse_sigma():
    """Group: PSE shift (mean, SEM) and sigma (median; small dots: participants), data and the three models."""
    t, pr = psychometric("main"), simulated(); fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.8), sharey="row", gridspec_kw=dict(wspace=0.12, hspace=0.36))
    for i, (col, how) in enumerate((("shift_ms", "mean"), ("sigma", "median"))):
        for ax, (n, title) in zip(axes[i], NOISES):
            w = wide(noise(t, n), col); c = St.NOISE_COLORS[n]
            for m in MODELS:
                y = getattr(wide(noise(pr[pr.model == m], n), col), how)(); s = St.MODEL_STYLE[m]
                ax.plot(CONFLICTS, y, color=s["color"], ls=s["ls"], marker=s["marker"], mfc="white", ms=5.5, lw=2.2, zorder=3)
            if col == "shift_ms": points(ax, CONFLICTS, w.mean(), w.sem(), c); ax.axhline(0, **St.GUIDE); ax.set_ylim(-260, 160); ax.set_yticks(range(-200, 101, 100)); ax.set_yticklabels(["−200", "−100", "0", "100"])
            else:
                assert w.min().min() > 0.09 and w.max().max() < 3
                for p in pids: ax.scatter(np.array(CONFLICTS) + 14, w.loc[p], s=9, color=c, alpha=0.35, linewidths=0, zorder=2)
                ax.plot(CONFLICTS, w.median(), "o", color=c, ms=7.5, mec="white", mew=0.6, zorder=5); St.fixed_y(ax, "sigma"); ax.set_ylim(0.09, 3)
            ax.set_title(title); conflict_axis(ax)
    axes[0, 0].set_ylabel("PSE shift (ms)"); axes[1, 0].set_ylabel("σ of the psychometric function"); letters(axes, x=-0.11)
    for ax in axes.flat: ax.set_xticks((-450, -250, 0, 250, 450)); ax.set_xticklabels(["−450", "−250", "0", "250", "450"])
    axes[0, 1].legend(handles=model_handles(), loc="lower right", frameon=False)
    return fig


def model_comparison(n_boot=10000):
    """A: delta AIC against forced fusion per participant (best model outlined). B: the sum with a 95% interval from
    resampling participants."""
    f = model_fits(); d = pd.DataFrame({m: [f[p, m]["aic"] - f[p, "fusion"]["aic"] for p in pids] for m in MODELS}, index=pids)
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.9, 3.7), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.62))
    lim = d.abs().to_numpy().max(); a.imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        a.text(j, i, "0" if j == 0 else f"{v:+.0f}".replace("-", "−"), ha="center", va="center", color="white" if abs(v) > 0.6 * lim else "black", fontsize=plt.rcParams["font.size"] * 0.85)
        if j == d.iloc[i].to_numpy().argmin(): a.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, ec="black", lw=1.8))
    a.set_xticks(range(3)); a.set_xticklabels(["Forced\nfusion", "Causal\ninference", "Cue\nswitching"]); a.set_yticks(range(len(pids))); a.set_yticklabels([label[p] for p in pids]); a.set_ylabel("Participant")
    a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()];
    idx = np.random.default_rng(0).integers(len(d), size=(n_boot, len(d)))
    for i, m in enumerate(MODELS[1:]):
        v = d[m].to_numpy(); lo, hi = np.percentile(v[idx].sum(1), [2.5, 97.5]); s = St.MODEL_STYLE[m]; print(m, round(v.sum(), 1), round(lo, 1), round(hi, 1))
        b.errorbar(i, v.sum(), yerr=[[v.sum() - lo], [hi - v.sum()]], fmt=s["marker"], color=s["color"], ms=10, capsize=7, lw=2)
    b.axhline(0, **St.GUIDE); b.set_xlim(-0.6, 1.6); b.set_ylim(-340, 20); b.set_yticks([-300, -200, -100, 0]); b.set_yticklabels(["−300", "−200", "−100", "0"]); b.set_xticks([0, 1]); b.set_xticklabels(["Causal\ninference", "Cue\nswitching"])
    a.set_title("ΔAIC"); b.set_title("Summed ΔAIC"); a.text(-0.2, 1.12, "A", transform=a.transAxes, va="top", fontsize=plt.rcParams["axes.titlesize"] * 1.15); b.text(-0.62, 1.12, "B", transform=b.transAxes, va="top", fontsize=plt.rcParams["axes.titlesize"] * 1.15)
    return fig


def switching_probability():
    """Fitted probability of relying on vision at low and high auditory noise, per participant, and the mean with SEM."""
    f = model_fits(); v = np.array([[f[p, "switching"]["params"][f"p_switch_{k}"] for k in ("low", "high")] for p in pids]); fig, ax = plt.subplots(figsize=(4.1, 3.7))
    for r in v: ax.plot([0, 1], r, "-o", color="0.62", lw=1.3, ms=5.5, mec="white", mew=0.6, zorder=2)
    ax.errorbar([0, 1], v.mean(0), yerr=v.std(0, ddof=1) / np.sqrt(len(v)), fmt="D-", color="black", ms=8, lw=2.4, capsize=5, zorder=4)
    ax.set_xlim(-0.3, 1.3); ax.set_xticks([0, 1]); ax.set_xticklabels(["Low", "High"]); ax.set_xlabel("Auditory noise"); ax.set_ylim(-0.02, 0.8); ax.set_ylabel("Probability of relying on vision")
    return fig


def posterior_common():
    """Mean posterior probability of a common cause in the fitted causal-inference model, one line per participant."""
    from . import order_models_cue as C
    f = model_fits(); C.fit = lambda pid, model, **k: f[pid, model]                    # the saved fits, never a new one
    po = pd.concat([C.posterior_by_conflict(p) for p in pids]); fig, axes = plt.subplots(1, 2, figsize=(5.9, 3.1), sharey=True, gridspec_kw=dict(wspace=0.14))
    for ax, (n, title) in zip(axes, NOISES):
        w = wide(noise(po, n), "posterior")
        for p in pids:
            low = f[p, "causal"]["params"]["p_c"] < 0.9; ax.plot(CONFLICTS, w.loc[p], color=St.MODEL_STYLE["causal"]["color"], ls="--" if low else "-", lw=1.5 if low else 1.2, marker="o", ms=3.5, mfc="white" if low else None, alpha=0.75)
        ax.set_ylim(-0.03, 1.05); ax.set_title(title); conflict_axis(ax)
    axes[0].set_ylabel("Posterior probability\nof a common cause"); letters(axes, x=-0.1)
    pc = np.sort([f[p, "causal"]["params"]["p_c"] for p in pids]); hi, lo = pc[pc >= 0.9], pc[pc < 0.9]                         # labels from the fits
    axes[1].legend(handles=[Line2D([], [], color=St.MODEL_STYLE["causal"]["color"], ls=l, marker="o", ms=4, mfc=m, label=a) for a, l, m in
                            ((f"$p_c$ ≥ {hi.min():.2f}", "-", None), ("$p_c$ = " + ", ".join(f"{v:.2f}" for v in lo), "--", "white"))[:1 + bool(len(lo))]], loc="lower center", bbox_to_anchor=(0.6, 0.0), frameon=True, facecolor="white", edgecolor="none", framealpha=1, handlelength=1.6)
    return fig


def individual_fits():
    """Every participant: PSE shift and sigma against conflict, data (bootstrap 95% CI) and models (median and 95% range of
    the fits to 1000 simulated experiments)."""
    t, pr = psychometric("main"), simulated(); fig, axes = plt.subplots(len(pids), 4, figsize=(9.6, 1.3 * len(pids) + 1), sharex=True, gridspec_kw=dict(wspace=0.36, hspace=0.18))
    for r, p in enumerate(pids):
        for c, (q, (n, title)) in enumerate((q, z) for q in ("shift_ms", "sigma") for z in NOISES):
            ax = axes[r, c]; lo, hi = St.SIGMA_LIM if q == "sigma" else St.PSE_LIM; d = noise(t[t.participant == p], n).sort_values("conflict_ms")
            for m in MODELS:
                b = noise(pr[(pr.participant == p) & (pr.model == m)], n).sort_values("conflict_ms"); s = St.MODEL_STYLE[m]
                ax.fill_between(b.conflict_ms, b[q + "_lo"], b[q + "_hi"], color=s["color"], alpha=St.BAND_ALPHA[m], lw=0, zorder=2); ax.plot(b.conflict_ms, b[q], color=s["color"], ls=s["ls"], lw=2, zorder=3)
            k = d[q].between(lo, hi); ax.errorbar(d.conflict_ms[k], d[q][k], yerr=[(d[q] - d[q + "_lo"])[k], (d[q + "_hi"] - d[q])[k]], fmt="o", ms=3.8, color=St.NOISE_COLORS[n], capsize=1.6, lw=1, zorder=5)
            St.clip_marks(ax, d.conflict_ms, d[q], lo, hi, St.NOISE_COLORS[n]); St.fixed_y(ax, q); conflict_axis(ax, r == len(pids) - 1); ax.tick_params(labelsize=plt.rcParams["font.size"] * 0.82)
            if q == "shift_ms": ax.axhline(0, **St.GUIDE); ax.set_yticks([-400, 0, 400]); ax.set_yticklabels(["−400", "0", "400"])
            if r == 0: ax.set_title(("PSE shift (ms)\n" if q == "shift_ms" else "σ\n") + title.lower().replace("low", "Low", 1).replace("high", "High", 1), fontsize=plt.rcParams["font.size"])
        axes[r, 0].set_ylabel(label[p], rotation=0, labelpad=16, va="center")
    fig.legend(handles=model_handles()[:1] + [Line2D([], [], color=s["color"], ls=s["ls"], lw=2.2, label=s["label"]) for s in St.MODEL_STYLE.values()] + [Patch(color="0.5", alpha=0.3, label="95% range")], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.035))
    return fig


def recovery():
    """The saved recovery runs (lapse rates 0-0.1): 50 datasets per generating model, each fitted with the three models."""
    rows = [json.loads(line) for m in MODELS for line in open(D.RESULTS / "recovery_order_cue_bads_lapse10" / f"{m}.jsonl")]
    assert all(r["optimizer"] == "bads" for r in rows) and pd.Series([r["generating"] for r in rows]).value_counts().eq(50).all()
    return rows


def model_recovery():
    """Rows: generating model; columns: model with the lowest AIC; % of the 50 datasets."""
    n = np.zeros((3, 3), int)
    for r in recovery(): n[MODELS.index(r["generating"]), MODELS.index(min(MODELS, key=lambda m: r["fits"][m]["aic"]))] += 1
    print(n.tolist(), np.trace(n)); fig, ax = plt.subplots(figsize=(3.9, 3.1)); ax.imshow(n, cmap="Greys", vmin=0, vmax=50 * 1.15, aspect="auto")
    for (i, j), v in np.ndenumerate(n): ax.text(j, i, f"{100 * v / 50:.0f}%", ha="center", va="center", color="white" if v > 27 else "black")
    names = ["Forced\nfusion", "Causal\ninference", "Cue\nswitching"]; ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("Best-fitting model"); ax.set_ylabel("Generating model"); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    return fig


def parameter_recovery():
    """Generating against recovered value for every parameter, the three models in the same panel; r: correlation per model."""
    from . import order_models_cue as C
    lab = dict(lapse=r"$\lambda$", sigma_a_low=r"$\sigma_{a,l}$", sigma_a_high=r"$\sigma_{a,h}$", sigma_v=r"$\sigma_v$", g_a="$g_a$", b_a="$b_a$", g_v="$g_v$", b_v="$b_v$", p_c="$p_c$", p_switch_low="$p_{v,l}$", p_switch_high="$p_{v,h}$")
    v = pd.DataFrame([dict(m=r["generating"], k=k, t=x, f=r["fits"][r["generating"]]["params"][k]) for r in recovery() for k, x in r["true"].items()]); assert set(v.k) == set(lab)
    fig, axes = plt.subplots(4, 3, figsize=(4.7, 7.6), gridspec_kw=dict(wspace=0.55, hspace=0.9)); last = axes[3, 2]; last.axis("off")
    for ax, (k, name) in zip(axes.flat, lab.items()):
        q = v[v.k == k]; lo, hi = min(q.t.min(), q.f.min()), max(q.t.max(), q.f.max()); pad = 0.06 * (hi - lo); ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], **St.GUIDE); out = []
        for m in MODELS:
            z = q[q.m == m]
            if len(z): s = St.MODEL_STYLE[m]; ax.scatter(z.t, z.f, s=9, marker=s["marker"], color=s["color"], alpha=0.6, linewidths=0, zorder=3); out.append(np.corrcoef(z.t, z.f)[0, 1])
        print(k, np.round(out, 2)); ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal"); ax.set_title(name, pad=14)
        tick = dict(lapse=(0, 0.05, 0.1), sigma_a_low=(0.1, 0.2, 0.3), sigma_a_high=(0.5, 1), sigma_v=(0.5, 1), g_a=(0, 0.5, 1), b_a=(-0.3, 0, 0.3), g_v=(0, 0.5, 1), b_v=(-1, 0), p_c=(0.2, 0.6, 1), p_switch_low=(0, 0.2, 0.4), p_switch_high=(0.2, 0.4, 0.6))[k]
        for s in ("x", "y"): getattr(ax, f"set_{s}ticks")(tick); getattr(ax, f"set_{s}ticklabels")([f"{x:g}".replace("-", "−") for x in tick])
        ax.text(0.5, 1.03, "$r$ = " + ", ".join(f"{x:.2f}".lstrip("0") for x in out), transform=ax.transAxes, ha="center", va="bottom", fontsize=plt.rcParams["font.size"] * 0.72)
    last.legend(handles=[Line2D([], [], color=s["color"], marker=s["marker"], ls="", ms=5, label=s["label"]) for s in St.MODEL_STYLE.values()], loc="center", frameon=False, handletextpad=0.2, borderaxespad=0)
    fig.supxlabel("Generating value", y=0.035, fontsize=plt.rcParams["font.size"]); fig.supylabel("Recovered value", x=0.0, fontsize=plt.rcParams["font.size"])
    return fig


FIGURES = dict(unimodal_scheme=0.66, conflict_scheme=0.66, conflict_psychometric=0.66, conflict_pse=0.66, conflict_order=0.66, optimal_integration=0.66, models_pse_sigma=0.76, model_comparison=0.62,
               switching_probability=0.66, posterior_common=0.66, individual_fits=0.66,
               model_recovery=0.62, parameter_recovery=0.6)          # name: font scale

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or FIGURES:
        plt.rcdefaults(); St.setup(scale=FIGURES[name]); globals()[name]().savefig(out / f"{name}.pdf", bbox_inches="tight"); plt.close("all"); print(name)
