"""Observer models for binary-choice cue-combination tasks, written so P(response) is exact or a smooth quadrature
(no Monte Carlo), as in avdur_analysis/models.py.

Notation: x is the task-relevant cue (the one the observer is asked to report, e.g. vestibular heading or
auditory location), y the other cue. Measurements m_x ~ N(s_x, sigma_x), m_y ~ N(s_y, sigma_y). Unless a dataset
module says otherwise, the stimulus prior is Gaussian N(mu_p, sigma_p) (Koerding et al. 2007).

Single-interval categorisation ("is it right of / larger than the criterion c?"):
    fusion     est = reliability-weighted average (prior included): respond 1 if est > c.
               With mu_p = c the prior does not change the sign, so P = Phi((w_x s_x + w_y s_y - c) / sigma_c).
    switching  on each trial the observer uses cue y with probability p_y, else cue x:
               P = (1 - p_y) Phi((s_x - c) / sigma_x) + p_y Phi((s_y - c) / sigma_y)   (prior again irrelevant)
    causal     model averaging: est = pi * est_C1 + (1 - pi) * est_x, pi = P(C = 1 | m_x, m_y) with prior p_c.
               For fixed m_y, est increases with m_x (checked numerically in check_monotone), so
               P(est > c) = E_{m_y}[1 - Phi((h(c; m_y) - s_x) / sigma_x)], h the inverse of est in m_x,
               with Gauss-Hermite nodes over m_y and linear interpolation on an m_x grid.
    lapse      P = lapse / 2 + (1 - lapse) P  (applied by the dataset module).
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, ndtr

SQRT2 = np.sqrt(2.0)
N_GH = 32
_x, _w = np.polynomial.hermite.hermgauss(N_GH)
GH_X, GH_W = SQRT2 * _x, _w / np.sqrt(np.pi)


def opt_weight(sx, sy):
    """Weight of cue x in the reliability-weighted average, and the fused sigma."""
    wx = sy ** 2 / (sx ** 2 + sy ** 2)
    return wx, sx * sy / np.sqrt(sx ** 2 + sy ** 2)


# ── causal-inference estimate (Koerding et al. 2007, Gaussian prior) ─────────

def post_common(mx, my, sx, sy, pc, mu_p, sp):
    vx, vy, vp = sx ** 2, sy ** 2, sp ** 2
    d1 = vx * vy + vx * vp + vy * vp
    log_l1 = (-0.5 * ((mx - my) ** 2 * vp + (mx - mu_p) ** 2 * vy + (my - mu_p) ** 2 * vx) / d1
              - 0.5 * np.log(d1) - np.log(2 * np.pi))
    log_l2 = (-0.5 * (mx - mu_p) ** 2 / (vx + vp) - 0.5 * (my - mu_p) ** 2 / (vy + vp)
              - 0.5 * np.log((vx + vp) * (vy + vp)) - np.log(2 * np.pi))
    pc = np.clip(pc, 1e-12, 1 - 1e-12)
    return expit(np.log(pc) - np.log1p(-pc) + log_l1 - log_l2)


def est_causal(mx, my, sx, sy, pc, mu_p, sp):
    """Model-averaging estimate of the task-relevant source s_x."""
    ix, iy, ip = 1 / sx ** 2, 1 / sy ** 2, 1 / sp ** 2
    e1 = (mx * ix + my * iy + mu_p * ip) / (ix + iy + ip)
    e2 = (mx * ix + mu_p * ip) / (ix + ip)
    pi = post_common(mx, my, sx, sy, pc, mu_p, sp)
    return pi * e1 + (1 - pi) * e2


def _interp_rows(target, ys, xs):
    """For each row of ys (increasing along the last axis), the x where ys = target (linear interpolation,
    clamped at the ends). ys: (R, G); xs: (G,); target: scalar or (R,)."""
    target = np.broadcast_to(np.asarray(target, float), ys.shape[:1])
    idx = np.sum(ys < target[:, None], axis=1)
    idx = np.clip(idx, 1, ys.shape[1] - 1)
    r = np.arange(ys.shape[0])
    y0, y1 = ys[r, idx - 1], ys[r, idx]
    x0, x1 = xs[idx - 1], xs[idx]
    t = np.clip((target - y0) / np.where(y1 > y0, y1 - y0, 1.0), 0.0, 1.0)
    return x0 + t * (x1 - x0)


def p_cat_causal(sx_stim, sy_stim, sx, sy, pc, c=0.0, mu_p=0.0, sp=30.0, half_range=None, n_grid=801):
    """P(est > c) for arrays of stimuli (s_x, s_y) at one (sigma_x, sigma_y)."""
    sx_stim, sy_stim = np.broadcast_arrays(np.asarray(sx_stim, float), np.asarray(sy_stim, float))
    shape = sx_stim.shape
    a, b = sx_stim.ravel(), sy_stim.ravel()
    lim = half_range or (np.max(np.abs(np.r_[a, b, c])) + 8 * max(sx, sy) + 5)
    grid = np.linspace(-lim, lim, n_grid)
    my = (b[:, None] + sy * GH_X[None, :]).ravel()                      # (N*K,)
    est = est_causal(grid[None, :], my[:, None], sx, sy, pc, mu_p, sp)   # (N*K, G)
    est = np.maximum.accumulate(est, axis=1)
    h = _interp_rows(c, est, grid).reshape(len(a), N_GH)
    p = np.sum(GH_W[None, :] * (1 - ndtr((h - a[:, None]) / sx)), axis=1)
    return p.reshape(shape)


def p_cat_fusion(sx_stim, sy_stim, sx, sy, c=0.0):
    wx, sc = opt_weight(sx, sy)
    return ndtr((wx * np.asarray(sx_stim) + (1 - wx) * np.asarray(sy_stim) - c) / sc)


def p_cat_switching(sx_stim, sy_stim, sx, sy, p_y, c=0.0):
    return (1 - p_y) * ndtr((np.asarray(sx_stim) - c) / sx) + p_y * ndtr((np.asarray(sy_stim) - c) / sy)


def p_cat_unimodal(s, sigma, c=0.0):
    return ndtr((np.asarray(s) - c) / sigma)


def check_monotone(sx=4.0, sy=1.0, pc=0.5, sp=30.0, n=2001):
    """Largest decrease of est along m_x for a range of fixed m_y (should be ~0)."""
    g = np.linspace(-80, 80, n)
    worst = 0.0
    for my in np.linspace(-40, 40, 41):
        e = est_causal(g, my, sx, sy, pc, 0.0, sp)
        worst = min(worst, float(np.min(np.diff(e))))
    return worst


def simulate_cat(model, sx_stim, sy_stim, sx, sy, extra, c=0.0, mu_p=0.0, sp=30.0, n=200_000, rng=None):
    """Monte Carlo P(respond 1) for one stimulus (no lapse): for checking the exact versions."""
    rng = rng or np.random.default_rng(0)
    mx, my = rng.normal(sx_stim, sx, n), rng.normal(sy_stim, sy, n)
    if model == "fusion":
        wx, _ = opt_weight(sx, sy)
        e = wx * mx + (1 - wx) * my
    elif model == "switching":
        e = np.where(rng.random(n) < extra, my, mx)
    else:
        e = est_causal(mx, my, sx, sy, extra, mu_p, sp)
    return float(np.mean(e > c))


# ── two-interval discrimination (2IFC) ───────────────────────────────────────
# Each interval i gives (m_x, m_y); the observer answers "comparison > standard" on its estimates of the
# task-relevant quantity. Gaussian prior N(mu_p, sigma_p) on each interval's source (sigma_p = inf: flat).
#   fusion     P = Phi((F_C - F_S) / (sqrt 2 sigma_c)), F = w_x s_x + w_y s_y (the prior shrinks both alike).
#   switching  each interval independently uses cue y with probability p_y; est = a m + (1 - a) mu_p with
#              a = sigma_p^2 / (sigma^2 + sigma_p^2) for the cue used; four exact Phi terms.
#   causal     P = integral of (1 - F_C) dF_S, F the CDF of an interval's model-averaging estimate, built by
#              inverting est in m_x for Gauss-Hermite nodes of m_y (as avdur_analysis.models.CausalNoiseLevel).

def _shrink(s, sp):
    return 1.0 if not np.isfinite(sp) else sp ** 2 / (s ** 2 + sp ** 2)


def p2_fusion(xc, yc, xs, ys, sx, sy):
    wx, sc = opt_weight(sx, sy)
    fc = wx * np.asarray(xc) + (1 - wx) * np.asarray(yc)
    fs = wx * np.asarray(xs) + (1 - wx) * np.asarray(ys)
    return ndtr((fc - fs) / (SQRT2 * sc))


def p2_switching(xc, yc, xs, ys, sx, sy, p_y, mu_p=0.0, sp=np.inf):
    ax, ay = _shrink(sx, sp), _shrink(sy, sp)
    mp = 0.0 if not np.isfinite(sp) else mu_p

    def pair(mc, sc_, ac, ms, ss, as_):       # P(est_C > est_S) for comparison cue (mean, sd, a), standard cue
        num = ac * np.asarray(mc) + (1 - ac) * mp - as_ * np.asarray(ms) - (1 - as_) * mp
        return ndtr(num / np.sqrt((ac * sc_) ** 2 + (as_ * ss) ** 2))
    q = 1 - p_y
    return (q * q * pair(xc, sx, ax, xs, sx, ax) + p_y * p_y * pair(yc, sy, ay, ys, sy, ay)
            + q * p_y * pair(xc, sx, ax, ys, sy, ay) + p_y * q * pair(yc, sy, ay, xs, sx, ax))


class Causal2IFC:
    """P(est_C > est_S) under causal inference (model averaging) at fixed (sigma_x, sigma_y, p_c, prior)."""

    def __init__(self, sx, sy, pc, mu_p, sp, lim, n_grid=601, n_e=1200):
        self.sx, self.sy, self.pc, self.mu_p, self.sp = sx, sy, pc, mu_p, sp
        self.grid = np.linspace(-lim - 6 * sx, lim + 6 * sx, n_grid)
        self.e = np.linspace(-lim - 2 * sx, lim + 2 * sx, n_e)

    def cdf(self, mux, muy):
        my = muy + self.sy * GH_X
        est = est_causal(self.grid[None, :], my[:, None], self.sx, self.sy, self.pc, self.mu_p, self.sp)
        est = np.maximum.accumulate(est, axis=1)
        h = np.stack([np.interp(self.e, row, self.grid, left=-np.inf, right=np.inf) for row in est])
        f = GH_W @ ndtr((h - mux) / self.sx)
        f[-1] = 1.0
        return f

    def p(self, xc, yc, xs, ys):
        """Arrays of equal length; CDFs are built once per unique interval."""
        cache = {}

        def F(a, b):
            k = (round(float(a), 9), round(float(b), 9))
            if k not in cache:
                cache[k] = self.cdf(*k)
            return cache[k]
        out = []
        for a, b, c, d in zip(np.ravel(xc), np.ravel(yc), np.ravel(xs), np.ravel(ys)):
            fc, fs = F(a, b), F(c, d)
            surv = 1 - 0.5 * (fc[1:] + fc[:-1])
            out.append(float(np.sum(surv * np.diff(fs)) + (1 - fc[0]) * fs[0]))
        return np.array(out)


def simulate_2ifc(model, xc, yc, xs, ys, sx, sy, extra, mu_p=0.0, sp=30.0, n=400_000, rng=None):
    rng = rng or np.random.default_rng(0)

    def est(mx, my):
        if model == "fusion":
            wx, _ = opt_weight(sx, sy)
            return wx * mx + (1 - wx) * my
        if model == "switching":
            use_y = rng.random(n) < extra
            return np.where(use_y, _shrink(sy, sp) * my + (1 - _shrink(sy, sp)) * mu_p,
                            _shrink(sx, sp) * mx + (1 - _shrink(sx, sp)) * mu_p)
        return est_causal(mx, my, sx, sy, extra, mu_p, sp)
    ec = est(rng.normal(xc, sx, n), rng.normal(yc, sy, n))
    es = est(rng.normal(xs, sx, n), rng.normal(ys, sy, n))
    return float(np.mean(ec > es))
