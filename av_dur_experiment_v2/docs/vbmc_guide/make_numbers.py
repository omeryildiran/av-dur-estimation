"""Write numbers.tex for the VBMC guide from the saved VBMC and ML fits (run from av_dur_experiment_v2:
python docs/vbmc_guide/make_numbers.py HH)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avdur_analysis import vbmc_fits as V  # noqa: E402

pid = sys.argv[1] if len(sys.argv) > 1 else "HH"
out = []
cmd = lambda name, val: out.append(f"\\newcommand{{\\{name}}}{{{val}}}")
cmd("pid", pid)
t = V.compare(pid)
recs = {m: V.load(pid, m) for m in ("fusion", "causal")}
letters = {"fusion": "Fus", "causal": "Cau"}
for m, r in recs.items():
    L = letters[m]
    cmd(f"elbo{L}", f"{r['elbo']:.1f}")
    cmd(f"elboSd{L}", f"{r['elbo_sd']:.2f}")
    cmd(f"loglik{L}", f"{-r['ml_nll']:.1f}")
    cmd(f"aic{L}", f"{r['ml_aic']:.1f}")
    cmd(f"bic{L}", f"{r['ml_bic']:.1f}")
    cmd(f"nEval{L}", f"{r['n_eval']}")
    cmd(f"sec{L}", f"{r['seconds']:.0f}")
    cmd(f"stable{L}", "yes" if r["success"] else "no")
    cmd(f"logPrior{L}", f"{r['log_prior']:.2f}")
    for n, s in r["posterior"].items():
        key = {"lapse": "Lapse", "sigma_a_low": "SaLow", "sigma_a_high": "SaHigh", "sigma_v": "Sv", "p_c": "Pc"}[n]
        for stat in ("median", "lo", "hi", "ml"):
            cmd(f"{key}{L}{stat.capitalize()}", f"{s[stat]:.3f}")
c, f = recs["causal"], recs["fusion"]
dle = c["elbo"] - f["elbo"]
cmd("dLogEv", f"{dle:.2f}")
cmd("dLogEvSd", f"{np.hypot(c['elbo_sd'], f['elbo_sd']):.2f}")
cmd("bayesFactor", f"{np.exp(dle):.2f}")
cmd("dAic", f"{c['ml_aic'] - f['ml_aic']:.1f}")
cmd("dBic", f"{c['ml_bic'] - f['ml_bic']:.1f}")
cmd("dLoglik", f"{f['ml_nll'] - c['ml_nll']:.2f}")
pc = c["samples"][:, c["names"].index("p_c")]
cmd("pcAboveNine", f"{100 * np.mean(pc > 0.9):.0f}")
cmd("pcBelowHalf", f"{100 * np.mean(pc < 0.5):.0f}")
q = 1 - pc
cmd("qMedian", f"{np.median(q):.1e}")
cmd("qLo", f"{np.percentile(q, 2.5):.1e}")
cmd("qHi", f"{np.percentile(q, 97.5):.1e}")
# second prior on p_c: log10(1 - p_c) ~ Uniform(-6, 0)
g = V.load(pid, "causal_pclog")
if g is not None:
    cmd("elboCauLog", f"{g['elbo']:.1f}")
    cmd("elboSdCauLog", f"{g['elbo_sd']:.2f}")
    cmd("dLogEvLog", f"{g['elbo'] - f['elbo']:+.2f}")
    cmd("bayesFactorLog", f"{np.exp(g['elbo'] - f['elbo']):.1f}")
    ql = 1 - g["samples"][:, g["names"].index("p_c")]
    cmd("qLogMedian", f"{np.median(ql):.1e}")
    cmd("qLogLo", f"{np.percentile(ql, 2.5):.1e}")
    cmd("qLogHi", f"{np.percentile(ql, 97.5):.1e}")
    cmd("nEvalCauLog", f"{g['n_eval']}")
# second seed
for m, L in (("fusion", "Fus"), ("causal", "Cau")):
    r1 = V.load(pid, f"{m}_seed1")
    if r1 is not None:
        cmd(f"elbo{L}SeedOne", f"{r1['elbo']:.2f}")
        cmd(f"elbo{L}SeedZero", f"{recs[m]['elbo']:.2f}")
Path(__file__).with_name("numbers.tex").write_text("% written by make_numbers.py\n" + "\n".join(out) + "\n")
print("\n".join(out))
