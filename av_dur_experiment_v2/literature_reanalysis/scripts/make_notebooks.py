"""Writes the analysis notebooks in notebooks/. They only read the cached fits (results/<dataset>/fits) and redraw
tables and figures; the fits themselves are run with  python -m litfit.<dataset>  (see README.md).
Usage (from literature_reanalysis/): python scripts/make_notebooks.py"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # literature_reanalysis/ (the litfit package)
import pandas as pd
from IPython.display import Image, display
from litfit import figures as F, report as R
pd.set_option("display.width", 160)"""


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


def write(name, cells):
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              nbformat=4, nbformat_minor=5)
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:02d}"
    (NB / name).write_text(json.dumps(nb, indent=1))


def dataset_nb(name, mod, title, intro, figs, notes):
    cells = [md(f"# {title}\n\n{intro}"), code(SETUP),
             md("## Model comparison per participant\n\nAIC of each model minus forced fusion (negative = better than "
                "fusion), the best model and its margin over the runner-up. A difference above 4 is treated as clear."),
             code(f"t = F.RUN['{name}']()        # also redraws the figures below\nt.round(1)"),
             code("t.best.value_counts()"),
             code(f"from litfit import {mod} as M\ndf = R.load_fits('{name}')\n"
                  "df.pivot_table(index='unit', columns='model', values='near')   # starts that reached the best fit")]
    for f, caption in figs:
        cells += [md(caption), code(f"display(Image('../results/{name}/figures/{f}'))")]
    if name == "locke2017":            # heading recovery was stopped (not needed: causal wins by 50-350 AIC)
        cells += [md("## Model recovery\n\nOne synthetic data set per participant from the fitted switching model and one "
                     "from the fitted causal-inference model (same trials), all three models refitted (4 starts). Rows of "
                     "the count table: generating model; columns: the model with the lowest AIC."),
                  code(f"from litfit import recovery as Rc\ns, conf = Rc.confusion('{name}')\nconf"),
                  code("s.assign(switching_minus_causal=s.switching - s.causal).round(1)")]
    cells.append(md("## Notes\n\n" + notes))
    write(f"{name}.ipynb", cells)


def main():
    NB.mkdir(exist_ok=True)
    write("00_overview.ipynb", [
        md("""# Cue switching against fusion and causal inference in published datasets

The three observers of the duration study (forced fusion, causal inference, cue switching) refitted to published
multisensory datasets with the same recipe: joint binomial (or continuous) likelihood of unisensory and bimodal
trials, exact likelihoods, multi-start L-BFGS-B, AIC per participant. See README.md for sources and model details,
and the per-dataset notebooks for figures."""),
        code(SETUP),
        md("""## Summary across datasets

`best_*`: participants for whom that model has the lowest AIC among the three. `switch_beats_fusion` etc.: head-to-head
counts with a margin above 4 AIC. `sum_d_*`: AIC summed over participants, relative to fusion (negative = better)."""),
        code("F.summary().T"),
    ])
    dataset_nb("acerbi2018", "acerbi2018", "Visual-vestibular heading (Acerbi, Dokka, Angelaki & Ma 2018)",
               "Left/right heading judgments of self-motion with optic flow at three coherences, disparities up to "
               "±40 deg; 11 participants. Binary responses, single interval: the closest design to a 2AFC "
               "cue-combination task with large conflicts.",
               [("delta_aic_main.png", "## ΔAIC from the best model (three main models)"),
                ("delta_aic_all.png", "## With the robustness variants (free prior width; switching at the optimal weight)"),
                ("pse_by_disparity.png", "## PSE of the mean heading against disparity\n\nDots: probit fit to the data in each "
                 "cell; lines: the same fit to each model's predicted proportions. Grey dashed line: vestibular cue only.")],
               "- Noise is constant over heading in all models (Acerbi et al. found it grows with eccentricity).\n"
               "- The causal-inference fits reach their best value from fewer starts (1-8 of 8) than fusion and switching "
               "(7-8 of 8); better optima could only improve causal inference further.")
    dataset_nb("locke2017", "locke2017", "Audiovisual rate (Locke & Landy 2017, Experiment 1)",
               "2IFC rate discrimination (faster or slower than 8 events/s) with visual, auditory and audiovisual "
               "trials; four sessions with no, spatial, temporal or both conflicts; 10 participants. The auditory and "
               "visual rates were always equal, so these data test precision (is AV better than the best single cue?) "
               "rather than weights. Fits are per session; the tables sum AIC over the four sessions.",
               [("delta_aic_main.png", "## ΔAIC from the best model, summed over sessions"),
                ("sigma_by_session.png", "## Psychometric sigma per session\n\nSymbols: probit fits to the auditory, visual and "
                 "audiovisual data; lines: each model's audiovisual sigma.")],
               "- Without a rate conflict, switching and fusion differ only in audiovisual precision: switching predicts "
               "AV no better than a mixture of the single cues, fusion predicts better than either.\n"
               "- Causal inference assumes the auditory rate is reported when the causes are separate.")
    dataset_nb("liu2026", "liu2026", "Audiovisual localization (Liu, Holland, Ma & Acerbi 2026)",
               "Continuous pointing to the auditory or visual stimulus, three visual reliabilities, 15 participants. "
               "Continuous responses carry much more information per trial than binary ones.",
               [("delta_aic_main.png", "## ΔAIC from the best model (three main models)"),
                ("delta_aic_all.png", "## With task-aware switching (the reported cue's own estimate, sometimes the other cue's)"),
                ("capture_large_disparity.png", "## Response distributions at large disparity\n\n0 = the reported cue's location, 1 = the other cue's."),
                ("bias_by_disparity.png", "## Localization bias against disparity\n\nMean response minus the reported "
                 "stimulus's location, binned by disparity; dots data, lines models.")],
               "- Noise is constant over location in all models (Liu et al. show it grows with eccentricity).\n"
               "- The duration-study switching model (one percept for both reports) cannot follow the report instruction; "
               "`switching_task` lets each report use its own cue most of the time.")

    dataset_nb("hong2022", "hong2022", "Audiovisual localization (Hong, Badde & Landy 2022), pre-learning",
               "Cued pointing to the sound or the flash, 4 x 4 positions (disparities up to ±24 deg), one visual "
               "reliability; 20 participants with files (the paper excluded 3).",
               [("delta_aic_main.png", "## ΔAIC from the best model (three main models)"),
                ("delta_aic_all.png", "## With probability matching and task-aware switching"),
                ("capture_large_disparity.png", "## Response distributions at large disparity")],
               "- The sound's position is its matched visual position times rho_a (no offset).\n"
               "- Model-selection fits stopped at a time limit for 13 participants (empty in the table).")

if __name__ == "__main__":
    main()
