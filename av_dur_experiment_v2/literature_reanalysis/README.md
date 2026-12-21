# Literature reanalysis: is cue switching a competitor outside the duration study?

The three observers of the duration study (forced fusion, causal inference, cue switching) refitted, with the
same recipe, to published multisensory data sets that are openly available. The recipe is the one in
`avdur_analysis/fitting.py`: one joint likelihood of the unisensory and bimodal trials per participant, exact
likelihoods (no simulation), L-BFGS-B from several starts (the first from probit fits of the unisensory data, the
rest Sobol), AIC per participant. Nothing outside this folder was changed; `avdur_analysis` is only imported for
the figure style.

## Results

Best model by AIC per participant among the three duration-study models (notebooks/00_overview.ipynb):

| Data set | Task | n | Causal inference | Cue switching | Fusion |
|---|---|---|---|---|---|
| Acerbi 2018, heading | left/right, conflicts up to ±40 deg | 11 | 11 | 0 | 0 |
| Locke & Landy 2017, rate | 2IFC, no rate conflict | 10 | 1 | 6 | 3 |
| Liu 2026, localization | continuous pointing | 15 | 10 | 5 | 0 |
| Hong 2022, localization (pre-learning) | continuous pointing | 20 | 19 | 1 | 0 |

- Switching beats forced fusion wherever the cues conflict (heading is the exception: 2 of 11), but loses to causal
  inference in three of four data sets. Summed AIC relative to fusion: heading causal -528 / switching +946; Liu
  -8198 / -7613; Hong -9370 / -5345.
- Rate data: all differences are under about 20 AIC; without a conflict the models differ only in audiovisual
  precision. Recovery: switching-generated data were recovered as switching for 9 of 10 participants;
  causal-generated data mostly looked like fusion (6 of 10), so causal inference cannot be identified there.
- Localization, extra variants: task-aware switching (each report uses its own cue, the other cue with
  probability q) is best for 11 of 15 in Liu but 4 of 20 in Hong; causal inference with probability matching is
  best for 3 (Liu) and 6 (Hong). In the response distributions at large disparity, switching predicts a cluster at
  the other cue's location that the data often lack.
- Overall: outside the duration study, switching is a strong alternative to fusion but generally not to causal
  inference; the evidence is task dependent (strongest in Liu's localization data). Few 2AFC/2IFC data sets with
  cue conflicts are public.

## Data sets

| Folder | Study | Task and responses | Participants | Source and licence |
|---|---|---|---|---|
| `acerbi2018` | Acerbi, Dokka, Angelaki & Ma 2018, PLoS Comput Biol | visual-vestibular heading, left/right of straight ahead, 3 visual coherences, disparities up to ±40 deg | 11 | github.com/lacerbi/visvest-causinf (MIT) |
| `locke2017` | Locke & Landy 2017, PLoS ONE, Exp. 1 | audiovisual rate, 2IFC faster/slower than 8 events/s, 4 sessions (no, spatial, temporal, both conflicts); no rate conflict | 10 | archive.nyu.edu/handle/2451/39647 (public domain) |
| `hong2022` | Hong, Badde & Landy 2022, Sci Rep | audiovisual localisation, cued pointing to A or V, 4 x 4 positions, disparities up to ±24 deg (pre-learning sessions only) | 20 | osf.io/amrp7 (article CC-BY) |
| `liu2026` | Liu, Holland, Ma & Acerbi 2026, PLoS Comput Biol | audiovisual localisation, continuous pointing to the A or V stimulus, 3 visual reliabilities | 15 | github.com/LSZ2001/Audiovisual-causal-inference (MIT) |

The raw files are copied unchanged into `data_raw/<folder>/`. Each module's docstring (`litfit/<folder>.py`)
lists the columns used and the cleaning (the authors' own).

Searched but not usable: Li, Hong, Badde & Landy 2025 eLife (ternary temporal-order task, no single-cue trials); Hong, Badde & Landy 2021 (OSF 6mt7x; the bimodal task is a spatial alignment judgment, not a
cue-combination estimate); Körding et al. 2007, Wozny et al. 2010, Hartcher-O'Brien et al. 2014 (duration), Burr et
al. 2009, Badde et al. 2020, Rohe & Noppeney (no public trial data found). Not yet used but available: de Winkel et
al. 2017 heading (in the Acerbi repository), Meijer et al. 2019 (OSF k3fj6, large).

## Models

Same three observers as the duration study, written for each task (details in each module's docstring):

- forced fusion: the reliability-weighted average of the two cues;
- causal inference: model averaging (Körding et al. 2007) with a prior probability of a common cause p_c and a
  Gaussian prior on the stimulus whose width is fixed to the spread of the presented stimuli (as the duration study
  fixes its prior to the test range); the cue reported under separate causes is the task-relevant one;
- cue switching: on each trial (each interval in a 2IFC trial) the observer answers from one cue only, the visual
  one with probability p_vis, one p_vis per visual reliability level.

Every model shares the unisensory parameters (noise per cue and reliability level, additive biases, a lapse rate);
causal inference adds p_c, switching adds the p_vis values. Robustness variants: causal inference with a free prior
width (`causal_sp`), switching with p_vis fixed to the optimal visual weight (`switching_rel`, heading), and
task-aware switching for localisation (`switching_task`: each report uses its own cue, except with probability q),
and causal inference with probability matching (`causal_pm`) or model selection (`causal_sel`) for localisation.

Model recovery (`litfit/recovery.py`; run for the rate data only, the heading run was stopped): for each participant one synthetic data set from the fitted
switching model and one from the fitted causal-inference model, same trials, all three models refitted.

## Layout and how to rerun

```
litfit/            engine.py (fitting, caching), observers.py (likelihoods), one module per data set,
                   report.py (tables, ΔAIC bars), figures.py (all tables and figures), recovery.py
data_raw/          downloaded data, unchanged
results/<set>/     fits/*.json (one per participant x model, with every start), fit_log.txt,
                   model_table.csv, figures/*.png, recovery/ (synthetic-data fits)
notebooks/         00_overview, one per data set (read the cached fits; no refitting)
scripts/           run_queue.sh (main fits), run_recovery.sh, make_notebooks.py
```

From `literature_reanalysis/` with the mathmod environment:

```bash
OMP_NUM_THREADS=1 NWORK=6 python -m litfit.acerbi2018 fusion switching causal causal_sp switching_rel
OMP_NUM_THREADS=1 NWORK=6 python -m litfit.locke2017 fusion switching causal
OMP_NUM_THREADS=1 NWORK=6 python -m litfit.liu2026 fusion switching switching_task causal causal_pm causal_sel
OMP_NUM_THREADS=1 NWORK=6 python -m litfit.hong2022 fusion switching switching_task causal causal_pm causal_sel
python -m litfit.figures
python scripts/make_notebooks.py
```

Fits are cached: a rerun only refits when the data, model or settings change. The causal-inference fits are the slow
ones (about 1 h per heading participant, 8 starts).

## Limitations

- Sensory noise is constant over the stimulus range in every model. Acerbi et al. and Liu et al. found noise grows
  with eccentricity; that would change all three models, not only one, but could change their ranking.
- No order effects (the duration study's order models are not carried over).
- Causal inference uses a Gaussian prior of fixed width; the free-width variant is reported for the heading data.
- AIC only; no cross-validation or Bayesian model evidence.
