"""All-in-one overview sheets (17 Dec 2026, in the style of the ensemble-conflicting-priors sheets): the saved
figure PNGs pasted onto one image per topic, numbered panels with a short label, each row scaled so it fills the
sheet width. For a quick look (phone, meetings), not for a paper: the panels are resized bitmaps.

    python -m avdur_analysis.overview              # every sheet -> results/figures/overview/<sheet>.png (+ .jpg)
    python -m avdur_analysis.overview data models   # only these

Captions, notation and formulas: docs/all_in_one/all_in_one_overview.tex (latexmk -pdf there); the panel numbers
of each sheet are the ones its captions use. Sheets read whatever is in results/figures/ now, so run the notebooks
(or the figure functions) first.

SHEETS: name -> (title, rows). A row is a list of (path relative to results/figures, label); the panels of a row
are scaled to one height so the row fills the sheet width (at most MAX_ROW_HEIGHT, so a lone tall panel does not
fill a page). A path can instead be a list of (path, sub-label) pairs, stacked into one column. A missing file
is skipped and reported.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from . import data as D

FIG_ROOT = D.RESULTS / "figures"
OUT_DIR = FIG_ROOT / "overview"
O, R, M, C = "order_models/", "raw/", "models/", "recovery/"
SHEETS = {
    "sheet1_data": (
        "Data: single-cue and bimodal psychometric functions, model-free summaries",
        [[(R + "fig1_unimodal_all.png", "Single-cue psychometric functions"),
          (R + "fig2_bimodal_all.png", "Bimodal psychometric functions, nine conflicts")],
         [(R + "fig1_unimodal_group_weber.png", "Single cues, group"),
          (M + "fig8_weight_summary.png", "Visual weight and bimodal precision")]]),
    "sheet2_order": (
        "Presentation order: data and the order terms of the models",
        [[(R + "fig5_order_unimodal_group.png", "Single cues, group, by order"),
          (R + "fig5_order_bimodal_group.png", "Main experiment, group, by order")],
         [(O + "fig_fit_summary_cue.png", "Order terms of the fits")],
         [(O + "fig_unimodal_order_effects.png", "Single-cue order effects: data and models")]]),
    "sheet3_comparison": (
        "Model comparison and recovery (order models, contraction of each cue)",
        [[(O + "fig_aic_heatmap_cue.png", "ΔAIC against forced fusion"),
          (O + "fig_pxp_cue.png", "Group level: protected exceedance probability"),
          (C + "fig_model_recovery_aic_order_cue_bads.png", "Model recovery")],
         [(C + "fig_parameter_recovery_order_cue_bads.png", "Parameter recovery")]]),
    "sheet4_vs_data": (
        "Models against the data: PSE and σ by conflict (1000 simulated experiments per model)",
        [[(O + "fig_conflict_all_cue.png", "Orders pooled: PSE shift and σ"),
          (O + "fig_predictions_shift_ms_all_cue.png", "PSE shift by order")]]),
    "sheet5_sigma_order": (
        "Models against the data: σ by order",
        [[(O + "fig_predictions_sigma_all_cue.png", "σ by order")]]),
    "sheet6_bimodal_noise": (
        "Bimodal sensory noise: shared, one factor, or one factor per sense; joint and two-step fits",
        [[(O + "fig_bimodal_noise.png", "Joint fits (A–E) and two-step fits, σ from the single-cue blocks (F–I)")]]),
}

SHEET_WIDTH, MARGIN, GAP, LABEL_HEIGHT, HEADER = 4800, 60, 50, 70, 160
MAX_ROW_HEIGHT = 4600


def _font(size):
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)


def _load(source, missing):
    """One PNG, or a list of (path, sub-label) stacked into one column; None if nothing exists."""
    from PIL import Image, ImageDraw
    if isinstance(source, str):
        if not (FIG_ROOT / source).exists():
            missing.append(source)
            return None
        return Image.open(FIG_ROOT / source).convert("RGB")
    parts = []
    for path, label in source:
        if (FIG_ROOT / path).exists():
            parts.append((Image.open(FIG_ROOT / path).convert("RGB"), label))
        else:
            missing.append(path)
    if not parts:
        return None
    width = max(im.width for im, _ in parts)
    parts = [(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS), lab) for im, lab in parts]
    font = _font(110)
    label_h = int(110 * 1.6)
    column = Image.new("RGB", (width, sum(im.height + label_h for im, _ in parts)), "white")
    draw, y = ImageDraw.Draw(column), 0
    for im, lab in parts:
        draw.text((0, y), lab, font=font, fill=(60, 60, 60))
        column.paste(im, (0, y + label_h))
        y += im.height + label_h
    return column


def build_sheet(title, rows, missing=None):
    """The sheet as a PIL image: title and build stamp, then the rows with numbered panel labels (regular weight,
    no bold)."""
    from PIL import Image, ImageDraw
    missing = [] if missing is None else missing
    font, num_font, title_font = _font(46), _font(56), _font(72)
    inner = SHEET_WIDTH - 2 * MARGIN
    laid = []
    for row in rows:
        ims = [(im, lab) for im, lab in ((_load(p, missing), lab) for p, lab in row) if im is not None]
        if not ims:
            continue
        aspect = sum(im.width / im.height for im, _ in ims)
        h = min(MAX_ROW_HEIGHT, int((inner - GAP * (len(ims) - 1)) / aspect))
        laid.append(([(im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS), lab)
                      for im, lab in ims], h))
    total = HEADER + sum(h + LABEL_HEIGHT + GAP for _, h in laid) + MARGIN
    sheet = Image.new("RGB", (SHEET_WIDTH, total), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((MARGIN, 40), title, font=title_font, fill="black")
    stamp = f"built {date.today().isoformat()} from results/figures"
    draw.text((SHEET_WIDTH - MARGIN - draw.textlength(stamp, font=font), 60), stamp, font=font, fill=(120, 120, 120))
    y, n = HEADER, 0
    for ims, h in laid:
        width = sum(im.width for im, _ in ims) + GAP * (len(ims) - 1)
        x = MARGIN + (inner - width) // 2                  # a row narrower than the sheet is centred
        for im, lab in ims:
            n += 1
            draw.text((x, y), str(n), font=num_font, fill="black")
            draw.text((x + 70, y + 8), lab, font=font, fill=(60, 60, 60))
            sheet.paste(im, (x, y + LABEL_HEIGHT))
            x += im.width + GAP
        y += h + LABEL_HEIGHT + GAP
    return sheet


def make(names=None, verbose=True):
    """Write results/figures/overview/<sheet>.png and a .jpg copy (for the LaTeX overview) for every sheet (or
    `names`). Returns {sheet: path}."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names or SHEETS:
        title, rows = SHEETS[name]
        missing = []
        sheet = build_sheet(title, rows, missing)
        if verbose and missing:
            print(f"[overview] {name}: missing {', '.join(missing)}")
        path = OUT_DIR / f"{name}.png"
        sheet.save(path)
        sheet.save(path.with_suffix(".jpg"), quality=88)
        out[name] = path
        if verbose:
            print(f"[overview] {path.relative_to(D.RESULTS.parent)} ({sheet.width} x {sheet.height})")
    return out


if __name__ == "__main__":
    make(sys.argv[1:] or None)
