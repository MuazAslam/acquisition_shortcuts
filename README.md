# Acquisition shortcuts in chest X-ray TB classification

**UET Lahore — Semester-5 research project.**

Deep models for tuberculosis (TB) detection from chest X-rays can learn to read
the **acquisition site** (which hospital/scanner produced the image) instead of
the disease. This project plants a controlled **hospital shortcut** into the
training data and asks a sharper question than prior work:

> **Detectable ≠ used.** A model's features can reveal the source hospital
> (*detectable*, measured by a probe) without the model actually *using* that
> source for its diagnosis (*reliance*, measured by the reliance gap). We also
> test whether three standard intensity corrections remove the reliance.

- **Detection (probe):** AUC of a logistic probe predicting source A vs B from
  the frozen 2048-d features.
- **Reliance gap:** `AUC(test_aligned) − AUC(test_reversed)` — how much the model
  leans on the planted site↔label pairing. ~0 means the site is not used; large
  means it is.

## Headline results

*(Full numbers: [`outputs/key_findings.md`](outputs/key_findings.md); figures and
LaTeX tables in [`outputs/`](outputs/).)*

1. **The shortcut is real and dose-dependent** — reliance gap rises from ≈0 at
   ρ=0.5 to **+0.845** at ρ=0.9 (no correction).
2. **Detectable but not used** — at ρ=0.5 the probe is near-perfect (AUC 1.000)
   yet the gap is ≈0. Detectability is *not* evidence of reliance.
3. **Detection does not track reliance** — probe AUC stays ≥0.994 at every ρ
   while the gap ranges 0→0.85.
4. **None of the three corrections remove reliance** — gap increase (ρ 0.5→0.9):
   none +0.848, HM +0.793, CLAHE +0.808 (all decisively > 0).
5. **Intensity check** — HM/CLAHE *do* align raw pixel intensities (source
   brightness AUC drops; distributions overlap), yet the feature probe stays
   ≈1.0: they remove the obvious intensity cue, not the site detectability.

## Pipeline

```
Stage 1   audit + preprocess + split      notebooks/01_stage1_audit_preprocess_split.ipynb
Stage 3   train 27 ResNet-50 models       notebooks/02..04  (none / HM / CLAHE × 3 ρ × 3 seeds)
Stage 4   evaluation → figures & tables   notebooks/05_stage4_evaluation.ipynb  (uses src/)
```

- **Design:** 3 corrections (`none`, `hm`, `clahe`) × 3 shortcut strengths
  (ρ ∈ {0.5, 0.7, 0.9}) × 3 seeds = **27 runs**. Each run exports frozen
  `features.npy` (2048-d) + `preds.csv` for the test images.
- Stages 1–3 ran on **Kaggle**; Stage 4 and the intensity check run locally from
  this repo (see [`requirements.txt`](requirements.txt)).

## Repository layout

```
cxr-acquisition-shortcuts/
├── README.md
├── requirements.txt            # pinned eval/analysis environment
├── notebooks/                  # pipeline, in order (run outputs preserved)
│   ├── 01_stage1_audit_preprocess_split.ipynb
│   ├── 02_stage3_train_none.ipynb
│   ├── 03_stage3_train_histogram_matching.ipynb
│   ├── 04_stage3_train_clahe.ipynb          # (!) saved without cell outputs — see note
│   └── 05_stage4_evaluation.ipynb
├── src/
│   ├── cxr_eval_utils.py        # metrics, probe, bootstrap, table builders
│   └── intensity_check.py       # raw-intensity sanity check for HM/CLAHE
├── model_runs/                  # the 27 runs' frozen outputs (features.npy + preds.csv)
│   ├── none/   0.5_none_0 … 0.9_none_2
│   ├── hm/     0.5_hm_0   … 0.9_hm_2
│   └── clahe/  0.5_clahe_0 … 0.9_clahe_2
├── audit/                       # audit_shenzhen.csv, audit_sakha.csv, metadata.csv
├── outputs/                     # generated results
│   ├── figures/                 # *.pdf + 300-dpi *.png
│   ├── tables/                  # *.csv + *.tex
│   ├── key_findings.md
│   ├── per_run_metrics.csv, seed_summary.csv, intensity_*.csv
│   └── README.md
└── data/                        # raw images NOT committed — see data/README.md
```

## Reproducing Stage 4 (evaluation)

```bash
pip install -r requirements.txt          # keep numpy 1.26.x; opencv tries to bump it
```

Then run `notebooks/05_stage4_evaluation.ipynb`. The notebook's config cell points
at the original Kaggle-style folder names; in this repo the runs live under
`model_runs/`, so set:

```python
ROOTS = {"none": "model_runs/none", "hm": "model_runs/hm", "clahe": "model_runs/clahe"}
```

The intensity check is standalone: `python src/intensity_check.py` (needs the raw
images in `data/`; it writes to `outputs/`).

## Notes

- **`04_stage3_train_clahe.ipynb` has no saved cell outputs** — the CLAHE training
  notebook was committed from Kaggle without its run outputs (the other two
  training notebooks kept theirs). Re-save it from Kaggle with outputs if you want
  parity. Nothing was stripped here; this reflects the original file.
- Raw datasets (~12.4 GB) are intentionally excluded from version control; see
  [`data/README.md`](data/README.md) for how to obtain and place them.
