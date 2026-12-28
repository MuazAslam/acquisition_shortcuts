# Data

The raw image datasets are **not** stored in this repository (~12.4 GB total,
far above GitHub's limits). Download them and place them here as shown below.

## Sources

| Site | Label | Dataset | Size | Contents |
|------|-------|---------|------|----------|
| Shenzhen (China) | source **A** | NLM ChinaSet (`ChinaSet_AllFiles`) | ~3.6 GB | 663 PA chest X-rays (`CXR_png/`) + clinical readings |
| Sakha | source **B** | Sakha-TB | ~8.8 GB | Healthy + TB chest X-rays (`images/Healthy`, `images/TB`) |

- **NLM ChinaSet (Shenzhen):** U.S. National Library of Medicine Tuberculosis
  Chest X-ray set — <https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html>
- **Sakha-TB:** the Sakha tuberculosis chest X-ray collection used for source B.

## Expected layout

Place the two dataset folders directly under `data/`:

```
data/
├── ChinaSet_AllFiles/
│   ├── CXR_png/                 # 663 *.png  (e.g. CHNCXR_0001_0.png)
│   ├── ClinicalReadings/
│   └── NLM-ChinaCXRSet-ReadMe.docx
└── Sakha-TB/
    └── Sakha-TB/
        ├── images/
        │   ├── Healthy/         # h*.png
        │   └── TB/              # tb*.png
        └── descriptions.txt
```

## Note on how the pipeline actually ran

The Stage 1–3 notebooks in `../notebooks/` were executed on **Kaggle**, where
the data was mounted read-only under `/kaggle/input/...` and the frozen,
preprocessed split was published as the Kaggle dataset
`muazaslam/acq-shortcut-stage1-frozen`. The local copies described above are the
original source images those Kaggle datasets were built from. Re-running the
notebooks locally therefore requires editing the `INPUT_ROOT` / path config cells
to point at this `data/` folder.
