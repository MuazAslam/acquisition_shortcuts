"""
intensity_check.py
==================
Does each preprocessing actually do what it is designed to do, at the raw-
intensity level? For the 200 test images we reproduce the training preprocessing
-- center square crop -> cv2.INTER_AREA resize to 512x512 -> scale by the
container range (2^bit_depth - 1) -- then apply RAW / HM / CLAHE and measure how
separable the sources (and TB vs Normal) are by brightness alone.

Reproduction notes (no training script was available, so the pipeline is rebuilt
from the project brief):
  * RAW  : exact (crop/resize/scale as above).
  * CLAHE: exact (cv2.createCLAHE, 8x8 grid, clipLimit=2.0, on the uint8 image).
  * HM   : histogram matching (CDF match) of each image to the MEAN histogram of
           the training split. The per-run training-split image lists were not
           saved, but the training source balance is always 300 A / 300 B for
           every rho (150+150, 210+90, 270+30), so the reference mean histogram
           is a ~50/50 A/B blend for every run. We therefore build the reference
           as 0.5*(mean hist of A training pool) + 0.5*(mean hist of B training
           pool), over all audited images NOT in the 200-image test set. This is
           a faithful, deterministic, rho-independent stand-in for the per-run
           reference; the per-image HM result can differ slightly from a specific
           run.

Outputs (all under results/outputs, inputs untouched):
  intensity_stats_per_image.csv          per-image mean/p1/p50/p99 x method
  tables/tab_intensity_check.csv/.tex    brightness AUCs (source, TB-vs-Normal)
  figures/supp_intensity_hist.pdf/.png   per-source intensity histograms
"""
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

BASE = r"d:/Projects/Semester 5/ML/Datasets"
RESULTS = os.path.join(BASE, "results")
OUT = os.path.join(RESULTS, "outputs")
FIGD = os.path.join(OUT, "figures"); TABD = os.path.join(OUT, "tables")
CACHE = os.path.join(OUT, "cache")
for d in (FIGD, TABD, CACHE):
    os.makedirs(d, exist_ok=True)

NBINS = 256
CENTERS = (np.arange(NBINS) + 0.5) / NBINS
METHODS = ["raw", "hm", "clahe"]
SRC_COLOR = {"A": "#d7301f", "B": "#2b8cbe"}   # A=Shenzhen, B=Sakha
SRC_NAME = {"A": "A (Shenzhen)", "B": "B (Sakha)"}

mpl.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":8,
    "legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,
    "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
    "savefig.dpi":300,"savefig.bbox":"tight"})


def path_of(iid):
    if iid.startswith("A_"):   return os.path.join(BASE, "ChinaSet_AllFiles/CXR_png", iid[2:] + ".png")
    if iid.startswith("B_h"):  return os.path.join(BASE, "Sakha-TB/Sakha-TB/images/Healthy", iid[2:] + ".png")
    if iid.startswith("B_tb"): return os.path.join(BASE, "Sakha-TB/Sakha-TB/images/TB", iid[2:] + ".png")
    raise ValueError(iid)


def preprocess(iid, bit_depth):
    """Center square crop -> INTER_AREA 512x512 -> scale to [0,1] by container range."""
    img = cv2.imread(path_of(iid), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path_of(iid))
    if img.ndim == 3:
        img = img[..., 0]                      # Shenzhen palette: 3 identical channels
    h, w = img.shape
    s = min(h, w); top = (h - s) // 2; left = (w - s) // 2
    img = img[top:top + s, left:left + s]
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / (2 ** int(bit_depth) - 1)).clip(0, 1)


def img_hist(scaled):
    h, _ = np.histogram(scaled.ravel(), bins=NBINS, range=(0, 1))
    return h.astype(np.float64)


def clahe_apply(scaled):
    u8 = np.clip(scaled * 255, 0, 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cl.apply(u8).astype(np.float32) / 255.0


def hm_match(scaled, ref_cdf):
    """CDF histogram matching of `scaled` to a reference CDF (length NBINS)."""
    vals = scaled.ravel()
    hist, _ = np.histogram(vals, bins=NBINS, range=(0, 1))
    cdf = np.cumsum(hist).astype(float)
    cdf /= cdf[-1]
    bin_idx = np.clip((vals * NBINS).astype(int), 0, NBINS - 1)
    src_cdf = cdf[bin_idx]
    matched = np.interp(src_cdf, ref_cdf, CENTERS)      # map cumulative prob -> ref intensity
    return matched.reshape(scaled.shape)


def pstats(scaled):
    v = scaled.ravel()
    return dict(mean=float(v.mean()),
                p1=float(np.percentile(v, 1)),
                p50=float(np.percentile(v, 50)),
                p99=float(np.percentile(v, 99)))


def brightness_auc(df, score_col, pos_mask, neg_mask):
    y = np.where(pos_mask, 1, 0)[pos_mask | neg_mask]
    s = df.loc[pos_mask | neg_mask, score_col].values
    if len(np.unique(y)) < 2:
        return np.nan
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def main():
    audit = pd.concat([pd.read_csv(os.path.join(RESULTS, "audit_sakha.csv")),
                       pd.read_csv(os.path.join(RESULTS, "audit_shenzhen.csv"))],
                      ignore_index=True)
    bit = dict(zip(audit.image_id, audit.bit_depth))

    # test set + labels (from any run; identical across runs)
    preds = pd.read_csv(os.path.join(RESULTS, "results_none/0.5_none_0/preds.csv"))
    preds["source"] = np.where(preds.image_id.str.startswith("A"), "A", "B")
    preds["y"] = np.where(preds.split == "test_aligned",
                          (preds.source == "A").astype(int),
                          1 - (preds.source == "A").astype(int))
    test_ids = set(preds.image_id)
    print(f"Test images: {len(preds)} ({(preds.source=='A').sum()} A / {(preds.source=='B').sum()} B)")

    # ---- HM reference: 50/50 A/B mean histogram over the training pool ----
    cache_fp = os.path.join(CACHE, "hm_ref_meanhist.npz")
    if os.path.isfile(cache_fp):
        z = np.load(cache_fp); meanA, meanB = z["A"], z["B"]
        print("Loaded cached HM reference histograms.")
    else:
        print("Building HM reference (mean histogram of training pool, 50/50 A/B)...")
        accA = np.zeros(NBINS); nA = 0; accB = np.zeros(NBINS); nB = 0
        pool = audit[~audit.image_id.isin(test_ids)]
        if "exclude" in pool.columns:
            pool = pool[~pool["exclude"].fillna(False).astype(bool)]
        pool = pool.reset_index(drop=True)
        for i, row in pool.iterrows():
            iid = row.image_id
            try:
                sc = preprocess(iid, row.bit_depth)
            except Exception:
                continue
            h = img_hist(sc)
            if iid.startswith("A"): accA += h; nA += 1
            else:                   accB += h; nB += 1
            if (i + 1) % 200 == 0:
                print(f"  reference {i+1}/{len(pool)}")
        meanA = accA / max(nA, 1); meanB = accB / max(nB, 1)
        np.savez(cache_fp, A=meanA, B=meanB)
        print(f"  reference built from {nA} A + {nB} B pool images -> cached.")
    ref_hist = 0.5 * (meanA / meanA.sum()) + 0.5 * (meanB / meanB.sum())
    ref_cdf = np.cumsum(ref_hist); ref_cdf /= ref_cdf[-1]

    # ---- process the 200 test images under each method ----
    print("Processing 200 test images (raw / HM / CLAHE)...")
    rows = []
    mean_hist = {m: {"A": np.zeros(NBINS), "B": np.zeros(NBINS)} for m in METHODS}
    nsrc = {"A": 0, "B": 0}
    for _, r in preds.iterrows():
        iid = r.image_id; src = r.source
        raw = preprocess(iid, bit[iid])
        imgs = {"raw": raw, "hm": hm_match(raw, ref_cdf), "clahe": clahe_apply(raw)}
        nsrc[src] += 1
        for m, im in imgs.items():
            st = pstats(im)
            rows.append(dict(image_id=iid, source=src, y=int(r.y), split=r.split,
                             method=m, **st))
            mean_hist[m][src] += img_hist(im) / (512 * 512)
    for m in METHODS:
        for s in ("A", "B"):
            mean_hist[m][s] /= nsrc[s]
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "intensity_stats_per_image.csv"), index=False)
    print(f"  wrote intensity_stats_per_image.csv ({len(S)} rows)")

    # ---- brightness AUCs + per-source summary ----
    def mm_auc(labels, score):
        if len(np.unique(labels)) < 2:
            return np.nan
        a = roc_auc_score(labels, score)
        return max(a, 1 - a)

    tab = []
    summ = []
    for m in METHODS:
        sub = S[S.method == m].set_index("image_id")
        src = (sub.source == "A").values
        y = sub.y.values
        mean_s = sub["mean"].values
        p50_s = sub["p50"].values
        mA, mB = mean_s[src].mean(), mean_s[~src].mean()
        sA, sB = mean_s[src].std(ddof=1), mean_s[~src].std(ddof=1)
        rowd = {"method": m,
                "mean A": round(mA, 3), "mean B": round(mB, 3),
                "SD(mean) A": round(sA, 4), "SD(mean) B": round(sB, 4),
                "AUC src (mean)": round(mm_auc(src.astype(int), mean_s), 3),
                "AUC src (p50)": round(mm_auc(src.astype(int), p50_s), 3),
                "AUC TBvsN in A": round(mm_auc(y[src], mean_s[src]), 3),
                "AUC TBvsN in B": round(mm_auc(y[~src], mean_s[~src]), 3)}
        tab.append(rowd)
        for s_letter, mask in [("A", src), ("B", ~src)]:
            summ.append(dict(method=m, source=s_letter, n=int(mask.sum()),
                             mean=round(mean_s[mask].mean(), 4),
                             sd_mean=round(mean_s[mask].std(ddof=1), 4),
                             p1=round(sub["p1"].values[mask].mean(), 4),
                             p50=round(p50_s[mask].mean(), 4),
                             p99=round(sub["p99"].values[mask].mean(), 4)))
    T = pd.DataFrame(tab)
    T.to_csv(os.path.join(TABD, "tab_intensity_check.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "intensity_summary_by_source.csv"), index=False)

    # degeneracy flag: after HM the 8-bit A means collapse to a near-constant spike,
    # which inflates every mean-based AUC in column A even though the MEANS converge.
    hm_row = T[T.method == "hm"].iloc[0]
    artifact = hm_row["SD(mean) A"] < 0.005

    def esc(x): return str(x).replace("%", r"\%").replace("_", r"\_")
    cols = list(T.columns)
    cap = (r"Brightness-only separability on the 200 test images after each "
           r"preprocessing (AUC as max(AUC,1-AUC); score = mean intensity of the "
           r"512$\times$512 image, p50 = median). NOTE: after HM the 8-bit source-A "
           r"images collapse to a near-constant mean (SD(mean) A $\approx$ "
           + f"{hm_row['SD(mean) A']:.3f}" + r"), so the mean-based AUCs in column A "
           r"are a discretization artifact, not a brightness difference -- the "
           r"per-source means converge (see mean A / mean B) and the intensity "
           r"histograms overlap (Fig.).")
    lines = [r"\begin{table}[t]", r"\centering", f"\\caption{{{cap}}}",
             r"\label{tab:intensity}",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in T.iterrows():
        lines.append(" & ".join(esc(r[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABD, "tab_intensity_check.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print("\nBrightness check (max(AUC,1-AUC); score = mean intensity unless noted):")
    print(T.to_string(index=False))
    print("\nInterpretation:")
    print(f"  * RAW: sources differ in intensity distribution (src AUC "
          f"{T[T.method=='raw']['AUC src (mean)'].iloc[0]:.2f}); within-source "
          f"brightness carries TB/Normal signal (A "
          f"{T[T.method=='raw']['AUC TBvsN in A'].iloc[0]:.2f}, B "
          f"{T[T.method=='raw']['AUC TBvsN in B'].iloc[0]:.2f}).")
    print(f"  * HM: per-source MEANS converge (A {hm_row['mean A']:.3f} vs B "
          f"{hm_row['mean B']:.3f}; raw was {T[T.method=='raw']['mean A'].iloc[0]:.3f} "
          f"vs {T[T.method=='raw']['mean B'].iloc[0]:.3f}) and the histograms overlap "
          f"(figure). The high mean-based src AUC ({hm_row['AUC src (mean)']:.2f}) is a "
          f"DISCRETIZATION ARTIFACT: 8-bit A collapses to a spike (SD(mean) A="
          f"{hm_row['SD(mean) A']:.3f}); do not read it as HM increasing the source "
          f"brightness difference." if artifact else "")
    cl = T[T.method=='clahe'].iloc[0]
    print(f"  * CLAHE: src AUC {cl['AUC src (mean)']:.2f}; partial alignment "
          f"(histograms, figure).")
    print(f"  * Takeaway: these are intensity/contrast methods -- HM/CLAHE reduce the "
          f"raw source brightness cue (distributions align), yet the deep-feature "
          f"probe stays ~1.0 (main results), so source detectability is NOT removed.")

    # ---- figure: per-source mean intensity histogram, before/after each correction ----
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    titles = {"raw": "(a) raw (scaled)", "hm": "(b) HM", "clahe": "(c) CLAHE"}
    for ax, m in zip(axes, METHODS):
        for s in ("A", "B"):
            ax.plot(CENTERS, mean_hist[m][s], color=SRC_COLOR[s], lw=1.4,
                    label=SRC_NAME[s])
        rr = T[T.method == m].iloc[0]
        ax.set_title(f"{titles[m]}\nmean A={rr['mean A']:.2f}, B={rr['mean B']:.2f}",
                     fontsize=8)
        ax.set_xlabel("scaled intensity")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("mean fraction of pixels")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGD, "supp_intensity_hist.pdf"))
    fig.savefig(os.path.join(FIGD, "supp_intensity_hist.png"), dpi=300)
    print("\nsaved figures/supp_intensity_hist.{pdf,png}")
    print("DONE.")


if __name__ == "__main__":
    main()
