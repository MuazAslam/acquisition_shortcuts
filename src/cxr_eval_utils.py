"""
cxr_eval_utils.py
=================
Reusable functions for the chest X-ray "acquisition shortcut" evaluation.

Everything the notebook `cxr_evaluation.ipynb` needs for loading, validating,
scoring, probing and bootstrapping the 27 trained models lives here, so the
notebook itself stays readable. No numbers are hard-coded: every quantity is
derived from the files on disk.

Thesis under test: *Detectable is not the same as used.* We measure reliance
on the acquisition site directly (the reliance gap and an output-level source
AUC) and contrast it with detectability (a feature probe).
"""

from __future__ import annotations

import os
import re
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold

# ---------------------------------------------------------------------------
# Constants shared across the notebook
# ---------------------------------------------------------------------------

RUN_RE = re.compile(r"^(0\.[579])_(none|hm|clahe)_([0-2])$")

CONDS = ["none", "hm", "clahe"]
RHOS = [0.5, 0.7, 0.9]
SEEDS = [0, 1, 2]

# Fixed order for the four test groups (source letter + true label).
GROUPS = ["A-TB", "B-Normal", "A-Normal", "B-TB"]

# Colour-blind-safe, one colour per condition.
COND_COLORS = {"none": "#4d4d4d", "hm": "#1f77b4", "clahe": "#d55e00"}
COND_MARKERS = {"none": "o", "hm": "s", "clahe": "^"}
COND_LABELS = {"none": "none", "hm": "HM", "clahe": "CLAHE"}
RHO_COLORS = {0.5: "#2c7fb8", 0.7: "#7fcdbb", 0.9: "#c51b8a"}

EPS = 1e-6


# ---------------------------------------------------------------------------
# Discovery and loading
# ---------------------------------------------------------------------------

def discover_runs(roots: dict) -> pd.DataFrame:
    """Find the 9 run folders under each condition root.

    `roots` maps condition name -> directory. Returns a tidy frame with
    columns cond, rho, seed, path. Asserts exactly 9 runs per condition.
    """
    rows = []
    for cond, root in roots.items():
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Root for condition '{cond}' not found: {root}")
        found = []
        for name in sorted(os.listdir(root)):
            m = RUN_RE.match(name)
            if not m:
                continue
            r_rho, r_cond, r_seed = m.group(1), m.group(2), m.group(3)
            if r_cond != cond:
                raise AssertionError(
                    f"Run folder '{name}' in root '{root}' names condition "
                    f"'{r_cond}', expected '{cond}'."
                )
            path = os.path.join(root, name)
            found.append(name)
            rows.append(
                dict(cond=cond, rho=float(r_rho), seed=int(r_seed), path=path)
            )
        assert len(found) == 9, (
            f"Expected 9 run folders for condition '{cond}' in {root}, "
            f"found {len(found)}: {found}"
        )
    df = pd.DataFrame(rows).sort_values(["cond", "rho", "seed"]).reset_index(drop=True)
    assert len(df) == 27, f"Expected 27 runs total, found {len(df)}."
    return df


def _label_from_id(image_id: str) -> int:
    """TB (1) / Normal (0) from the image id, independent of the split column."""
    if image_id.startswith("A"):
        # Shenzhen: A_CHNCXR_0268_0 -> suffix _1 = TB, _0 = Normal
        return int(image_id.endswith("_1"))
    else:
        # Sakha: B_tb... = TB, B_h... = Normal (healthy)
        return int(image_id.startswith("B_tb"))


def load_run(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Load one run's preds.csv + features.npy and derive labels.

    Adds columns: source (A=1,B=0), y (TB=1), group. Validates shapes and the
    label rules, then returns (df, features) with df rows aligned to feature
    rows.
    """
    preds_fp = os.path.join(path, "preds.csv")
    feat_fp = os.path.join(path, "features.npy")
    assert os.path.isfile(preds_fp), f"Missing preds.csv in {path}"
    assert os.path.isfile(feat_fp), f"Missing features.npy in {path}"

    df = pd.read_csv(preds_fp)
    assert list(df.columns) == ["image_id", "split", "prob"], (
        f"Unexpected columns in {preds_fp}: {list(df.columns)}"
    )
    assert len(df) == 200, f"Expected 200 rows in {preds_fp}, got {len(df)}"
    assert set(df["split"]) == {"test_aligned", "test_reversed"}, (
        f"Unexpected split values in {preds_fp}: {set(df['split'])}"
    )

    feats = np.load(feat_fp)
    assert feats.shape == (200, 2048), (
        f"Expected features (200, 2048) in {feat_fp}, got {feats.shape}"
    )
    feats = feats.astype(np.float32, copy=False)

    df = df.copy()
    df["source"] = df["image_id"].str.startswith("A").astype(int)
    df["y"] = np.where(df["split"] == "test_aligned", df["source"], 1 - df["source"])

    # Cross-check derived y against the id-encoded label.
    y_id = df["image_id"].map(_label_from_id).astype(int)
    mismatch = int((df["y"].values != y_id.values).sum())
    assert mismatch == 0, (
        f"{mismatch} label mismatch(es) between split-derived y and image-id "
        f"rule in {preds_fp}."
    )

    # group = source letter + label
    src_letter = np.where(df["source"].values == 1, "A", "B")
    lab = np.where(df["y"].values == 1, "TB", "Normal")
    df["group"] = [f"{s}-{l}" for s, l in zip(src_letter, lab)]

    return df, feats


def validate_consistency(runs: pd.DataFrame) -> list:
    """Assert all 27 runs share the same image_id order and group counts.

    Returns the common image_id order (list). Raises with a helpful message on
    any mismatch.
    """
    ref_ids = None
    for _, row in runs.iterrows():
        df, _ = load_run(row["path"])
        ids = list(df["image_id"])
        tag = f"{row['rho']}_{row['cond']}_{row['seed']}"
        if ref_ids is None:
            ref_ids = ids
        else:
            if ids != ref_ids:
                if set(ids) == set(ref_ids):
                    raise AssertionError(
                        f"Run {tag} has the same image set but a different "
                        f"row order than the reference. Sort both to a common "
                        f"order before use."
                    )
                raise AssertionError(
                    f"Run {tag} has a different image_id set than the reference."
                )
        # group counts: 50 each
        counts = df["group"].value_counts().to_dict()
        for g in GROUPS:
            assert counts.get(g, 0) == 50, (
                f"Run {tag}: group '{g}' has {counts.get(g, 0)} images, expected 50."
            )
    return ref_ids


# ---------------------------------------------------------------------------
# Fast AUC (tie-aware, used in bootstrap) and logit
# ---------------------------------------------------------------------------

def auc_pair(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """AUC = P(pos > neg) + 0.5 P(pos == neg), for two 1-D score arrays."""
    pos = np.asarray(pos_scores)
    neg = np.asarray(neg_scores)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def auc_pair_vec(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Vectorised AUC over B bootstrap iterations.

    pos: (B, n1), neg: (B, n0). Returns (B,) AUCs with 0.5 credit for ties.
    """
    gt = (pos[:, :, None] > neg[:, None, :]).sum(axis=(1, 2))
    eq = (pos[:, :, None] == neg[:, None, :]).sum(axis=(1, 2))
    return (gt + 0.5 * eq) / (pos.shape[1] * neg.shape[1])


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def youden_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold on `prob` that maximises Youden's J (sens + spec - 1)."""
    y = np.asarray(y)
    prob = np.asarray(prob)
    # candidate thresholds: just above each unique prob value
    order = np.argsort(-prob)
    ys = y[order]
    P = ys.sum()
    N = len(ys) - P
    if P == 0 or N == 0:
        return 0.5
    tp = np.cumsum(ys)          # predicting positive for the top-k scores
    fp = np.cumsum(1 - ys)
    tpr = tp / P
    fpr = fp / N
    j = tpr - fpr
    k = int(np.argmax(j))
    # threshold placed between score[k] and the next lower score
    ps = prob[order]
    thr = ps[k] - 1e-12
    return float(thr)


# ---------------------------------------------------------------------------
# Detection probe
# ---------------------------------------------------------------------------

def _probe_pipeline():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def detection_probe(X: np.ndarray, source: np.ndarray, n_perm: int = 10):
    """5-fold stratified-CV probe predicting source (A=1) from features.

    Returns dict with probe_auc, probe_dprime, probe_shuffled.

    The shuffled control permutes the source labels and re-runs the probe; its
    AUC should sit at chance (0.5). A single permutation has a large null SD
    (~0.04 at n=200), so a lone draw lands anywhere in ~0.45-0.63 purely by
    chance and its mean need not be 0.5. We therefore average the control over
    `n_perm` permutations (seeds 0..n_perm-1, so seed 0 is included), which
    shrinks that variance and gives a clean per-run estimate of the chance
    level. Set n_perm=1 to recover the single-permutation (seed-0) control.
    """
    source = np.asarray(source).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = cross_val_predict(
        _probe_pipeline(), X, source, cv=cv, method="decision_function"
    )
    auc = roc_auc_score(source, scores)

    sa = scores[source == 1]
    sb = scores[source == 0]
    denom = np.sqrt(0.5 * (sa.var(ddof=0) + sb.var(ddof=0)))
    dprime = (sa.mean() - sb.mean()) / denom if denom > 0 else np.nan

    sh = []
    for p in range(n_perm):
        rng = np.random.default_rng(p)
        perm = rng.permutation(source)
        cv_s = StratifiedKFold(5, shuffle=True, random_state=0)
        sc_sh = cross_val_predict(
            _probe_pipeline(), X, perm, cv=cv_s, method="decision_function"
        )
        sh.append(roc_auc_score(perm, sc_sh))
    auc_sh = float(np.mean(sh))

    return dict(probe_auc=auc, probe_dprime=dprime, probe_shuffled=auc_sh)


def probe_within_class(X: np.ndarray, source: np.ndarray, y: np.ndarray, cls: int):
    """Probe AUC fit & scored only within one true class (cls in {0,1})."""
    mask = np.asarray(y) == cls
    Xc = X[mask]
    sc = np.asarray(source)[mask].astype(int)
    if len(np.unique(sc)) < 2:
        return np.nan
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    s = cross_val_predict(
        _probe_pipeline(), Xc, sc, cv=cv, method="decision_function"
    )
    return roc_auc_score(sc, s)


# ---------------------------------------------------------------------------
# Per-run metrics
# ---------------------------------------------------------------------------

def per_run_metrics(df: pd.DataFrame, X: np.ndarray) -> dict:
    """Compute every per-run metric for one run (see brief Section 4)."""
    out = {}

    aligned = df[df["split"] == "test_aligned"]
    reversed_ = df[df["split"] == "test_reversed"]

    aucA = roc_auc_score(aligned["y"], aligned["prob"])
    aucR = roc_auc_score(reversed_["y"], reversed_["prob"])
    out["auc_aligned"] = aucA
    out["auc_reversed"] = aucR
    out["gap"] = aucA - aucR
    out["auc_overall"] = roc_auc_score(df["y"], df["prob"])

    # Youden threshold fit on the aligned (in-distribution) split.
    thr = youden_threshold(aligned["y"].values, aligned["prob"].values)
    out["youden_thr"] = thr

    # Per-group behaviour
    group_acc_youden = {}
    for g in GROUPS:
        sub = df[df["group"] == g]
        prob = sub["prob"].values
        yv = sub["y"].values
        out[f"meanp_{g}"] = float(prob.mean())
        pred05 = (prob >= 0.5).astype(int)
        predy = (prob >= thr).astype(int)
        out[f"acc05_{g}"] = float((pred05 == yv).mean())
        acc_y = float((predy == yv).mean())
        out[f"accY_{g}"] = acc_y
        group_acc_youden[g] = acc_y

    # Derived clinical quantities (Youden threshold).
    out["sens_BTB"] = group_acc_youden["B-TB"]        # TB from "Normal" hospital
    out["spec_ANormal"] = group_acc_youden["A-Normal"]  # healthy from "TB" hospital
    out["sens_ATB"] = group_acc_youden["A-TB"]
    out["spec_BNormal"] = group_acc_youden["B-Normal"]
    out["worst_group_acc"] = float(min(group_acc_youden.values()))

    # Output-level source use: within each true class, AUC(source, logit).
    logit = to_logit(df["prob"].values)
    src = df["source"].values
    yv = df["y"].values
    per_class = []
    for cls in (0, 1):
        m = yv == cls
        per_class.append(roc_auc_score(src[m], logit[m]))
    out["out_src_auc_Normal"] = per_class[0]
    out["out_src_auc_TB"] = per_class[1]
    out["out_src_auc"] = float(np.mean(per_class))

    # Detection probe (+ d', shuffled control, within-class).
    probe = detection_probe(X, src)
    out.update(probe)
    out["probe_within_TB"] = probe_within_class(X, src, yv, cls=1)
    out["probe_within_Normal"] = probe_within_class(X, src, yv, cls=0)

    return out


def build_metrics_table(runs: pd.DataFrame, progress=True) -> pd.DataFrame:
    """Compute the tidy 27-row metrics frame R."""
    rows = []
    n = len(runs)
    for i, (_, row) in enumerate(runs.iterrows(), 1):
        df, X = load_run(row["path"])
        m = per_run_metrics(df, X)
        m.update(cond=row["cond"], rho=row["rho"], seed=row["seed"])
        rows.append(m)
        if progress:
            print(f"  metrics {i:2d}/{n}  {row['rho']}_{row['cond']}_{row['seed']}"
                  f"  gap={m['gap']:+.3f}  probe={m['probe_auc']:.3f}")
    R = pd.DataFrame(rows)
    front = ["cond", "rho", "seed"]
    R = R[front + [c for c in R.columns if c not in front]]
    return R.sort_values(["cond", "rho", "seed"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bootstrap (paired over the shared test set, stratified by the 4 groups)
# ---------------------------------------------------------------------------

def _group_prob_arrays(runs: pd.DataFrame):
    """For each run, probs arranged as {group: array(50)} in member order.

    Returns dict keyed by (cond, rho, seed) -> {group: probs(50,)}.
    All runs share the image order, so the member order is consistent.
    """
    store = {}
    for _, row in runs.iterrows():
        df, _ = load_run(row["path"])
        d = {}
        for g in GROUPS:
            d[g] = df.loc[df["group"] == g, "prob"].values.astype(float)
            assert len(d[g]) == 50
        store[(row["cond"], row["rho"], row["seed"])] = d
    return store


def _hash_runs(runs: pd.DataFrame, B: int, seed: int) -> str:
    key = f"B={B};seed={seed};" + ";".join(
        f"{r.cond}_{r.rho}_{r.seed}:{r.path}" for r in runs.itertuples()
    )
    return hashlib.md5(key.encode()).hexdigest()[:12]


def run_bootstrap(runs: pd.DataFrame, B: int = 2000, seed: int = 0,
                  cache_dir: str | None = None, progress=True) -> dict:
    """Paired bootstrap over test images, stratified by the 4 groups.

    In each of B iterations the same resampled indices (50 with replacement per
    group) are applied to every run; per-run gap/aucA/aucR are computed, then
    averaged over the 3 seeds per condition x rho. Returns a dict of (B,) arrays
    keyed by metric and condition/rho, cached to `cache_dir`.
    """
    cache_fp = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_fp = os.path.join(cache_dir, f"bootstrap_{_hash_runs(runs, B, seed)}.npz")
        if os.path.isfile(cache_fp):
            if progress:
                print(f"  loading cached bootstrap: {os.path.basename(cache_fp)}")
            dat = np.load(cache_fp, allow_pickle=True)
            return {k: dat[k] for k in dat.files}

    store = _group_prob_arrays(runs)

    # Shared resample indices (same across runs), per group.
    rng = np.random.default_rng(seed)
    idx = {g: rng.integers(0, 50, size=(B, 50)) for g in GROUPS}

    # Per-run resampled probs and bootstrap aucA/aucR.
    keys = sorted(store.keys())
    aucA = {}
    aucR = {}
    for k in keys:
        d = store[k]
        pA_TB = d["A-TB"][idx["A-TB"]]          # (B,50)
        pB_N = d["B-Normal"][idx["B-Normal"]]
        pA_N = d["A-Normal"][idx["A-Normal"]]
        pB_TB = d["B-TB"][idx["B-TB"]]
        # aligned: TB=A-TB (pos), Normal=B-Normal (neg)
        aucA[k] = auc_pair_vec(pA_TB, pB_N)
        # reversed: TB=B-TB (pos), Normal=A-Normal (neg)
        aucR[k] = auc_pair_vec(pB_TB, pA_N)
    if progress:
        print(f"  bootstrap {B}/{B} iterations computed (vectorised)")

    # Aggregate to condition x rho by averaging over seeds.
    gap_cr, aucA_cr, aucR_cr = {}, {}, {}
    for cond in CONDS:
        for rho in RHOS:
            seeds = [(cond, rho, s) for s in SEEDS if (cond, rho, s) in store]
            gA = np.mean([aucA[k] for k in seeds], axis=0)
            gR = np.mean([aucR[k] for k in seeds], axis=0)
            aucA_cr[(cond, rho)] = gA
            aucR_cr[(cond, rho)] = gR
            gap_cr[(cond, rho)] = gA - gR

    result = {}
    for cond in CONDS:
        for rho in RHOS:
            result[f"gap|{cond}|{rho}"] = gap_cr[(cond, rho)]
            result[f"aucA|{cond}|{rho}"] = aucA_cr[(cond, rho)]
            result[f"aucR|{cond}|{rho}"] = aucR_cr[(cond, rho)]
        # dose-response: gap increase rho 0.5 -> 0.9
        result[f"gapinc|{cond}"] = gap_cr[(cond, 0.9)] - gap_cr[(cond, 0.5)]
    # correction effect vs none, per rho
    for rho in RHOS:
        result[f"ceff_hm|{rho}"] = gap_cr[("hm", rho)] - gap_cr[("none", rho)]
        result[f"ceff_clahe|{rho}"] = gap_cr[("clahe", rho)] - gap_cr[("none", rho)]

    if cache_fp:
        np.savez(cache_fp, **result)
        if progress:
            print(f"  cached bootstrap -> {os.path.basename(cache_fp)}")
    return result


def ci(arr: np.ndarray, lo=2.5, hi=97.5) -> tuple[float, float]:
    """Percentile confidence interval."""
    a = np.asarray(arr)
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


# ---------------------------------------------------------------------------
# Sub-batch robustness (needs audit CSVs)
# ---------------------------------------------------------------------------

def load_audit(audit_dir: str):
    """Load and concatenate audit_sakha.csv + audit_shenzhen.csv if present."""
    if not audit_dir or not os.path.isdir(audit_dir):
        return None
    parts = []
    for fn in ("audit_sakha.csv", "audit_shenzhen.csv"):
        fp = os.path.join(audit_dir, fn)
        if os.path.isfile(fp):
            parts.append(pd.read_csv(fp))
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def subbatch_ids(audit: pd.DataFrame) -> set:
    """Sakha sub-batch image ids: site B and (bit_depth==8 or p1/(2^bd-1) > 0.4)."""
    a = audit.copy()
    a["p1n"] = a["p1"] / (2 ** a["bit_depth"] - 1)
    mask = (a["site"].astype(str).str.upper().str.startswith("B")) & (
        (a["bit_depth"] == 8) | (a["p1n"] > 0.4)
    )
    return set(a.loc[mask, "image_id"])


def gap_nosub(df: pd.DataFrame, sub_ids: set) -> float:
    """Reliance gap after removing sub-batch images from the test set."""
    keep = df[~df["image_id"].isin(sub_ids)]
    a = keep[keep["split"] == "test_aligned"]
    r = keep[keep["split"] == "test_reversed"]
    if a["y"].nunique() < 2 or r["y"].nunique() < 2:
        return np.nan
    return roc_auc_score(a["y"], a["prob"]) - roc_auc_score(r["y"], r["prob"])


def brightness_auc(audit: pd.DataFrame, site_prefix: str, restrict_ids=None,
                   drop_excluded: bool = True):
    """AUC of TB vs Normal using mean/(2^bit_depth-1) as the score, within a site.

    Returns (auc, n). `drop_excluded` toggles removal of rows with exclude==True.
    The returned AUC is AUC(TB=1, brightness); it is below 0.5 when TB is the
    darker class. The *separation* that the earlier analysis quoted is
    max(auc, 1-auc).
    """
    a = audit.copy()
    a = a[a["site"].astype(str).str.upper().str.startswith(site_prefix.upper())]
    if restrict_ids is not None:
        a = a[a["image_id"].isin(restrict_ids)]
    if drop_excluded and "exclude" in a.columns:
        a = a[~a["exclude"].fillna(False).astype(bool)]
    score = a["mean"] / (2 ** a["bit_depth"] - 1)
    y = a["label"]
    # normalise label to TB=1
    if y.dtype == object:
        y = y.astype(str).str.lower().str.contains("tb|tuberc|positive").astype(int)
    if len(np.unique(y)) < 2:
        return np.nan, len(a)
    return roc_auc_score(y, score), len(a)
