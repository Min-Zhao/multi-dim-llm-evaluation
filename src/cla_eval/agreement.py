"""Agreement functions extracted from the final cluster-bootstrap notebook cell."""
import numpy as np
import pandas as pd
from irrCAC.raw import CAC
from sklearn.metrics import cohen_kappa_score
from pingouin import intraclass_corr
GWET = SKLEARN = PINGOUIN = True
N_BOOT = 1000
BOOT_SEED = 2026
BINARY_CUTOFF = 4
LIKERT_CATS = [1, 2, 3, 4, 5]

def boot_ci_clustered(x, y, func, cluster_ids,
                      n_boot=N_BOOT, alpha=0.05, random_state=BOOT_SEED):
    """
    Cluster (question-level) nonparametric bootstrap 95% CI.

    On each iteration:
      1. Resample the set of unique cluster IDs (questions) with replacement.
      2. Concatenate the row indices belonging to each sampled cluster
         (i.e. include all answers nested within the question).
      3. Compute func(x_boot, y_boot) on the resampled rows.

    NaN bootstrap draws (e.g. degenerate resamples where a statistic is
    undefined) are dropped before computing percentile bounds.

    Parameters
    ----------
    x, y         : 1-D arrays of paired observations (LLM, physician).
    func         : statistic computed as func(x_boot, y_boot) -> float.
    cluster_ids  : 1-D array of question IDs, same length as x and y.
    n_boot       : number of bootstrap iterations (default 1,000).
    alpha        : two-sided significance level (default 0.05 → 95% CI).
    random_state : seed for reproducibility.

    Returns
    -------
    (lo, hi) : percentile-based bootstrap 95% confidence interval.
    """
    rng = np.random.default_rng(random_state)
    x = np.asarray(x)
    y = np.asarray(y)
    cluster_ids = np.asarray(cluster_ids)

    unique_clusters = np.unique(cluster_ids)
    # Pre-index rows belonging to each cluster for speed
    cluster_to_rows = {c: np.where(cluster_ids == c)[0]
                       for c in unique_clusters}

    stats = np.empty(n_boot)
    for b in range(n_boot):
        sampled = rng.choice(unique_clusters,
                             size=len(unique_clusters), replace=True)
        idx = np.concatenate([cluster_to_rows[c] for c in sampled])
        try:
            stats[b] = func(x[idx], y[idx])
        except Exception:
            stats[b] = np.nan

    stats = stats[~np.isnan(stats)]
    if len(stats) == 0:
        return np.nan, np.nan
    lo = np.percentile(stats, 100 * alpha / 2)
    hi = np.percentile(stats, 100 * (1 - alpha / 2))
    return float(lo), float(hi)

def to_binary(scores, cutoff=BINARY_CUTOFF):
    return (np.asarray(scores, dtype=float) >= cutoff).astype(int)

def gwet_ac2_ordinal(llm_scores, phy_scores, categories=None):
    """
    Point estimate of Gwet's AC2 with ordinal weights for Likert 1–5 scores.
    Partial credit for near-misses (1-point diff penalised less than 4-point).

    Returns a single float (point estimate). 95% CIs are computed separately
    via the cluster bootstrap above.
    """
    if not GWET:
        return np.nan
    try:
        cats = categories or LIKERT_CATS
        df   = pd.DataFrame({"llm": llm_scores, "phy": phy_scores})
        cac  = CAC(df, weights="ordinal", categories=cats)
        res  = cac.gwet()["est"]
        return float(res["coefficient_value"])
    except Exception:
        # Degenerate bootstrap draws (e.g. all-same rating after resampling)
        # return NaN so the percentile CI skips them gracefully.
        return np.nan

def gwet_ac2_binary(llm_bin, phy_bin):
    """
    Point estimate of Gwet's AC2 with identity weights for binary
    acceptable/unacceptable ratings (equivalent to AC1 in the binary case).
    """
    if not GWET:
        return np.nan
    try:
        df  = pd.DataFrame({"llm": llm_bin, "phy": phy_bin})
        cac = CAC(df, weights="identity", categories=[0, 1])
        res = cac.gwet()["est"]
        return float(res["coefficient_value"])
    except Exception:
        return np.nan

def icc_21(x, y):
    if not PINGOUIN:
        return np.nan
    try:
        df = pd.DataFrame({
            "rater":  ["llm"] * len(x) + ["phy"] * len(y),
            "target": list(range(len(x))) * 2,
            "score":  list(x) + list(y),
        })
        res = intraclass_corr(data=df, targets="target",
                              raters="rater", ratings="score")
        for label in ["ICC(A,1)", "ICC2", "ICC(2,1)"]:
            match = res[res["Type"] == label]
            if not match.empty:
                return float(match["ICC"].values[0])
        return np.nan
    except Exception:
        return np.nan

def safe_kappa(a, b):
    if not SKLEARN:
        return np.nan
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return np.nan
    try:
        return float(cohen_kappa_score(b, a))
    except Exception:
        return np.nan

def within_one_point(a, b):
    """Proportion of paired ratings with |LLM − physician| ≤ 1."""
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b)) <= 1))

def binary_metrics(llm_bin, phy_bin):
    po  = float((llm_bin == phy_bin).mean())
    tp  = int(((llm_bin == 1) & (phy_bin == 1)).sum())
    tn  = int(((llm_bin == 0) & (phy_bin == 0)).sum())
    fp  = int(((llm_bin == 1) & (phy_bin == 0)).sum())
    fn  = int(((llm_bin == 0) & (phy_bin == 1)).sum())
    return {
        "n":             len(llm_bin),
        "agreement_pct": po * 100,
        "kappa":         safe_kappa(llm_bin, phy_bin),
        "sensitivity":   tp / (tp + fn) if (tp + fn) > 0 else np.nan,
        "specificity":   tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "ppv":           tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "npv":           tn / (tn + fn) if (tn + fn) > 0 else np.nan,
        "n_pos_phy":     int(phy_bin.sum()),
        "n_pos_llm":     int(llm_bin.sum()),
    }
