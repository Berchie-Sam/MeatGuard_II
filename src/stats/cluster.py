"""Cluster-aware statistics for the specimen-level evaluation (revision R1).

Images of one specimen group are not independent, so every interval and test here resamples or aggregates by group.
Moved from src/reviewer_analyses.py (paired comparisons, group bootstrap) and extended for the multi-seed runs,
the specimen-matching validation and the label audit.

Conventions: y is 0 = fresh, 1 = spoiled; p is the predicted probability of spoiled; a prediction is spoiled when
p > 0.5 (a tie at 0.5 counts as fresh, as argmax does in src/evaluate.py).
"""
import numpy as np
from scipy.stats import binomtest, chi2, norm, rankdata, t as student_t


# --------------------------------------------------------------------------------------------- metrics

def metrics(y, p, thr=0.5):
    """Binary metrics from spoiled-class probabilities (spoiled = positive class)."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    f1_s = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    f1_f = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else np.nan
    rec_s = tp / (tp + fn) if tp + fn else np.nan
    rec_f = tn / (tn + fp) if tn + fp else np.nan
    return {"n": int(len(y)), "n_fresh": int((y == 0).sum()), "n_spoiled": int((y == 1).sum()),
            "accuracy": (tp + tn) / len(y), "macro_f1": np.nanmean([f1_s, f1_f]),
            "spoiled_recall": rec_s, "fresh_recall": rec_f,
            "balanced_accuracy": np.nanmean([rec_s, rec_f]), "errors": fp + fn}


def roc_auc(y, p):
    """ROC AUC by the Mann-Whitney statistic (tied scores share their average rank); nan if one class is missing."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if not n_pos or not n_neg:
        return np.nan
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metric_value(y, p, key):
    return roc_auc(y, p) if key == "roc_auc" else metrics(y, p)[key]


# --------------------------------------------------------------------------------------------- groups

def group_index(groups):
    """Unique groups and, for each, the indices of its members."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    return uniq, [np.flatnonzero(groups == g) for g in uniq]


def boot_ci(y, p, groups, key, rng, n_boot=2000):
    """95% percentile CI of a metric from resampling groups; resamples with a single class are skipped."""
    y, p = np.asarray(y), np.asarray(p)
    uniq, idx = group_index(groups)
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[pick])) < 2:
            continue
        vals.append(metric_value(y[pick], p[pick], key))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def durkalski(ok_a, ok_b, groups):
    """Cluster-adjusted McNemar test (Durkalski et al., 2003, Stat Med 22:2417-2428).

    X2 = (sum_k d_k)^2 / sum_k d_k^2 with d_k = c_k - b_k the difference of the discordant counts in group k
    (b = only A correct, c = only B correct); 1 df. Returns (X2, p, d_k, n_k).
    """
    ok_a, ok_b = np.asarray(ok_a, bool), np.asarray(ok_b, bool)
    _, idx = group_index(groups)
    d_k = np.array([int((~ok_a[i] & ok_b[i]).sum()) - int((ok_a[i] & ~ok_b[i]).sum()) for i in idx])
    n_k = np.array([len(i) for i in idx])
    x2, p = durkalski_from_diffs(d_k)
    return x2, p, d_k, n_k


def durkalski_from_diffs(d_k):
    """X2 = (sum d_k)^2 / sum d_k^2 (1 df) from per-group differences, which may be real-valued, e.g. the
    discordance differences of one group averaged over training seeds. Returns (X2, p)."""
    d_k = np.asarray(d_k, dtype=float)
    den = float((d_k ** 2).sum())
    x2 = float(d_k.sum() ** 2 / den) if den else 0.0
    return x2, float(chi2.sf(x2, 1))


def paired_comparison(y, pa, pb, groups, rng, n_boot=10000):
    """A = reference model, B = compared model. Positive difference = B more accurate.

    Exact McNemar test over images, the cluster-adjusted McNemar test, and a group-bootstrap CI and two-sided
    p-value for the accuracy difference.
    """
    y = np.asarray(y)
    ok_a = (np.asarray(pa) > 0.5).astype(int) == y
    ok_b = (np.asarray(pb) > 0.5).astype(int) == y
    b_img, c_img = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p_img = float(binomtest(b_img, b_img + c_img, 0.5).pvalue) if b_img + c_img else 1.0
    x2, p_clu, d_k, n_k = durkalski(ok_a, ok_b, groups)
    diff = ok_b.mean() - ok_a.mean()
    boots = np.empty(n_boot)
    for r in range(n_boot):
        pick = rng.integers(0, len(d_k), len(d_k))
        boots[r] = d_k[pick].sum() / n_k[pick].sum()
    p_boot = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return {"only_ref_correct": b_img, "only_compared_correct": c_img, "p_mcnemar_images": p_img,
            "acc_diff": diff, "acc_diff_ci_lo": float(np.percentile(boots, 2.5)),
            "acc_diff_ci_hi": float(np.percentile(boots, 97.5)), "p_bootstrap_groups": p_boot,
            "x2_durkalski": x2, "p_mcnemar_clustered": p_clu,
            "groups_with_discordance": int((d_k != 0).sum()), "n_groups": int(len(d_k))}


# --------------------------------------------------------------------------------------------- seeds

def seed_summary(values, conf=0.95):
    """Mean, SD (ddof=1) and the t-interval for the mean over independent training seeds."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return {"n_seeds": 0, "mean": np.nan, "sd": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "min": np.nan, "max": np.nan}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else np.nan
    half = float(student_t.ppf(0.5 + conf / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    return {"n_seeds": n, "mean": mean, "sd": sd, "ci_lo": mean - half, "ci_hi": mean + half,
            "min": float(v.min()), "max": float(v.max())}


def pooled_group_bootstrap(y, P, groups, key, rng, n_boot=2000):
    """Specimen-sampling uncertainty of the seed-averaged metric.

    P has shape (n_seeds, n_images): the spoiled probability of each seed's model for the same test images.
    Each resample draws groups with replacement, computes the metric for every seed on the resample and averages
    over seeds, so the interval reflects test-specimen sampling around the seed mean. Returns
    {"estimate", "ci_lo", "ci_hi", "boot_sd"}.
    """
    y, P = np.asarray(y), np.atleast_2d(np.asarray(P, dtype=float))
    uniq, idx = group_index(groups)
    est = float(np.mean([metric_value(y, p, key) for p in P]))
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[pick])) < 2:
            continue
        vals.append(np.mean([metric_value(y[pick], p[pick], key) for p in P]))
    vals = np.asarray(vals)
    if not len(vals):
        return {"estimate": est, "ci_lo": np.nan, "ci_hi": np.nan, "boot_sd": np.nan}
    return {"estimate": est, "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5)),
            "boot_sd": float(vals.std(ddof=1))}


# --------------------------------------------------------------------------------------------- proportions, agreement

def wilson_ci(k, n, conf=0.95):
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + conf / 2)
    phat = k / n
    den = 1 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def cohen_kappa(a, b, labels=None):
    """Cohen's kappa for two raters' categorical labels (unweighted)."""
    a, b = np.asarray(a), np.asarray(b)
    assert len(a) == len(b) and len(a) > 0, "raters must label the same, non-empty set of items"
    labels = np.unique(np.concatenate([a, b])) if labels is None else np.asarray(labels)
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in labels))
    return float((po - pe) / (1 - pe)) if pe < 1 else (1.0 if po == 1 else 0.0)
