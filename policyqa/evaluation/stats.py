"""Paired comparisons with uncertainty and inter-annotator agreement."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def paired_bootstrap(a: dict[str, float], b: dict[str, float], groups: dict[str, str] | None = None,
                     n_boot: int = 10000, seed: int = 13, alpha: float = 0.05) -> dict:
    """Mean of (a - b) over shared question ids with a percentile CI.

    With `groups` (qid -> family_group) a cluster bootstrap resamples whole groups, so
    paraphrases of one question do not make the interval look tighter than it is.
    Also returns a two-sided sign-flip permutation p-value (clustered the same way).
    """
    qids = sorted(set(a) & set(b))
    qids = [q for q in qids if not (np.isnan(a[q]) or np.isnan(b[q]))]
    if not qids:
        return {"n": 0, "mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    d = {q: a[q] - b[q] for q in qids}
    if groups:
        clusters = defaultdict(list)
        for q in qids:
            clusters[groups.get(q, q)].append(d[q])
    else:
        clusters = {q: [d[q]] for q in qids}
    sums = np.array([sum(v) for v in clusters.values()])
    cnts = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(seed)
    k = len(sums)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    obs = sums.sum() / cnts.sum()
    signs = rng.choice([-1.0, 1.0], size=(n_boot, k))
    perm = (signs * sums).sum(1) / cnts.sum()
    p = float((np.abs(perm) >= abs(obs) - 1e-12).mean())
    return {"n": len(qids), "n_clusters": k, "mean_diff": float(obs),
            "ci_low": float(np.percentile(boot, 100 * alpha / 2)),
            "ci_high": float(np.percentile(boot, 100 * (1 - alpha / 2))), "p_value": p}


def agreement(g1: list[int], g2: list[int]) -> dict:
    """Exact agreement, Cohen's kappa, and quadratic-weighted kappa for 0/1/2 grades."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    g1, g2 = list(map(int, g1)), list(map(int, g2))
    return {
        "n": len(g1),
        "exact_agreement": float(np.mean(np.array(g1) == np.array(g2))) if g1 else float("nan"),
        "cohen_kappa": float(cohen_kappa_score(g1, g2, labels=[0, 1, 2])) if g1 else float("nan"),
        "weighted_kappa_quadratic": float(cohen_kappa_score(g1, g2, labels=[0, 1, 2], weights="quadratic")) if g1 else float("nan"),
        "confusion": confusion_matrix(g1, g2, labels=[0, 1, 2]).tolist() if g1 else [],
    }


def spearman(x: list[float], y: list[float]) -> float:
    from scipy.stats import spearmanr
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None
             and not np.isnan(a) and not np.isnan(b)]
    if len(pairs) < 3:
        return float("nan")
    return float(spearmanr(*zip(*pairs)).statistic)
