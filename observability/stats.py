"""Statistics helpers: patient-clustered percentile bootstrap, paired differences, AUROC/DeLong, ICC(1,1)/ICC(2,1),
Kendall's W, quadratic-weighted kappa, BH-FDR, LMG decomposition, FROC/CPM.
"""
from __future__ import annotations

from itertools import permutations
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import cohen_kappa_score, roc_auc_score


class ClusterBootstrap:
    """Precomputes patient groups; draws B resamples of patients with replacement (same resamples reusable for paired stats)."""

    def __init__(self, groups: Sequence, rng: np.random.Generator, B: int = 2000):
        g = pd.Series(np.asarray(groups)).astype(str)
        self.uniq = np.unique(g.to_numpy())
        idx = {u: np.where(g.to_numpy() == u)[0] for u in self.uniq}
        self.idx = [idx[u] for u in self.uniq]
        self.B = B
        self.draws = [rng.integers(0, len(self.uniq), len(self.uniq)) for _ in range(B)]

    def indices(self, b: int) -> np.ndarray:
        return np.concatenate([self.idx[j] for j in self.draws[b]])

    def run(self, fn: Callable[[np.ndarray], float]) -> np.ndarray:
        out = np.full(self.B, np.nan)
        for b in range(self.B):
            try:
                v = fn(self.indices(b))
                out[b] = v if v is not None else np.nan
            except Exception:
                out[b] = np.nan
        return out


def ci(vals: np.ndarray) -> tuple[float, float, int]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(len(v))


def boot_p_two_sided(diff_vals: np.ndarray) -> float:
    v = diff_vals[np.isfinite(diff_vals)]
    if len(v) == 0:
        return np.nan
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def auroc(y, s) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, np.asarray(s, dtype=float)))


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def delong_two(y, p1, p2) -> tuple[float, float, float]:
    y = np.asarray(y); order = np.argsort(-y)
    y = y[order]; p1 = np.asarray(p1)[order]; p2 = np.asarray(p2)[order]
    m = int(y.sum()); n = len(y) - m
    preds = np.vstack([p1, p2]); pos = preds[:, :m]; neg = preds[:, m:]
    tx = np.array([_midrank(pos[r]) for r in range(2)]); ty = np.array([_midrank(neg[r]) for r in range(2)])
    tz = np.array([_midrank(np.r_[pos[r], neg[r]]) for r in range(2)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    L = np.array([1, -1]); var = L @ s @ L
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else np.inf
    return float(aucs[0]), float(aucs[1]), float(2 * sps.norm.sf(abs(z)))


def icc_1_1(x: np.ndarray) -> float:
    """One-way random, single measure (Shrout & Fleiss ICC(1,1)); x: n targets x k measurements."""
    x = np.asarray(x, dtype=float)
    x = x[np.all(np.isfinite(x), axis=1)]
    n, k = x.shape
    if n < 2 or k < 2:
        return np.nan
    gm = x.mean()
    msb = k * ((x.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    den = msb + (k - 1) * msw
    return float((msb - msw) / den) if den > 0 else np.nan


def icc_2_1(x: np.ndarray) -> float:
    """Two-way random, absolute agreement, single rater (Shrout & Fleiss ICC(2,1))."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(axis=0) - gm) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den != 0 else np.nan


def spearman_brown(r1: float, m: int) -> float:
    return float(m * r1 / (1 + (m - 1) * r1))


def kendall_w(ranks: np.ndarray) -> float:
    """ranks: m raters (fits) x n items; returns Kendall's coefficient of concordance (no tie correction)."""
    r = np.asarray(ranks, dtype=float)
    m, n = r.shape
    R_ = r.sum(axis=0)
    S = ((R_ - R_.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def kendall_w_ties(ranks: np.ndarray) -> float:
    """Kendall's W with the standard tie correction: W = 12 S / (m^2 (n^3 - n) - m sum_j T_j), T_j = sum over tie groups of
    (t^3 - t) for rater j; ranks must be average ranks (e.g. DataFrame.rank(method='average'))."""
    r = np.asarray(ranks, dtype=float)
    m, n = r.shape
    R_ = r.sum(axis=0)
    S = ((R_ - R_.mean()) ** 2).sum()
    T = 0.0
    for row in r:
        _, cnt = np.unique(row, return_counts=True)
        T += float((cnt ** 3 - cnt).sum())
    return float(12 * S / (m ** 2 * (n ** 3 - n) - m * T))


def wkappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if len(np.unique(np.r_[a, b])) < 2:
        return np.nan
    return float(cohen_kappa_score(a, b, weights="quadratic"))


def bh_fdr(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n); res[order] = np.minimum(q, 1)
    out[ok] = res
    return out


def lmg(blocks: Sequence[str], r2_of_subset: Callable[[frozenset], float]) -> dict[str, float]:
    """Lindeman-Merenda-Gold: average incremental R2 of each block over all entry orders."""
    cache: dict[frozenset, float] = {}

    def r2(s: frozenset) -> float:
        if s not in cache:
            cache[s] = r2_of_subset(s) if s else 0.0
        return cache[s]
    contrib = {b: 0.0 for b in blocks}
    perms = list(permutations(blocks))
    for order in perms:
        cur: frozenset = frozenset()
        for b in order:
            nxt = cur | {b}
            contrib[b] += r2(nxt) - r2(cur)
            cur = nxt
    return {b: v / len(perms) for b, v in contrib.items()}


CPM_POINTS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def froc_cpm(fp_per_exam: np.ndarray, recall: np.ndarray) -> dict:
    """Interpolate recall at LUNA16 CPM operating points (Setio et al. 2017). Points outside the observed FP range are
    'not_reached' (no extrapolation). Curve sorted by FP; recall made non-decreasing in FP (running max), i.e. at tied
    FP levels the best recall achievable at that FP is used (upper envelope)."""
    fp = np.asarray(fp_per_exam, dtype=float); rc = np.asarray(recall, dtype=float)
    o = np.argsort(fp, kind="stable"); fp, rc = fp[o], np.maximum.accumulate(rc[o])
    out = {}
    vals = []
    for t in CPM_POINTS:
        if t < fp.min() or t > fp.max():
            out[f"recall_at_{t}"] = np.nan
        else:
            v = float(np.interp(t, fp, rc)); out[f"recall_at_{t}"] = v; vals.append(v)
    out["n_points_reached"] = len(vals)
    out["cpm_all7"] = float(np.mean(vals)) if len(vals) == 7 else np.nan  # LUNA16 CPM: defined only when all 7 points exist
    return out
