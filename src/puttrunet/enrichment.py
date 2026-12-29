"""
Statistical Enrichment Engine with Size-Matched Permutations,
Literature-Bias Stratified Nulls, and Multivariable Covariate Control.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _compute_null_histogram(null_draws: np.ndarray, bins: int = 200) -> tuple[list[int], list[float]]:
    """Compute fixed-bin empirical histogram from raw permutation draws."""
    draws = np.asarray(null_draws, dtype=np.float64)
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0:
        return [], []
    counts, edges = np.histogram(draws, bins=bins)
    return [int(c) for c in counts.tolist()], [round(float(e), 8) for e in edges.tolist()]


@dataclass
class PermutationTestResult:
    hypothesis_name: str
    null_model: str
    n_total: int
    n_cancer_indicated: int
    observed_cancer_mean: float
    observed_non_cancer_mean: float
    null_mean: float
    null_sd: float
    fold_enrichment: float
    z_score: float
    p_value_one_sided: float
    p_value_two_sided: float
    n_permutations: int
    null_hist_counts: list[int] = field(default_factory=list)
    null_hist_edges: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def exact_monte_carlo_permutation_test(
    scores: np.ndarray,
    is_cancer: np.ndarray,
    strata: np.ndarray | None = None,
    n_permutations: int = 100_000,
    seed: int = 42,
    hypothesis_name: str = "Enrichment",
    null_model_name: str = "Unstratified random sets",
) -> PermutationTestResult:
    """
    Exact Monte Carlo permutation test (Phipson & Smyth 2010: p = (r + 1)/(B + 1)).
    Supports exact size/degree/literature-citation-stratified label permutation.
    """
    scores = np.asarray(scores, dtype=np.float64)
    mask_valid = ~np.isnan(scores)
    scores = scores[mask_valid]
    is_cancer = np.asarray(is_cancer, dtype=bool)[mask_valid]
    if strata is not None:
        strata = np.asarray(strata)[mask_valid]

    n_total = int(len(scores))
    n_pos = int(is_cancer.sum())
    if n_total == 0 or n_pos == 0 or n_pos == n_total:
        raise ValueError(f"Degenerate group sizes: n_total={n_total}, n_cancer={n_pos}")

    obs_pos_mean = float(scores[is_cancer].mean())
    obs_neg_mean = float(scores[~is_cancer].mean())

    rng = np.random.default_rng(seed)

    if strata is None:
        # Vectorized chunked sampling for 100,000 permutations in < 0.25s
        null_means = np.empty(n_permutations, dtype=np.float64)
        chunk = 5_000
        for start in range(0, n_permutations, chunk):
            b = min(chunk, n_permutations - start)
            # Generate random keys and take argpartition of top n_pos per row
            keys = rng.random((b, n_total), dtype=np.float32)
            sel = np.argpartition(keys, n_pos - 1, axis=1)[:, :n_pos]
            null_means[start : start + b] = scores[sel].mean(axis=1)
    else:
        # Stratified permutation: within each stratum s, draw exactly k_s positives
        unique_strata = np.unique(strata)
        stratum_Data: list[tuple[np.ndarray, int]] = []
        for s in unique_strata:
            idx_s = np.where(strata == s)[0]
            k_s = int(is_cancer[idx_s].sum())
            if k_s > 0:
                stratum_Data.append((scores[idx_s], k_s))

        null_sums = np.zeros(n_permutations, dtype=np.float64)
        chunk = 5_000
        for sc_s, k_s in stratum_Data:
            n_s = len(sc_s)
            if k_s == n_s:
                null_sums += float(sc_s.sum())
                continue
            for start in range(0, n_permutations, chunk):
                b = min(chunk, n_permutations - start)
                keys = rng.random((b, n_s), dtype=np.float32)
                sel = np.argpartition(keys, k_s - 1, axis=1)[:, :k_s]
                null_sums[start : start + b] += sc_s[sel].sum(axis=1)
        null_means = null_sums / float(n_pos)

    null_mu = float(null_means.mean())
    null_sd = float(null_means.std(ddof=1))
    z = (obs_pos_mean - null_mu) / max(null_sd, 1e-12)
    fold = obs_pos_mean / max(null_mu, 1e-12)

    r_ge = int(np.sum(null_means >= obs_pos_mean - 1e-15))
    r_two = int(np.sum(np.abs(null_means - null_mu) >= abs(obs_pos_mean - null_mu) - 1e-15))

    p_one = (r_ge + 1.0) / (n_permutations + 1.0)
    p_two = (r_two + 1.0) / (n_permutations + 1.0)
    hist_counts, hist_edges = _compute_null_histogram(null_means, bins=200)

    return PermutationTestResult(
        hypothesis_name=hypothesis_name,
        null_model=null_model_name,
        n_total=n_total,
        n_cancer_indicated=n_pos,
        observed_cancer_mean=round(obs_pos_mean, 6),
        observed_non_cancer_mean=round(obs_neg_mean, 6),
        null_mean=round(null_mu, 6),
        null_sd=round(null_sd, 6),
        fold_enrichment=round(fold, 4),
        z_score=round(z, 4),
        p_value_one_sided=round(p_one, 6),
        p_value_two_sided=round(p_two, 6),
        n_permutations=n_permutations,
        null_hist_counts=hist_counts,
        null_hist_edges=hist_edges,
    )


def unique_chemical_union_permutation_test(
    entity_phy_sets: list[set[str]],
    active_phy_ids: set[str],
    is_cancer: np.ndarray,
    strata: np.ndarray | None = None,
    n_permutations: int = 20_000,
    seed: int = 42,
    hypothesis_name: str = "De-duplicated Chemical Union Hit Rate",
) -> PermutationTestResult:
    """
    Tests whether the *de-duplicated union* of phytochemicals across cancer-indicated
    entities contains a higher proportion of active anticancer molecules than size/strata-matched
    random sets — eliminating inflation from hub compounds shared across multiple recipes.
    """
    n_total = len(entity_phy_sets)
    is_cancer = np.asarray(is_cancer, dtype=bool)
    n_pos = int(is_cancer.sum())

    def _union_rate(indices: np.ndarray) -> float:
        union_all: set[str] = set()
        for idx in indices:
            union_all.update(entity_phy_sets[int(idx)])
        if not union_all:
            return 0.0
        return len(union_all & active_phy_ids) / len(union_all)

    pos_idx = np.where(is_cancer)[0]
    neg_idx = np.where(~is_cancer)[0]
    obs_pos = _union_rate(pos_idx)
    obs_neg = _union_rate(neg_idx)

    # Convert sets to integer bit/index arrays for fast union evaluation
    all_phys = sorted({p for s in entity_phy_sets for p in s})
    phy_to_i = {p: i for i, p in enumerate(all_phys)}
    m_phys = len(all_phys)
    active_vec = np.array([1 if p in active_phy_ids else 0 for p in all_phys], dtype=np.int32)
    inc_mat = np.zeros((n_total, m_phys), dtype=bool)
    for r_i, s in enumerate(entity_phy_sets):
        for p in s:
            inc_mat[r_i, phy_to_i[p]] = True

    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_permutations, dtype=np.float64)

    if strata is None:
        for b in range(n_permutations):
            sel = rng.choice(n_total, size=n_pos, replace=False)
            u_mask = inc_mat[sel].any(axis=0)
            denom = int(u_mask.sum())
            null_vals[b] = float(active_vec[u_mask].sum() / denom) if denom > 0 else 0.0
    else:
        strata = np.asarray(strata)
        stratum_groups = [(np.where(strata == s)[0], int(is_cancer[strata == s].sum())) for s in np.unique(strata)]
        stratum_groups = [(idx_s, k_s) for idx_s, k_s in stratum_groups if k_s > 0]
        for b in range(n_permutations):
            chosen_parts = [
                idx_s if k_s == len(idx_s) else rng.choice(idx_s, size=k_s, replace=False)
                for idx_s, k_s in stratum_groups
            ]
            sel = np.concatenate(chosen_parts)
            u_mask = inc_mat[sel].any(axis=0)
            denom = int(u_mask.sum())
            null_vals[b] = float(active_vec[u_mask].sum() / denom) if denom > 0 else 0.0

    null_mu = float(null_vals.mean())
    null_sd = float(null_vals.std(ddof=1))
    z = (obs_pos - null_mu) / max(null_sd, 1e-12)
    fold = obs_pos / max(null_mu, 1e-12)
    r_ge = int(np.sum(null_vals >= obs_pos - 1e-15))
    r_two = int(np.sum(np.abs(null_vals - null_mu) >= abs(obs_pos - null_mu) - 1e-15))
    hist_counts, hist_edges = _compute_null_histogram(null_vals, bins=200)

    return PermutationTestResult(
        hypothesis_name=hypothesis_name,
        null_model="Degree/Citation-Stratified Union" if strata is not None else "Size-Matched Union",
        n_total=n_total,
        n_cancer_indicated=n_pos,
        observed_cancer_mean=round(obs_pos, 6),
        observed_non_cancer_mean=round(obs_neg, 6),
        null_mean=round(null_mu, 6),
        null_sd=round(null_sd, 6),
        fold_enrichment=round(fold, 4),
        z_score=round(z, 4),
        p_value_one_sided=round((r_ge + 1.0) / (n_permutations + 1.0), 6),
        p_value_two_sided=round((r_two + 1.0) / (n_permutations + 1.0), 6),
        n_permutations=n_permutations,
        null_hist_counts=hist_counts,
        null_hist_edges=hist_edges,
    )


def covariate_controlled_regression(
    df: pd.DataFrame,
    outcome_col: str,
    cancer_col: str,
    pubmed_col: str = "log1p_pubmed_total",
    size_col: str = "log1p_n_phytochemicals",
) -> dict[str, Any]:
    """
    HC3 heteroskedasticity-consistent multivariable regression testing whether
    `cancer_col` predicts `outcome_col` AFTER controlling for literature bias
    (`log(1 + PubMed citations)`) and chemical library size (`log(1 + n_phytochemicals)`).
    """
    work = df
    if "pubmed_count_is_live" in work.columns:
        work = work[work["pubmed_count_is_live"].fillna(False).astype(bool)]
    sub = work[[outcome_col, cancer_col, pubmed_col, size_col]].dropna().copy()
    y = sub[outcome_col].astype(float)
    X = pd.DataFrame(
        {
            "intercept": 1.0,
            "cancer_indicated": sub[cancer_col].astype(float),
            "log1p_pubmed": sub[pubmed_col].astype(float),
            "log1p_size": sub[size_col].astype(float),
        }
    )
    model = sm.OLS(y, X).fit(cov_type="HC3")
    ci = model.conf_int().loc["cancer_indicated"]
    return {
        "outcome": outcome_col,
        "cancer_indicator": cancer_col,
        "n_obs": int(model.nobs),
        "r_squared": round(float(model.rsquared), 4),
        "beta_cancer_adjusted": round(float(model.params["cancer_indicated"]), 6),
        "se_hc3": round(float(model.bse["cancer_indicated"]), 6),
        "ci95_low": round(float(ci.iloc[0]), 6),
        "ci95_high": round(float(ci.iloc[1]), 6),
        "z_stat": round(float(model.tvalues["cancer_indicated"]), 4),
        "p_value_two_sided": round(float(model.pvalues["cancer_indicated"]), 6),
        "beta_log1p_pubmed": round(float(model.params["log1p_pubmed"]), 6),
        "p_log1p_pubmed": round(float(model.pvalues["log1p_pubmed"]), 6),
        "beta_log1p_size": round(float(model.params["log1p_size"]), 6),
    }
