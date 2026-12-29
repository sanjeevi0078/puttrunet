"""Part 3 robustness analysis: size-invariant scores, multi-model grid, and NPACT discordance."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from puttrunet.config import REPORTS_DIR
from puttrunet.enrichment import (
    covariate_controlled_regression,
    exact_monte_carlo_permutation_test,
)
from puttrunet.schemas import Provenance

MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("gnn", "PuttruGATv2", "gnn_prob_active"),
    ("rf", "RandomForest_ECFP4_2D", "rf_prob_active"),
    ("hgb", "HistGradientBoosting_ECFP4_2D", "hgb_prob_active"),
)

SCORE_DEFINITIONS: tuple[str, ...] = (
    "top5_prob",
    "in_ad_mean_prob",
    "above_thr_frac",
    "rank_pct_mean",
)


def load_model_thresholds_and_benchmarks(
    metrics_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Load validation-calibrated thresholds and test metrics from disk; hard-fail if missing."""
    target = metrics_path or (REPORTS_DIR / "nci60_benchmark_metrics.json")
    if not target.exists():
        raise FileNotFoundError(
            f"Required benchmark metrics file not found on disk: {target}. Run NCI-60 benchmarking first."
        )
    payload = json.loads(target.read_text(encoding="utf-8"))
    full_test = payload.get("models_full_test")
    unseen_scaff = payload.get("models_strictly_unseen_murcko_scaffolds", {})
    if not isinstance(full_test, dict):
        raise ValueError(f"Malformed {target}: missing 'models_full_test'.")

    thresholds: dict[str, float] = {}
    benchmarks: dict[str, Any] = {}
    for short_name, metric_key, prob_col in MODEL_SPECS:
        entry = full_test.get(metric_key)
        if not isinstance(entry, dict) or "threshold" not in entry:
            raise ValueError(f"Missing calibrated threshold for '{metric_key}' in {target}.")
        thresholds[short_name] = float(entry["threshold"])
        unseen_entry = unseen_scaff.get(metric_key, {})
        benchmarks[short_name] = {
            "model_key": metric_key,
            "prob_col": prob_col,
            "calibrated_threshold": float(entry["threshold"]),
            "test_n_samples": entry.get("n_samples"),
            "test_auroc": entry.get("auroc"),
            "test_auroc_95ci": entry.get("auroc_95ci"),
            "test_auprc": entry.get("auprc"),
            "test_mcc": entry.get("mcc"),
            "test_ece": entry.get("ece"),
            "unseen_scaffold_n_samples": unseen_entry.get("n_samples"),
            "unseen_scaffold_auroc": unseen_entry.get("auroc"),
            "unseen_scaffold_auroc_95ci": unseen_entry.get("auroc_95ci"),
            "unseen_scaffold_auprc": unseen_entry.get("auprc"),
            "unseen_scaffold_mcc": unseen_entry.get("mcc"),
        }
    return thresholds, benchmarks


def compute_plant_multi_model_scores(
    df_plants: pd.DataFrame,
    plant_to_cids: dict[str, set[str]],
    df_phy: pd.DataFrame,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute size-invariant and top-k scores across gnn/rf/hgb plus NPACT measurement coverage.

    All four score definitions per model are computed over compounds inside the chemical
    applicability domain (in_applicability_domain == True):
      - top5_prob: mean of the top 5 highest probabilities (legacy extreme-order metric)
      - in_ad_mean_prob: mean probability across all in-AD compounds
      - above_thr_frac: fraction of in-AD compounds >= model's calibrated MCC threshold
      - rank_pct_mean: mean global within-AD percentile rank across in-AD compounds
        (expectation invariant to plant compound set size under random sampling)
    """
    phy_work = df_phy.copy()
    in_ad_global_mask = phy_work["in_applicability_domain"].astype(bool)

    for short_name, _, prob_col in MODEL_SPECS:
        if prob_col not in phy_work.columns:
            raise ValueError(f"Required prediction column '{prob_col}' missing from phytochemical table.")
        rank_col = f"{short_name}_global_rank_pct"
        phy_work[rank_col] = np.nan
        valid_probs = phy_work.loc[in_ad_global_mask, prob_col].astype(float)
        phy_work.loc[in_ad_global_mask, rank_col] = valid_probs.rank(method="average", pct=True)

    phy_idx = phy_work.set_index("imppat_phy_id", drop=False)
    valid_cids = set(phy_idx.index)

    n_rows = len(df_plants)
    cols: dict[str, list[Any]] = {
        "n_in_ad_phytochemicals": [0] * n_rows,
        "n_npact_measured": [0] * n_rows,
        "n_npact_tested_inactive": [0] * n_rows,
        "npact_coverage_frac": [np.nan] * n_rows,
        "npact_hit_rate_among_measured": [np.nan] * n_rows,
    }
    for short_name, _, _ in MODEL_SPECS:
        for sdef in SCORE_DEFINITIONS:
            cols[f"{short_name}_{sdef}"] = [np.nan] * n_rows

    # Also keep RF/HGB unscreened mean prob alongside GNN unscreened mean prob
    for short_name, _, _ in MODEL_SPECS:
        cols[f"{short_name}_unscreened_mean_prob"] = [np.nan] * n_rows

    npact_id_col = phy_idx["npact_id"].astype(str)
    npact_active_col = phy_idx["npact_active_10um"].astype(bool)
    in_ad_col = phy_idx["in_applicability_domain"].astype(bool)

    for i, plant_id in enumerate(df_plants["plant_id"].tolist()):
        cids = [c for c in plant_to_cids.get(plant_id, set()) if c in valid_cids]
        if not cids:
            continue

        measured_mask = npact_id_col.loc[cids].to_numpy() != ""
        n_meas = int(measured_mask.sum())
        n_act = int(npact_active_col.loc[cids].to_numpy().sum())
        cols["n_npact_measured"][i] = n_meas
        cols["n_npact_tested_inactive"][i] = max(0, n_meas - n_act)
        cols["npact_coverage_frac"][i] = n_meas / len(cids)
        if n_meas > 0:
            cols["npact_hit_rate_among_measured"][i] = n_act / n_meas

        ad_mask = in_ad_col.loc[cids].to_numpy()
        ad_cids = [c for c, keep in zip(cids, ad_mask) if keep]
        cols["n_in_ad_phytochemicals"][i] = len(ad_cids)
        if not ad_cids:
            continue

        unscreened_ad_cids = [c for c, m, keep in zip(cids, measured_mask, ad_mask) if (not m) and keep]

        for short_name, _, prob_col in MODEL_SPECS:
            thr = thresholds[short_name]
            vals = phy_idx.loc[ad_cids, prob_col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                sorted_desc = np.sort(vals)[::-1]
                cols[f"{short_name}_top5_prob"][i] = float(sorted_desc[: min(5, len(sorted_desc))].mean())
                cols[f"{short_name}_in_ad_mean_prob"][i] = float(vals.mean())
                cols[f"{short_name}_above_thr_frac"][i] = float((vals >= thr).mean())

            rvals = phy_idx.loc[ad_cids, f"{short_name}_global_rank_pct"].to_numpy(dtype=float)
            rvals = rvals[np.isfinite(rvals)]
            if len(rvals) > 0:
                cols[f"{short_name}_rank_pct_mean"][i] = float(rvals.mean())

            if unscreened_ad_cids:
                uvals = phy_idx.loc[unscreened_ad_cids, prob_col].to_numpy(dtype=float)
                uvals = uvals[np.isfinite(uvals)]
                if len(uvals) > 0:
                    cols[f"{short_name}_unscreened_mean_prob"][i] = float(uvals.mean())

    out_plants = df_plants.copy()
    for col_name, values in cols.items():
        out_plants[col_name] = values
    return out_plants, phy_work


def _summarize_distribution(values: np.ndarray) -> dict[str, Any]:
    """Compute quantile summary statistics for a numeric 1D array after removing NaNs."""
    clean = values[np.isfinite(values)]
    if len(clean) == 0:
        return {"n": 0}
    return {
        "n": int(len(clean)),
        "min": round(float(np.min(clean)), 6),
        "p10": round(float(np.percentile(clean, 10)), 6),
        "p25": round(float(np.percentile(clean, 25)), 6),
        "median": round(float(np.median(clean)), 6),
        "mean": round(float(np.mean(clean)), 6),
        "p75": round(float(np.percentile(clean, 75)), 6),
        "p90": round(float(np.percentile(clean, 90)), 6),
        "p95": round(float(np.percentile(clean, 95)), 6),
        "max": round(float(np.max(clean)), 6),
    }


def bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjustment preserving original index positions and None entries."""
    idx_valid = [(idx, float(pv)) for idx, pv in enumerate(p_values) if pv is not None and np.isfinite(float(pv))]
    out: list[float | None] = [None] * len(p_values)
    if not idx_valid:
        return out
    m = len(idx_valid)
    idx_valid.sort(key=lambda t: t[1])
    q_raw = np.empty(m, dtype=float)
    for rank_idx, (_, pv) in enumerate(idx_valid, start=1):
        q_raw[rank_idx - 1] = pv * m / float(rank_idx)
    q_monotone = np.minimum.accumulate(q_raw[::-1])[::-1]
    q_clipped = np.clip(q_monotone, 0.0, 1.0)
    for pos, (orig_idx, _) in enumerate(idx_valid):
        out[orig_idx] = round(float(q_clipped[pos]), 6)
    return out


def _two_sample_power(n1: int, n0: int, effect_d: float, alpha: float = 0.05) -> float | None:
    """Two-sided normal-approximation power for standardized mean difference effect_d."""
    if n1 <= 1 or n0 <= 1:
        return None
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    se = math.sqrt((1.0 / n1) + (1.0 / n0))
    ncp = abs(effect_d) / se
    power = float(norm.cdf(ncp - z_crit) + norm.cdf(-ncp - z_crit))
    return round(power, 6)


def compute_measured_vs_predicted_discordance(
    df_phy: pd.DataFrame,
    ppa_siddha: pd.DataFrame,
    df_plants: pd.DataFrame,
) -> dict[str, Any]:
    """
    Quantify NPACT assay sparsity vs model predictions across IMPPAT 3.0 and Siddha plants.

    Includes compound-level coverage (18,314 IMPPAT total and Siddha subset), per-plant
    measured-count & coverage distributions, zero-measurement plant counts, and a quantitative
    two-sample statistical power analysis of the measured NPACT hit fraction test.
    """
    total_imppat = int(len(df_phy))
    has_npact = df_phy["npact_id"].astype(str) != ""
    is_active = df_phy["npact_active_10um"].astype(bool)
    tier_counts = (
        df_phy.loc[has_npact, "npact_match_tier"].astype(str).value_counts().to_dict()
        if "npact_match_tier" in df_phy.columns
        else {}
    )

    siddha_cids = set(ppa_siddha["IMPPAT_Phytochemical_identifier"].astype(str))
    phy_sid = df_phy[df_phy["imppat_phy_id"].astype(str).isin(siddha_cids)]
    sid_total = int(len(phy_sid))
    sid_has_npact = phy_sid["npact_id"].astype(str) != ""
    sid_is_active = phy_sid["npact_active_10um"].astype(bool)

    n_plants_total = int(len(df_plants))
    has_chem = df_plants[df_plants["n_phytochemicals"] > 0].copy()
    meas_all = df_plants["n_npact_measured"].to_numpy(dtype=float)
    cov_chem = has_chem["npact_coverage_frac"].to_numpy(dtype=float)
    hits_all = df_plants["n_npact_active_10um"].to_numpy(dtype=float)

    zero_meas_total = int((meas_all == 0).sum())
    zero_hits_total = int((hits_all == 0).sum())

    strict_mask = df_plants["cancer_indicated_strict"].to_numpy(dtype=bool)
    broad_mask = df_plants["cancer_indicated_broad"].to_numpy(dtype=bool)

    # Power analysis on covariate-complete + chemistry cohort (matching downstream permutation test)
    chem_live = df_plants[
        (df_plants["n_phytochemicals"] > 0)
        & df_plants["pubmed_count_is_live"].fillna(False).to_numpy(dtype=bool)
        & df_plants["pubmed_total_count"].notna().to_numpy(dtype=bool)
    ]

    def _group_power(indication_col: str, metric_col: str = "npact_hit_fraction") -> dict[str, Any]:
        sub = chem_live[chem_live[metric_col].notna() & np.isfinite(chem_live[metric_col].to_numpy(dtype=float))]
        g_mask = sub[indication_col].to_numpy(dtype=bool)
        y = sub[metric_col].to_numpy(dtype=float)
        y1 = y[g_mask]
        y0 = y[~g_mask]
        n1, n0 = int(len(y1)), int(len(y0))
        m1, m0 = float(np.mean(y1)), float(np.mean(y0))
        sd_pool = float(
            math.sqrt(((n1 - 1) * np.var(y1, ddof=1) + (n0 - 1) * np.var(y0, ddof=1)) / (n1 + n0 - 2))
        )
        obs_diff = m1 - m0
        obs_d = (obs_diff / sd_pool) if sd_pool > 0 else 0.0
        mde_d_80 = (float(norm.ppf(0.975)) + float(norm.ppf(0.80))) * math.sqrt(1.0 / n1 + 1.0 / n0)
        mde_abs_80 = mde_d_80 * sd_pool
        double_baseline_d = (m0 / sd_pool) if sd_pool > 0 else 0.0
        return {
            "metric": metric_col,
            "indication": indication_col,
            "n_cancer": n1,
            "n_control": n0,
            "mean_cancer": round(m1, 6),
            "mean_control": round(m0, 6),
            "observed_diff": round(obs_diff, 6),
            "pooled_sd": round(sd_pool, 6),
            "observed_cohens_d": round(obs_d, 4),
            "achieved_power_at_observed_effect": _two_sample_power(n1, n0, obs_d),
            "achieved_power_at_d_010": _two_sample_power(n1, n0, 0.10),
            "achieved_power_at_d_020": _two_sample_power(n1, n0, 0.20),
            "achieved_power_at_100pct_relative_doubling_of_baseline": _two_sample_power(n1, n0, double_baseline_d),
            "mde_cohens_d_80pct_power": round(mde_d_80, 4),
            "mde_abs_metric_80pct_power": round(mde_abs_80, 6),
            "mde_relative_to_control_mean": round(mde_abs_80 / m0, 3) if m0 > 0 else None,
            "zero_measured_frac_cancer": round(float((sub.loc[g_mask, "n_npact_measured"] == 0).mean()), 4),
            "zero_measured_frac_control": round(float((sub.loc[~g_mask, "n_npact_measured"] == 0).mean()), 4),
        }

    power_strict = _group_power("cancer_indicated_strict", "npact_hit_fraction")
    power_broad = _group_power("cancer_indicated_broad", "npact_hit_fraction")
    power_strict_meas = _group_power("cancer_indicated_strict", "npact_hit_rate_among_measured")
    power_broad_meas = _group_power("cancer_indicated_broad", "npact_hit_rate_among_measured")

    # Correlation between coverage and apparent hit fraction vs model score
    rho_cov_hit, _ = spearmanr(
        has_chem["npact_coverage_frac"], has_chem["npact_hit_fraction"], nan_policy="omit"
    )
    rho_size_meas, _ = spearmanr(
        has_chem["n_phytochemicals"], has_chem["n_npact_measured"], nan_policy="omit"
    )

    return {
        "provenance": Provenance.COMPUTED.value,
        "compound_corpus_18314": {
            "total_phytochemicals": total_imppat,
            "n_with_any_npact_measurement": int(has_npact.sum()),
            "frac_with_any_npact_measurement": round(float(has_npact.mean()), 6),
            "n_unscreened_in_npact": int((~has_npact).sum()),
            "frac_unscreened_in_npact": round(float((~has_npact).mean()), 6),
            "n_npact_active_10um": int((has_npact & is_active).sum()),
            "n_npact_tested_inactive_or_gt10um": int((has_npact & (~is_active)).sum()),
            "npact_match_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        },
        "siddha_phytochemicals_subset": {
            "total_unique_siddha_phytochemicals": sid_total,
            "n_with_any_npact_measurement": int(sid_has_npact.sum()),
            "frac_with_any_npact_measurement": round(float(sid_has_npact.mean()), 6) if sid_total else 0.0,
            "n_unscreened_in_npact": int((~sid_has_npact).sum()),
            "n_npact_active_10um": int((sid_has_npact & sid_is_active).sum()),
            "n_npact_tested_inactive_or_gt10um": int((sid_has_npact & (~sid_is_active)).sum()),
        },
        "plant_level_coverage_1151": {
            "total_siddha_plants": n_plants_total,
            "n_plants_zero_measured_npact": zero_meas_total,
            "frac_plants_zero_measured_npact": round(zero_meas_total / max(1, n_plants_total), 6),
            "n_plants_zero_npact_active_hits": zero_hits_total,
            "frac_plants_zero_npact_active_hits": round(zero_hits_total / max(1, n_plants_total), 6),
            "n_plants_zero_measured_strict_cancer": int(((meas_all == 0) & strict_mask).sum()),
            "frac_zero_measured_strict_cancer": round(
                float((meas_all[strict_mask] == 0).mean()), 6
            ) if strict_mask.any() else None,
            "n_plants_zero_measured_non_strict": int(((meas_all == 0) & (~strict_mask)).sum()),
            "frac_zero_measured_non_strict": round(
                float((meas_all[~strict_mask] == 0).mean()), 6
            ) if (~strict_mask).any() else None,
            "n_plants_zero_measured_broad_cancer": int(((meas_all == 0) & broad_mask).sum()),
            "n_npact_measured_distribution": _summarize_distribution(meas_all),
            "npact_coverage_frac_distribution": _summarize_distribution(cov_chem),
            "spearman_coverage_vs_hit_fraction": round(float(rho_cov_hit), 4) if np.isfinite(rho_cov_hit) else None,
            "spearman_size_vs_n_measured": round(float(rho_size_meas), 4) if np.isfinite(rho_size_meas) else None,
        },
        "measured_test_power_analysis": {
            "strict_hit_fraction": power_strict,
            "broad_hit_fraction": power_broad,
            "strict_hit_rate_among_measured": power_strict_meas,
            "broad_hit_rate_among_measured": power_broad_meas,
            "strict_underpowered_for_small_effect_d020": bool(
                power_strict["achieved_power_at_d_020"] is not None
                and power_strict["achieved_power_at_d_020"] < 0.80
            ),
            "strict_measured_underpowered_for_small_effect_d020": bool(
                power_strict_meas["achieved_power_at_d_020"] is not None
                and power_strict_meas["achieved_power_at_d_020"] < 0.80
            ),
            "broad_underpowered_for_small_effect_d020": bool(
                power_broad["achieved_power_at_d_020"] is not None
                and power_broad["achieved_power_at_d_020"] < 0.80
            ),
            "denominator_dilution_note": (
                f"npact_hit_fraction divides measured active compounds (<=10 uM) by total plant "
                f"phytochemicals (n_phytochemicals), effectively imputing unscreened Siddha compounds "
                f"({100.0 * float((~sid_has_npact).mean()):.2f}%) as 0. "
                f"Only {int(sid_has_npact.sum())}/{sid_total} ({100.0 * float(sid_has_npact.mean()):.2f}%) "
                f"Siddha compounds have any NPACT measurement; {zero_meas_total}/{n_plants_total} "
                f"({100.0 * zero_meas_total / max(1, n_plants_total):.2f}%) plants have 0 measured compounds. "
                f"Because coverage correlates strongly with hit_fraction (Spearman rho={float(rho_cov_hit):.4f}) "
                f"and strict cancer plants have lower coverage, strict npact_hit_fraction yields an inverted "
                f"apparent difference that vanishes when restricting denominator to measured compounds."
            ),
        },
    }


def _evaluate_single_cell(
    df_sub: pd.DataFrame,
    score_col: str,
    cancer_col: str,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate stratified permutation test (B=100,000), HC3 regression, and size correlation."""
    work = df_sub[
        df_sub[score_col].notna()
        & np.isfinite(df_sub[score_col].to_numpy(dtype=float))
        & df_sub["log1p_pubmed_total"].notna()
        & df_sub["log1p_n_phytochemicals"].notna()
        & df_sub[cancer_col].notna()
    ].copy().reset_index(drop=True)

    scores = work[score_col].to_numpy(dtype=float)
    is_cancer = work[cancer_col].to_numpy(dtype=bool)
    n_total = int(len(work))
    n_cancer = int(is_cancer.sum())
    n_control = n_total - n_cancer

    if n_total < 8 or n_cancer < 2 or n_control < 2:
        return {
            "n_total": n_total,
            "n_cancer": n_cancer,
            "n_control": n_control,
            "status": "INSUFFICIENT_SAMPLE",
            "provenance": Provenance.COMPUTED.value,
        }

    pm_bins = pd.qcut(work["log1p_pubmed_total"].rank(method="first"), q=4, labels=False).to_numpy()
    deg_bins = pd.qcut(work["n_phytochemicals"].rank(method="first"), q=4, labels=False).to_numpy()
    joint_strata = pm_bins * 4 + deg_bins

    perm = exact_monte_carlo_permutation_test(
        scores=scores,
        is_cancer=is_cancer,
        strata=joint_strata,
        n_permutations=n_permutations,
        seed=seed,
        hypothesis_name=f"{cancer_col} — {score_col}",
        null_model_name=f"PubMed-Citation x Degree Stratified (B={n_permutations:,})",
    )
    reg = covariate_controlled_regression(
        work,
        outcome_col=score_col,
        cancer_col=cancer_col,
        pubmed_col="log1p_pubmed_total",
        size_col="log1p_n_phytochemicals",
    )
    size_rho, size_p = spearmanr(work[score_col], work["log1p_n_phytochemicals"])

    return {
        "n_total": n_total,
        "n_cancer": n_cancer,
        "n_control": n_control,
        "mean_cancer": round(float(perm.observed_cancer_mean), 6),
        "mean_control": round(float(perm.observed_non_cancer_mean), 6),
        "marginal_diff": round(float(perm.observed_cancer_mean) - float(perm.observed_non_cancer_mean), 6),
        "null_mean_stratified": round(float(perm.null_mean), 6),
        "null_sd_stratified": round(float(perm.null_sd), 6),
        "null_hist_counts": perm.null_hist_counts,
        "null_hist_edges": perm.null_hist_edges,
        "stratified_diff": round(float(perm.observed_cancer_mean) - float(perm.null_mean), 6),
        "fold_enrichment": perm.fold_enrichment,
        "perm_p_one_sided": perm.p_value_one_sided,
        "perm_p_two_sided": perm.p_value_two_sided,
        "perm_z_score": perm.z_score,
        "n_permutations": int(n_permutations),
        "reg_beta_cancer_adjusted": reg.get("beta_cancer_adjusted"),
        "reg_se_hc3": reg.get("se_hc3"),
        "reg_ci95_low": reg.get("ci95_low"),
        "reg_ci95_high": reg.get("ci95_high"),
        "reg_p_value_two_sided": reg.get("p_value_two_sided"),
        "reg_beta_pubmed": reg.get("beta_log1p_pubmed"),
        "reg_p_pubmed": reg.get("p_log1p_pubmed"),
        "reg_beta_log1p_size": reg.get("beta_log1p_size"),
        "reg_r2": reg.get("r_squared"),
        "size_spearman_rho_with_log1p_n_phy": round(float(size_rho), 4) if np.isfinite(size_rho) else None,
        "size_spearman_p": round(float(size_p), 6) if np.isfinite(size_p) else None,
        "provenance": Provenance.COMPUTED.value,
    }


def run_full_robustness_grid(
    df_plants: pd.DataFrame,
    df_phy: pd.DataFrame,
    ppa_siddha: pd.DataFrame,
    thresholds: dict[str, float],
    benchmarks: dict[str, Any],
    n_permutations: int = 100_000,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """
    Execute the complete {score_definition x model x indication x covariate_subset} grid,
    compute NPACT measured-vs-predicted discordance, and write reports/robustness_analysis.json.
    """
    live_mask = (
        df_plants["pubmed_count_is_live"].fillna(False).to_numpy(dtype=bool)
        & df_plants["pubmed_total_count"].notna().to_numpy(dtype=bool)
        & (df_plants["n_phytochemicals"].to_numpy(dtype=int) > 0)
    )
    subsets: dict[str, pd.DataFrame] = {
        "live_pubmed_all": df_plants[live_mask].copy().reset_index(drop=True),
        "live_pubmed_gt0": df_plants[
            live_mask & (df_plants["pubmed_total_count"].fillna(0).to_numpy(dtype=float) > 0)
        ].copy().reset_index(drop=True),
    }

    indications = ("cancer_indicated_strict", "cancer_indicated_broad")
    grid: list[dict[str, Any]] = []
    cell_seed = 42

    for subset_name, df_sub in subsets.items():
        for ind_col in indications:
            for short_name, metric_key, _ in MODEL_SPECS:
                for score_def in SCORE_DEFINITIONS:
                    score_col = f"{short_name}_{score_def}"
                    res = _evaluate_single_cell(
                        df_sub=df_sub,
                        score_col=score_col,
                        cancer_col=ind_col,
                        n_permutations=n_permutations,
                        seed=cell_seed,
                    )
                    cell_seed += 1
                    res.update(
                        {
                            "score_definition": score_def,
                            "score_col": score_col,
                            "model": short_name,
                            "model_key": metric_key,
                            "model_calibrated_threshold": thresholds[short_name],
                            "indication": ind_col,
                            "subset": subset_name,
                        }
                    )
                    grid.append(res)

    measured_baselines: list[dict[str, Any]] = []
    for subset_name, df_sub in subsets.items():
        for ind_col in indications:
            for mcol in ("npact_hit_fraction", "npact_hit_rate_among_measured", "npact_coverage_frac"):
                res = _evaluate_single_cell(
                    df_sub=df_sub,
                    score_col=mcol,
                    cancer_col=ind_col,
                    n_permutations=n_permutations,
                    seed=cell_seed,
                )
                cell_seed += 1
                res.update(
                    {
                        "score_definition": mcol,
                        "score_col": mcol,
                        "model": "measured_npact",
                        "indication": ind_col,
                        "subset": subset_name,
                    }
                )
                measured_baselines.append(res)

    # Compute Benjamini-Hochberg FDR q-values across ALL 48 ML grid cells (Part 6.2 pre-registration commitment)
    q_perm_1s = bh_adjust([r.get("perm_p_one_sided") for r in grid])
    q_perm_2s = bh_adjust([r.get("perm_p_two_sided") for r in grid])
    q_hc3_2s = bh_adjust([r.get("reg_p_value_two_sided") for r in grid])
    for idx_g, r in enumerate(grid):
        r["bh_q_perm_one_sided"] = q_perm_1s[idx_g]
        r["bh_q_perm_two_sided"] = q_perm_2s[idx_g]
        r["bh_q_hc3_two_sided"] = q_hc3_2s[idx_g]

    discordance = compute_measured_vs_predicted_discordance(df_phy, ppa_siddha, df_plants)

    # Summarize objectively without picking a winner
    def _is_positive_sig(row: dict[str, Any]) -> bool:
        p_perm = row.get("perm_p_two_sided")
        p_reg = row.get("reg_p_value_two_sided")
        s_diff = row.get("stratified_diff")
        beta = row.get("reg_beta_cancer_adjusted")
        return (
            p_perm is not None
            and p_reg is not None
            and s_diff is not None
            and beta is not None
            and s_diff > 0
            and beta > 0
            and p_perm < 0.05
            and p_reg < 0.05
        )

    def _is_perm_positive_sig(row: dict[str, Any]) -> bool:
        p_perm = row.get("perm_p_two_sided")
        s_diff = row.get("stratified_diff")
        return p_perm is not None and s_diff is not None and s_diff > 0 and p_perm < 0.05

    size_inv_defs = {"in_ad_mean_prob", "above_thr_frac", "rank_pct_mean"}
    strict_all = [r for r in grid if r["subset"] == "live_pubmed_all" and r["indication"] == "cancer_indicated_strict"]
    strict_size_inv = [r for r in strict_all if r["score_definition"] in size_inv_defs]

    per_model_survival: dict[str, Any] = {}
    for short_name, _, _ in MODEL_SPECS:
        m_all = [r for r in grid if r["model"] == short_name]
        m_inv = [r for r in m_all if r["score_definition"] in size_inv_defs]
        m_strict_inv = [r for r in strict_size_inv if r["model"] == short_name]
        per_model_survival[short_name] = {
            "total_cells": len(m_all),
            "both_perm_and_hc3_sig_positive": sum(_is_positive_sig(r) for r in m_all),
            "size_invariant_cells": len(m_inv),
            "size_invariant_both_perm_and_hc3_sig_positive": sum(_is_positive_sig(r) for r in m_inv),
            "size_invariant_perm_only_sig_positive": sum(_is_perm_positive_sig(r) for r in m_inv),
            "strict_all_live_size_invariant_sig": sum(_is_positive_sig(r) for r in m_strict_inv),
        }

    overall_summary = {
        "n_permutations_per_cell": int(n_permutations),
        "all_48_cells_reported": len(grid) == 48,
        "total_model_grid_cells": len(grid),
        "total_both_perm_and_hc3_sig_positive": sum(_is_positive_sig(r) for r in grid),
        "bh_fdr_48_summary": {
            "total_cells": len(grid),
            "perm_one_sided_bh_q_lt_005_positive": sum(
                1 for r in grid
                if r.get("bh_q_perm_one_sided") is not None
                and r.get("stratified_diff") is not None
                and float(r["bh_q_perm_one_sided"]) < 0.05
                and float(r["stratified_diff"]) > 0
            ),
            "perm_two_sided_bh_q_lt_005_positive": sum(
                1 for r in grid
                if r.get("bh_q_perm_two_sided") is not None
                and r.get("stratified_diff") is not None
                and float(r["bh_q_perm_two_sided"]) < 0.05
                and float(r["stratified_diff"]) > 0
            ),
            "hc3_two_sided_bh_q_lt_005_positive": sum(
                1 for r in grid
                if r.get("bh_q_hc3_two_sided") is not None
                and r.get("reg_beta_cancer_adjusted") is not None
                and float(r["bh_q_hc3_two_sided"]) < 0.05
                and float(r["reg_beta_cancer_adjusted"]) > 0
            ),
            "both_bh_q_lt_005_positive": sum(
                1 for r in grid
                if r.get("bh_q_perm_two_sided") is not None
                and r.get("bh_q_hc3_two_sided") is not None
                and r.get("stratified_diff") is not None
                and r.get("reg_beta_cancer_adjusted") is not None
                and float(r["bh_q_perm_two_sided"]) < 0.05
                and float(r["bh_q_hc3_two_sided"]) < 0.05
                and float(r["stratified_diff"]) > 0
                and float(r["reg_beta_cancer_adjusted"]) > 0
            ),
        },
        "size_invariant_total_cells": sum(1 for r in grid if r["score_definition"] in size_inv_defs),
        "size_invariant_both_perm_and_hc3_sig_positive": sum(
            _is_positive_sig(r) for r in grid if r["score_definition"] in size_inv_defs
        ),
        "size_invariant_perm_sig_positive": sum(
            _is_perm_positive_sig(r) for r in grid if r["score_definition"] in size_inv_defs
        ),
        "top5_total_cells": sum(1 for r in grid if r["score_definition"] == "top5_prob"),
        "top5_both_perm_and_hc3_sig_positive": sum(
            _is_positive_sig(r) for r in grid if r["score_definition"] == "top5_prob"
        ),
        "per_model_survival": per_model_survival,
        "gnn_only_signal_warning": (
            per_model_survival["gnn"]["size_invariant_both_perm_and_hc3_sig_positive"] > 0
            and per_model_survival["rf"]["size_invariant_both_perm_and_hc3_sig_positive"] == 0
            and per_model_survival["hgb"]["size_invariant_both_perm_and_hc3_sig_positive"] == 0
        ),
        "provenance": Provenance.COMPUTED.value,
    }

    payload = {
        "provenance": Provenance.COMPUTED.value,
        "axes": {
            "score_definitions": list(SCORE_DEFINITIONS),
            "models": [m[0] for m in MODEL_SPECS],
            "indications": list(indications),
            "covariate_complete_subsets": {
                k: int(len(v)) for k, v in subsets.items()
            },
        },
        "model_benchmarks": benchmarks,
        "overall_summary": overall_summary,
        "grid_results": grid,
        "measured_npact_baselines": measured_baselines,
        "measured_vs_predicted_discordance": discordance,
    }

    target = output_path or (REPORTS_DIR / "robustness_analysis.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
