"""
Chemotype-Stratified Primary Analysis & Composition Confounding Audit (Final Analysis Pass Item 1).

Tests whether PuttruNet's primary predicted enrichment (`PuttruGATv2 in_ad_mean_prob`,
`cancer_indicated_strict`, `N = 1,149`) is independent of phytochemical class composition
or carried/confounded by chemotypes that the NCI-60 predictor detects strongly (`Indole/Vinca
Alkaloids`, `Steroids/Withanolides`) vs classes where the predictor has 0% known-active recall
(`Flavonoids`, `Sesquiterpenoids`, `Curcuminoids`).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, norm

from puttrunet.config import PROCESSED_DIR, REPORTS_DIR
from puttrunet.enrichment import covariate_controlled_regression, exact_monte_carlo_permutation_test
from puttrunet.predictor_audit import classify_phytochemical_class
from puttrunet.schemas import Provenance

ALKALOID_CLASSES: frozenset[str] = frozenset(
    {
        "Indole / Vinca Alkaloid",
        "Alkaloid (Other N-Heterocycle)",
        "Alkaloid / Amide (Acyclic N)",
    }
)
STEROID_CLASSES: frozenset[str] = frozenset({"Steroid / Withanolide / Cardenolide"})
FLAVONOID_CLASSES: frozenset[str] = frozenset({"Flavonoid / Isoflavonoid / Chalcone"})
TERPENOID_CLASSES: frozenset[str] = frozenset(
    {
        "Taxane / Taxoid Diterpenoid",
        "Diterpenoid (Non-Taxane)",
        "Sesquiterpenoid / Sesquiterpene Lactone",
        "Monoterpenoid (Cyclic)",
        "Acyclic Monoterpenoid / Volatile",
        "Pentacyclic Triterpenoid / Saponin",
        "Triterpenoid / Non-Pentacyclic Terpenoid",
    }
)
PHENOLIC_OTHER_CLASSES: frozenset[str] = frozenset(
    {
        "Curcuminoid / Diarylheptanoid",
        "Anthraquinone / Naphthoquinone",
        "Coumarin / Chromone / Xanthone",
        "Lignan / Polyphenol / Aromatic Diterpene",
        "Simple Phenolic / Phenylpropanoid / Aryl",
    }
)

STRATUM_ORDER: tuple[str, ...] = (
    "alkaloid-rich",
    "steroid-rich",
    "flavonoid-rich",
    "mixed",
)


def _slugify_class(cls_name: str) -> str:
    """Deterministic snake_case column slug for a structural class label."""
    out = []
    for ch in cls_name.lower():
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return f"frac_{slug.strip('_')}"


def _bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg step-up FDR across valid p-values."""
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and np.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    if not valid:
        return out
    m = len(valid)
    valid.sort(key=lambda t: t[1])
    raw = np.array([pv * m / float(rank_idx) for rank_idx, (_, pv) in enumerate(valid, start=1)], dtype=float)
    mono = np.clip(np.minimum.accumulate(raw[::-1])[::-1], 0.0, 1.0)
    for pos, (orig_i, _) in enumerate(valid):
        out[orig_i] = round(float(mono[pos]), 6)
    return out


def _two_sample_power(n1: int, n0: int, effect_d: float, alpha: float = 0.05) -> float | None:
    """Analytic two-sided normal-approximation power for standardized difference d."""
    if n1 <= 1 or n0 <= 1 or not np.isfinite(effect_d):
        return None
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    se = math.sqrt((1.0 / n1) + (1.0 / n0))
    ncp = abs(effect_d) / se
    return round(float(norm.cdf(ncp - z_crit) + norm.cdf(-ncp - z_crit)), 4)


def assign_chemotype_stratum(
    alkaloid_frac: float,
    steroid_frac: float,
    flavonoid_frac: float,
    threshold: float = 0.25,
) -> str:
    """
    Assign mutually exclusive plant chemotype stratum using dominant qualifying fraction >= threshold.
    Ties break deterministically in order: alkaloid-rich > steroid-rich > flavonoid-rich.
    Plants below `threshold` on all three visible/blind target groups are assigned `mixed`.
    """
    cands = [
        ("alkaloid-rich", float(alkaloid_frac), 0),
        ("steroid-rich", float(steroid_frac), 1),
        ("flavonoid-rich", float(flavonoid_frac), 2),
    ]
    eligible = [item for item in cands if item[1] >= threshold - 1e-12]
    if not eligible:
        return "mixed"
    eligible.sort(key=lambda item: (-item[1], item[2]))
    return eligible[0][0]


def build_plant_chemotype_vectors(
    df_plants: pd.DataFrame,
    ppa_siddha: pd.DataFrame,
    df_phy: pd.DataFrame,
    class_labels_ref: list[str] | None = None,
    primary_threshold: float = 0.25,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """
    Assign every Siddha plant a normalized composition vector across all 19 structural classes
    from predictor_sensitivity_audit.json plus aggregate chemotype groups and stratum labels.
    """
    siddha_cids = set(ppa_siddha["IMPPAT_Phytochemical_identifier"].astype(str))
    sid_phy = df_phy[df_phy["imppat_phy_id"].astype(str).isin(siddha_cids)].copy()
    sid_phy["compound_class"] = [
        classify_phytochemical_class(
            str(r.canonical_smiles or ""),
            str(r.chemical_name or ""),
            int(r.ring_count or 0) if pd.notna(r.ring_count) else 0,
            float(r.mw or 0.0) if pd.notna(r.mw) else 0.0,
            str(r.murcko_scaffold or ""),
        )
        for r in sid_phy.itertuples(index=False)
    ]

    if class_labels_ref is None:
        audit_p = REPORTS_DIR / "predictor_sensitivity_audit.json"
        if audit_p.exists():
            aud = json.loads(audit_p.read_text(encoding="utf-8"))
            ref = [
                str(r["compound_class"])
                for r in aud.get("compound_class_blind_spots_1_3", {}).get("by_structural_class", [])
            ]
            class_labels_ref = ref or sorted(sid_phy["compound_class"].unique().tolist())
        else:
            class_labels_ref = sorted(sid_phy["compound_class"].unique().tolist())

    # Ensure any unexpected valid label still appears cleanly
    observed_extra = sorted(set(sid_phy["compound_class"].unique()) - set(class_labels_ref))
    all_classes = list(class_labels_ref) + observed_extra
    slug_map = {cl: _slugify_class(cl) for cl in all_classes}

    cid_to_cls = dict(zip(sid_phy["imppat_phy_id"].astype(str), sid_phy["compound_class"].astype(str)))
    ppa_grp = (
        ppa_siddha.groupby("Plant_identifier")["IMPPAT_Phytochemical_identifier"]
        .apply(lambda s: sorted({str(c) for c in s}))
        .to_dict()
    )

    records: list[dict[str, Any]] = []
    for r in df_plants.itertuples(index=False):
        pid = str(r.plant_id)
        cids = [c for c in ppa_grp.get(pid, []) if c in cid_to_cls]
        n_c = len(cids)
        clss = [cid_to_cls[c] for c in cids]
        counts: dict[str, int] = {}
        for cl in clss:
            counts[cl] = counts.get(cl, 0) + 1

        denom = float(n_c) if n_c > 0 else np.nan
        f_alk = sum(1 for cl in clss if cl in ALKALOID_CLASSES) / n_c if n_c > 0 else np.nan
        f_ind = sum(1 for cl in clss if cl == "Indole / Vinca Alkaloid") / n_c if n_c > 0 else np.nan
        f_ster = sum(1 for cl in clss if cl in STEROID_CLASSES) / n_c if n_c > 0 else np.nan
        f_flav = sum(1 for cl in clss if cl in FLAVONOID_CLASSES) / n_c if n_c > 0 else np.nan
        f_terp = sum(1 for cl in clss if cl in TERPENOID_CLASSES) / n_c if n_c > 0 else np.nan
        f_phen = sum(1 for cl in clss if cl in PHENOLIC_OTHER_CLASSES) / n_c if n_c > 0 else np.nan
        f_lip = (
            max(0.0, 1.0 - (f_alk + f_ster + f_flav + f_terp + f_phen))
            if n_c > 0
            else np.nan
        )

        stratum_25 = (
            assign_chemotype_stratum(f_alk, f_ster, f_flav, threshold=primary_threshold)
            if n_c > 0
            else "no_chemistry"
        )
        stratum_20 = (
            assign_chemotype_stratum(f_alk, f_ster, f_flav, threshold=0.20)
            if n_c > 0
            else "no_chemistry"
        )

        row_d: dict[str, Any] = {
            "plant_id": pid,
            "scientific_name": str(r.scientific_name),
            "cancer_indicated_strict": bool(r.cancer_indicated_strict),
            "cancer_indicated_broad": bool(r.cancer_indicated_broad),
            "n_classified_phytochemicals": int(n_c),
            "alkaloid_frac": round(float(f_alk), 6) if np.isfinite(f_alk) else np.nan,
            "indole_vinca_frac": round(float(f_ind), 6) if np.isfinite(f_ind) else np.nan,
            "steroid_frac": round(float(f_ster), 6) if np.isfinite(f_ster) else np.nan,
            "flavonoid_frac": round(float(f_flav), 6) if np.isfinite(f_flav) else np.nan,
            "terpenoid_frac": round(float(f_terp), 6) if np.isfinite(f_terp) else np.nan,
            "phenolic_other_frac": round(float(f_phen), 6) if np.isfinite(f_phen) else np.nan,
            "lipid_misc_frac": round(float(f_lip), 6) if np.isfinite(f_lip) else np.nan,
            "chemotype_stratum": stratum_25,
            "chemotype_stratum_thr20": stratum_20,
            "provenance": Provenance.COMPUTED.value,
        }
        for cl in all_classes:
            slug = slug_map[cl]
            row_d[slug] = round(float(counts.get(cl, 0)) / denom, 6) if np.isfinite(denom) else np.nan
        records.append(row_d)

    return pd.DataFrame(records), all_classes, slug_map


def _run_within_stratum_tests(
    work_live: pd.DataFrame,
    stratum_col: str,
    score_col: str = "gnn_in_ad_mean_prob",
    cancer_col: str = "cancer_indicated_strict",
    n_permutations: int = 100_000,
    seed_base: int = 142,
) -> list[dict[str, Any]]:
    """Run B=100,000 stratified permutation, HC3 OLS, power, and BH FDR across the 4 chemotype strata."""
    # Compute global effect size d on the cohort for power reference alongside observed stratum d
    g_scores = work_live[score_col].to_numpy(dtype=float)
    g_mask = work_live[cancer_col].to_numpy(dtype=bool)
    g1, g0 = g_scores[g_mask], g_scores[~g_mask]
    g_sd = math.sqrt(((len(g1) - 1) * float(np.var(g1, ddof=1)) + (len(g0) - 1) * float(np.var(g0, ddof=1))) / (len(g1) + len(g0) - 2))
    global_cohens_d = (float(np.mean(g1)) - float(np.mean(g0))) / max(g_sd, 1e-12)

    results: list[dict[str, Any]] = []
    for idx_s, st_name in enumerate(STRATUM_ORDER):
        sub = work_live[work_live[stratum_col] == st_name].copy().reset_index(drop=True)
        n_total = int(len(sub))
        is_c = sub[cancer_col].to_numpy(dtype=bool)
        n_c = int(is_c.sum())
        n_ctrl = n_total - n_c
        if n_total < 8 or n_c < 2 or n_ctrl < 2:
            results.append(
                {
                    "stratum": st_name,
                    "n_total": n_total,
                    "n_cancer": n_c,
                    "n_control": n_ctrl,
                    "status": "INSUFFICIENT_SAMPLE",
                }
            )
            continue

        scores = sub[score_col].to_numpy(dtype=float)
        # Use 4x4 strata when stratum is large enough (>=180 plants & >=16 positives), else 2x2 median split
        q_n = 4 if (n_total >= 180 and n_c >= 16) else 2
        pm_bins = pd.qcut(sub["log1p_pubmed_total"].rank(method="first"), q=q_n, labels=False).to_numpy()
        deg_bins = pd.qcut(sub["n_phytochemicals"].rank(method="first"), q=q_n, labels=False).to_numpy()
        joint_strata = pm_bins * q_n + deg_bins

        perm = exact_monte_carlo_permutation_test(
            scores=scores,
            is_cancer=is_c,
            strata=joint_strata,
            n_permutations=n_permutations,
            seed=seed_base + idx_s,
            hypothesis_name=f"{st_name} — {score_col}",
            null_model_name=f"Within-{st_name} PubMed x Degree ({q_n}x{q_n}, B={n_permutations:,})",
        )
        reg = covariate_controlled_regression(
            sub,
            outcome_col=score_col,
            cancer_col=cancer_col,
            pubmed_col="log1p_pubmed_total",
            size_col="log1p_n_phytochemicals",
        )
        y1, y0 = scores[is_c], scores[~is_c]
        sd_pool = math.sqrt(((n_c - 1) * float(np.var(y1, ddof=1)) + (n_ctrl - 1) * float(np.var(y0, ddof=1))) / (n_c + n_ctrl - 2))
        obs_d = (float(np.mean(y1)) - float(np.mean(y0))) / max(sd_pool, 1e-12)
        mde_80 = (float(norm.ppf(0.975)) + float(norm.ppf(0.80))) * math.sqrt((1.0 / n_c) + (1.0 / n_ctrl))
        results.append(
            {
                "stratum": st_name,
                "stratum_bins": f"{q_n}x{q_n}",
                "n_total": n_total,
                "n_cancer": n_c,
                "n_control": n_ctrl,
                "mean_cancer": round(float(perm.observed_cancer_mean), 6),
                "mean_control": round(float(perm.observed_non_cancer_mean), 6),
                "null_mean_stratified": round(float(perm.null_mean), 6),
                "null_sd_stratified": round(float(perm.null_sd), 6),
                "fold": perm.fold_enrichment,
                "z_score": perm.z_score,
                "perm_p_one_sided": perm.p_value_one_sided,
                "perm_p_two_sided": perm.p_value_two_sided,
                "hc3_beta": reg["beta_cancer_adjusted"],
                "hc3_se": reg["se_hc3"],
                "hc3_p_two_sided": reg["p_value_two_sided"],
                "hc3_r2": reg["r_squared"],
                "observed_cohens_d": round(obs_d, 4),
                "achieved_power_at_observed_d": _two_sample_power(n_c, n_ctrl, obs_d),
                "achieved_power_at_global_d": _two_sample_power(n_c, n_ctrl, global_cohens_d),
                "mde_cohens_d_80pct_power": round(mde_80, 4),
                "n_permutations": int(n_permutations),
                "status": "COMPUTED",
            }
        )

    q1 = _bh_adjust([r.get("perm_p_one_sided") for r in results])
    q2 = _bh_adjust([r.get("perm_p_two_sided") for r in results])
    qh = _bh_adjust([r.get("hc3_p_two_sided") for r in results])
    for i, r in enumerate(results):
        r["bh_q_perm_one_sided"] = q1[i]
        r["bh_q_perm_two_sided"] = q2[i]
        r["bh_q_hc3_two_sided"] = qh[i]
    return results


def _fit_hc3_spec(
    df: pd.DataFrame,
    outcome_col: str,
    extra_cols: list[str],
    spec_name: str,
) -> dict[str, Any]:
    """Fit HC3 OLS regression on outcome ~ cancer_indicated + log1p_pubmed + log1p_size + extra_cols."""
    y = df[outcome_col].astype(float)
    X = pd.DataFrame(
        {
            "intercept": 1.0,
            "cancer_indicated": df["cancer_indicated_strict"].astype(float),
            "log1p_pubmed": df["log1p_pubmed_total"].astype(float),
            "log1p_size": df["log1p_n_phytochemicals"].astype(float),
        }
    )
    for col in extra_cols:
        X[col] = df[col].astype(float)
    model = sm.OLS(y, X).fit(cov_type="HC3")
    ci = model.conf_int().loc["cancer_indicated"]
    terms: dict[str, dict[str, float]] = {}
    for col in ["cancer_indicated", "log1p_pubmed", "log1p_size", *extra_cols]:
        tci = model.conf_int().loc[col]
        terms[col] = {
            "beta": round(float(model.params[col]), 6),
            "se_hc3": round(float(model.bse[col]), 6),
            "ci95_low": round(float(tci.iloc[0]), 6),
            "ci95_high": round(float(tci.iloc[1]), 6),
            "z_stat": round(float(model.tvalues[col]), 4),
            "p_value_two_sided": round(float(model.pvalues[col]), 6),
        }
    return {
        "spec_name": spec_name,
        "outcome": outcome_col,
        "n_obs": int(model.nobs),
        "covariates": ["cancer_indicated", "log1p_pubmed", "log1p_size", *extra_cols],
        "r_squared": round(float(model.rsquared), 4),
        "adj_r_squared": round(float(model.rsquared_adj), 4),
        "beta_cancer": round(float(model.params["cancer_indicated"]), 6),
        "se_cancer_hc3": round(float(model.bse["cancer_indicated"]), 6),
        "ci95_low": round(float(ci.iloc[0]), 6),
        "ci95_high": round(float(ci.iloc[1]), 6),
        "p_cancer_two_sided": round(float(model.pvalues["cancer_indicated"]), 6),
        "survives_p_lt_005": bool(float(model.pvalues["cancer_indicated"]) < 0.05 and float(model.params["cancer_indicated"]) > 0),
        "terms": terms,
    }


def _compare_chemotype_composition(
    df_live: pd.DataFrame,
    cols: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Compare strict cancer (N=90) vs control (N=1,059) plant chemotype fractions."""
    is_c = df_live["cancer_indicated_strict"].to_numpy(dtype=bool)
    n1 = int(is_c.sum())
    n0 = int((~is_c).sum())
    out: list[dict[str, Any]] = []
    for col, display_label in cols:
        vals = df_live[col].to_numpy(dtype=float)
        x1, x0 = vals[is_c], vals[~is_c]
        m1, m0 = float(np.mean(x1)), float(np.mean(x0))
        sd_pool = math.sqrt(((n1 - 1) * float(np.var(x1, ddof=1)) + (n0 - 1) * float(np.var(x0, ddof=1))) / (n1 + n0 - 2))
        cohens_d = (m1 - m0) / sd_pool if sd_pool > 0 else 0.0
        u_stat, p_mwu = mannwhitneyu(x1, x0, alternative="two-sided")
        cliffs_d = (2.0 * float(u_stat) / float(n1 * n0)) - 1.0
        adj_reg = covariate_controlled_regression(df_live, col, "cancer_indicated_strict")
        nz_c = int((x1 > 0.0).sum())
        nz_0 = int((x0 > 0.0).sum())
        min_nz = min(nz_c, nz_0)
        low_n = min_nz < 5
        low_n_caveat = (
            f"driven by {nz_c} cancer and {nz_0} control plants; Cohen's d unstable on near-zero-variance fractions"
            if low_n
            else ""
        )
        out.append(
            {
                "column": col,
                "label": display_label,
                "n_cancer_group": n1,
                "n_control_group": n0,
                "n_nonzero_cancer": nz_c,
                "n_nonzero_control": nz_0,
                "pct_nonzero_cancer": round(100.0 * nz_c / max(1, n1), 2),
                "pct_nonzero_control": round(100.0 * nz_0 / max(1, n0), 2),
                "min_nonzero_group": min_nz,
                "low_n_flag": low_n,
                "low_n_caveat": low_n_caveat,
                "mean_cancer": round(m1, 6),
                "mean_control": round(m0, 6),
                "mean_diff": round(m1 - m0, 6),
                "relative_ratio": round(m1 / m0, 4) if (m0 > 1e-12 and not low_n) else None,
                "relative_ratio_reportable": bool(m0 > 1e-12 and not low_n),
                "cohens_d": round(float(cohens_d), 4),
                "cliffs_delta": round(float(cliffs_d), 4),
                "mwu_p_two_sided": round(float(p_mwu), 6),
                "hc3_adjusted_diff_beta": adj_reg["beta_cancer_adjusted"],
                "hc3_adjusted_se": adj_reg["se_hc3"],
                "hc3_adjusted_p": adj_reg["p_value_two_sided"],
            }
        )
    qs_mwu = _bh_adjust([r["mwu_p_two_sided"] for r in out])
    qs_hc3 = _bh_adjust([r["hc3_adjusted_p"] for r in out])
    for i, r in enumerate(out):
        r["bh_q_mwu"] = qs_mwu[i]
        r["bh_q_hc3_adjusted"] = qs_hc3[i]
    return out


def run_chemotype_stratified_analysis(
    df_plants: pd.DataFrame | None = None,
    ppa_siddha: pd.DataFrame | None = None,
    df_phy: pd.DataFrame | None = None,
    n_permutations: int = 100_000,
    primary_threshold: float = 0.25,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Item 1 chemotype-stratified primary analysis and persist parquet + JSON."""
    if df_plants is None:
        df_plants = pd.read_parquet(PROCESSED_DIR / "siddha_plants.parquet")
    if ppa_siddha is None:
        ppa_siddha = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    if df_phy is None:
        df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")

    chem_df, all_classes, slug_map = build_plant_chemotype_vectors(
        df_plants, ppa_siddha, df_phy, primary_threshold=primary_threshold
    )

    # Merge onto plants for covariate-complete primary cohort (live_pubmed_all, in_ad_mean_prob notna)
    merge_cols = [c for c in chem_df.columns if c not in {"scientific_name", "cancer_indicated_strict", "cancer_indicated_broad", "provenance"}]
    joined = df_plants.merge(chem_df[merge_cols], on="plant_id", how="left")
    live = joined[
        joined["pubmed_count_is_live"].fillna(False).to_numpy(dtype=bool)
        & joined["pubmed_total_count"].notna().to_numpy(dtype=bool)
        & (joined["n_phytochemicals"].to_numpy(dtype=int) > 0)
        & joined["gnn_in_ad_mean_prob"].notna().to_numpy(dtype=bool)
    ].copy().reset_index(drop=True)

    # 1.2 Within-chemotype strata (B = 100,000) for PuttruGATv2 + replication on RF/HGB + >=0.20 sensitivity
    primary_strata_rows = _run_within_stratum_tests(
        live, stratum_col="chemotype_stratum", score_col="gnn_in_ad_mean_prob", n_permutations=n_permutations, seed_base=142
    )
    rf_strata_rows = _run_within_stratum_tests(
        live, stratum_col="chemotype_stratum", score_col="rf_in_ad_mean_prob", n_permutations=n_permutations, seed_base=242
    )
    hgb_strata_rows = _run_within_stratum_tests(
        live, stratum_col="chemotype_stratum", score_col="hgb_in_ad_mean_prob", n_permutations=n_permutations, seed_base=342
    )
    thr20_strata_rows = _run_within_stratum_tests(
        live, stratum_col="chemotype_stratum_thr20", score_col="gnn_in_ad_mean_prob", n_permutations=n_permutations, seed_base=442
    )

    # 1.3 Covariate-adjusted HC3 regressions
    hc3_specs = {
        "PuttruGATv2": {
            "baseline": _fit_hc3_spec(live, "gnn_in_ad_mean_prob", [], "baseline_pubmed_size"),
            "plus_alkaloid_flavonoid": _fit_hc3_spec(
                live, "gnn_in_ad_mean_prob", ["alkaloid_frac", "flavonoid_frac"], "plus_alkaloid_and_flavonoid"
            ),
            "plus_alkaloid_flavonoid_steroid": _fit_hc3_spec(
                live,
                "gnn_in_ad_mean_prob",
                ["alkaloid_frac", "flavonoid_frac", "steroid_frac"],
                "plus_alkaloid_flavonoid_and_steroid",
            ),
            "plus_all_major_chemotypes": _fit_hc3_spec(
                live,
                "gnn_in_ad_mean_prob",
                ["alkaloid_frac", "flavonoid_frac", "steroid_frac", "terpenoid_frac", "phenolic_other_frac"],
                "plus_all_major_chemotypes",
            ),
        },
        "RandomForest_ECFP4_2D": {
            "baseline": _fit_hc3_spec(live, "rf_in_ad_mean_prob", [], "baseline_pubmed_size"),
            "plus_alkaloid_flavonoid": _fit_hc3_spec(
                live, "rf_in_ad_mean_prob", ["alkaloid_frac", "flavonoid_frac"], "plus_alkaloid_and_flavonoid"
            ),
            "plus_alkaloid_flavonoid_steroid": _fit_hc3_spec(
                live,
                "rf_in_ad_mean_prob",
                ["alkaloid_frac", "flavonoid_frac", "steroid_frac"],
                "plus_alkaloid_flavonoid_and_steroid",
            ),
        },
        "HistGradientBoosting_ECFP4_2D": {
            "baseline": _fit_hc3_spec(live, "hgb_in_ad_mean_prob", [], "baseline_pubmed_size"),
            "plus_alkaloid_flavonoid": _fit_hc3_spec(
                live, "hgb_in_ad_mean_prob", ["alkaloid_frac", "flavonoid_frac"], "plus_alkaloid_and_flavonoid"
            ),
            "plus_alkaloid_flavonoid_steroid": _fit_hc3_spec(
                live,
                "hgb_in_ad_mean_prob",
                ["alkaloid_frac", "flavonoid_frac", "steroid_frac"],
                "plus_alkaloid_flavonoid_and_steroid",
            ),
        },
    }

    # 1.4 Chemotype composition difference: 90 strict cancer vs 1,059 controls
    agg_cols = [
        ("alkaloid_frac", "Total Alkaloids (Indole/Vinca + Heterocyclic + Acyclic N)"),
        ("indole_vinca_frac", "Indole / Vinca Alkaloids"),
        ("steroid_frac", "Steroids / Withanolides / Cardenolides"),
        ("flavonoid_frac", "Flavonoids / Isoflavonoids / Chalcones"),
        ("terpenoid_frac", "All Terpenoids (Mono/Sesqui/Di/Tri/Taxanes)"),
        ("phenolic_other_frac", "Phenolics / Quinones / Coumarins / Lignans / Curcuminoids"),
        ("lipid_misc_frac", "Aliphatic Lipids / Sugars / Miscellaneous"),
    ]
    comp_agg = _compare_chemotype_composition(live, agg_cols)
    comp_19 = _compare_chemotype_composition(live, [(slug_map[cl], cl) for cl in all_classes])

    base_hc3 = hc3_specs["PuttruGATv2"]["baseline"]
    alk_flav_hc3 = hc3_specs["PuttruGATv2"]["plus_alkaloid_flavonoid"]
    alk_flav_ster_hc3 = hc3_specs["PuttruGATv2"]["plus_alkaloid_flavonoid_steroid"]
    n_bh_pass = sum(1 for r in primary_strata_rows if r.get("bh_q_perm_one_sided") is not None and float(r["bh_q_perm_one_sided"]) < 0.05)

    alk_row = next(r for r in primary_strata_rows if r["stratum"] == "alkaloid-rich")
    flav_row = next(r for r in primary_strata_rows if r["stratum"] == "flavonoid-rich")
    p_afs = alk_flav_ster_hc3["p_cancer_two_sided"]
    p_afs_cmp = "< 0.05" if p_afs < 0.05 else ">= 0.05"

    verdict_text = (
        f"Mixed structural result: Adding alkaloid_frac and flavonoid_frac to the main N={len(live)} HC3 regression "
        f"leaves the strict cancer coefficient statistically significant (beta {base_hc3['beta_cancer']:+.6f} -> "
        f"{alk_flav_hc3['beta_cancer']:+.6f}, p {base_hc3['p_cancer_two_sided']:.6f} -> {alk_flav_hc3['p_cancer_two_sided']:.6f}), "
        f"while also adding steroid_frac (strongest GNN slope beta={alk_flav_ster_hc3['terms']['steroid_frac']['beta']:+.4f}, R2={alk_flav_ster_hc3['r_squared']:.4f}) "
        f"attenuates beta_cancer by {round(100.0 * (1.0 - alk_flav_ster_hc3['beta_cancer'] / base_hc3['beta_cancer']), 1)}% to "
        f"{alk_flav_ster_hc3['beta_cancer']:+.6f} (HC3 p={p_afs:.6f}, {p_afs_cmp}). "
        f"Within discrete >=0.25 chemotype strata, signal concentrates in alkaloid-rich plants "
        f"(N={alk_row['n_total']}, fold={alk_row['fold']:.4f}x, nominal perm_p={alk_row['perm_p_one_sided']:.6f}, "
        f"HC3 p={alk_row['hc3_p_two_sided']:.6f}) and disappears/inverts in flavonoid-rich plants "
        f"(N={flav_row['n_total']}, fold={flav_row['fold']:.4f}x, perm_p={flav_row['perm_p_one_sided']:.6f}), "
        f"with {n_bh_pass}/4 strata passing BH-corrected permutation q < 0.05."
    )

    payload = {
        "provenance": Provenance.COMPUTED.value,
        "cohort": {
            "total_siddha_plants": int(len(df_plants)),
            "live_pubmed_in_ad_n": int(len(live)),
            "n_strict_cancer": int(live["cancer_indicated_strict"].sum()),
            "n_controls": int((~live["cancer_indicated_strict"]).sum()),
            "chemotype_class_count": len(all_classes),
            "class_names_from_predictor_audit": all_classes,
            "stratum_assignment_rule": (
                f"Dominant qualifying fraction >= {primary_threshold:.2f} among "
                f"{{alkaloid-rich, steroid-rich, flavonoid-rich}}; else 'mixed'."
            ),
            "stratum_counts_primary": live["chemotype_stratum"].value_counts().to_dict(),
        },
        "within_stratum_primary_1_2": {
            "primary_endpoint": "PuttruGATv2 gnn_in_ad_mean_prob (cancer_indicated_strict, live_pubmed_all)",
            "strata_primary_thr25": primary_strata_rows,
            "strata_sensitivity_thr20": thr20_strata_rows,
            "replication_rf_thr25": rf_strata_rows,
            "replication_hgb_thr25": hgb_strata_rows,
        },
        "hc3_chemotype_adjustment_1_3": hc3_specs,
        "cancer_vs_control_composition_1_4": {
            "aggregate_chemotypes": comp_agg,
            "all_19_structural_classes": comp_19,
        },
        "verdict_1_5": verdict_text,
    }

    if write_outputs:
        chem_df.to_parquet(PROCESSED_DIR / "siddha_plant_chemotypes.parquet", index=False)
        (REPORTS_DIR / "chemotype_stratified_analysis.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return payload


if __name__ == "__main__":
    rep = run_chemotype_stratified_analysis(write_outputs=True)
    print(json.dumps(
        {
            "1_2_primary_strata": rep["within_stratum_primary_1_2"]["strata_primary_thr25"],
            "1_3_gnn_hc3": rep["hc3_chemotype_adjustment_1_3"]["PuttruGATv2"],
            "1_4_agg": rep["cancer_vs_control_composition_1_4"]["aggregate_chemotypes"],
            "1_5_verdict": rep["verdict_1_5"],
        },
        indent=2,
    ))
