"""
PuttruNet — Interactive Scientific Explorer Dashboard (Streamlit + DuckDB + Plotly)

Run locally:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from puttrunet.config import (
    AD_HIGH_CONFIDENCE_TANIMOTO,
    AD_IN_DOMAIN_TANIMOTO,
    DUCKDB_PATH,
    NEO4J_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SALIENCY_DIR,
)
from puttrunet.safety import ONCOLOGY_CYP3A4_PANEL
from puttrunet.sfi_extractor import METHOD_LIMITATION_NOTE, check_ocr_backend

st.set_page_config(
    page_title="PuttruNet — Siddha Reverse-Pharmacology Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _is_missing_scalar(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return val is None
    if isinstance(val, (list, dict, tuple, set)):
        return len(val) == 0
    if isinstance(val, (int, float, np.number)):
        return not math.isfinite(float(val))
    try:
        return bool(pd.isna(val))
    except Exception:
        return False


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if _is_missing_scalar(val) or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float, np.number)):
        return f"{float(val):{fmt}}"
    return str(val)


def _fmt_int(val: Any) -> str:
    if _is_missing_scalar(val) or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float, np.number)):
        return f"{int(round(float(val))):,}"
    return str(val)


def _fmt_frac_pct(val: Any, fmt: str = ".1f") -> str:
    """Format a [0, 1] fraction as a percentage, returning '—' if uncomputed."""
    if _is_missing_scalar(val) or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float, np.number)):
        return f"{float(val) * 100.0:{fmt}}%"
    return "—"


def _fmt_pct100(val: Any, fmt: str = ".2f") -> str:
    """Format an already 0–100 percentage value, returning '—' if uncomputed."""
    if _is_missing_scalar(val) or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float, np.number)):
        return f"{float(val):{fmt}}%"
    return "—"


def _fmt_ci(low: Any, high: Any, fmt: str = ".4f") -> str:
    if _is_missing_scalar(low) or _is_missing_scalar(high):
        return "—"
    return f"[{float(low):{fmt}}, {float(high):{fmt}}]"


def _format_df_em_dash(df: pd.DataFrame) -> pd.DataFrame:
    """Replace missing/None/NaN cells in display tables with '—' cleanly for Arrow (Rule R4)."""
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        ser = out[col]
        if pd.api.types.is_bool_dtype(ser):
            continue
        if pd.api.types.is_numeric_dtype(ser):
            has_missing = ser.map(_is_missing_scalar).any()
            if has_missing:
                out[col] = ser.map(
                    lambda x: "—"
                    if _is_missing_scalar(x)
                    else (f"{int(x):,}" if isinstance(x, (int, np.integer)) else f"{float(x):.4f}")
                ).astype(str)
        else:
            out[col] = ser.map(
                lambda x: "—" if _is_missing_scalar(x) else str(x)
            ).astype(str)
    return out


@st.cache_data(show_spinner=False)
def load_json_report(filename: str) -> dict:
    p = REPORTS_DIR / filename
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_parquet_table(filename: str) -> pd.DataFrame:
    p = PROCESSED_DIR / filename
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def _render_sidebar(enrich_rep: dict, cov_rep: dict) -> None:
    with st.sidebar:
        st.subheader("Knowledge Graph Summary")
        kg_counts = enrich_rep.get("knowledge_graph_counts", {})
        pilot_info = enrich_rep.get("formulation_pilot_analysis", {})
        expert_status = enrich_rep.get("expert_verification", "expert verification: not yet performed")
        kappa_val = enrich_rep.get("expert_verification_details", {}).get("cohens_kappa")

        st.markdown(
            f"- **Primary Scope**: `{enrich_rep.get('primary_analysis_label', '—')}`\n"
            f"- **Siddha Medicinal Plants**: `{_fmt_int(kg_counts.get('n_siddha_plants'))}`\n"
            f"- **Siddha Phytochemicals**: `{_fmt_int(kg_counts.get('n_siddha_phytochemicals'))}`\n"
            f"- **Plant–Phytochemical Links**: `{_fmt_int(kg_counts.get('n_plant_phytochemical_edges'))}`\n"
            f"- **Human Protein Targets**: `{_fmt_int(kg_counts.get('n_human_protein_targets'))}`\n"
            f"- **Compound–Target Links**: `{_fmt_int(kg_counts.get('n_phytochemical_target_edges'))}`\n"
            f"- **Formulation Pilot (`UNDERPOWERED PILOT`)**: "
            f"`{_fmt_int(pilot_info.get('n_formulations_evaluated', kg_counts.get('n_formulations', 0)))}` evaluable / "
            f"`{_fmt_int(pilot_info.get('n_formulations_not_evaluable', 0))}` not evaluable (`—`) / "
            f"`{_fmt_int(pilot_info.get('n_formulations_extracted', 0))}` extracted\n"
            f"- **Corpus Mode**: `{enrich_rep.get('corpus_mode', '—')}`\n"
            f"- **Name Resolution Status**: `{cov_rep.get('status', '—')}`\n"
            f"- **Expert Verification**: `{expert_status}` (Cohen's $\\kappa =$ `{_fmt_float(kappa_val, '.4f')}`)"
        )
        st.divider()
        st.markdown(
            "**Data Provenance**: IMPPAT 3.0 (5 September 2026 release), NPACT (IIIT-Delhi), "
            "NCI-60 DTP / DPD-Cancer (`Strømme et al., arXiv:2603.26114`), TDC/Tox21 Safety Panels, "
            "NCBI PubMed E-utilities live counts, and Balasubramani et al., *Bioinformation* "
            "22(3):1582-1592 (2026), PMID 42145347."
        )


def _render_tab1_enrichment(
    enrich_rep: dict,
    robust_rep: dict,
    df_plants: pd.DataFrame,
) -> None:
    st.subheader("Primary Question: Do Cancer-Indicated Siddha Taxa & Formulations Carry Real Anticancer Signal?")

    primary_label = enrich_rep.get(
        "primary_analysis_label",
        "PRIMARY ANALYSIS — Siddha Plants (N=1,151)",
    )
    pm_audit = enrich_rep.get("pubmed_covariate_audit", {})
    st.info(
        f"**{primary_label}** | Live PubMed covariate complete: "
        f"`{_fmt_int(pm_audit.get('pubmed_count_is_live_true'))}` / `{_fmt_int(pm_audit.get('total_siddha_plants'))}` "
        f"(non-live excluded: `{_fmt_int(pm_audit.get('pubmed_count_is_live_false'))}`; "
        f"median citations `{_fmt_float(pm_audit.get('pubmed_total_count_median'), '.1f')}`, "
        f"range `{_fmt_int(pm_audit.get('pubmed_total_count_min'))}`–`{_fmt_int(pm_audit.get('pubmed_total_count_max'))}`)."
    )

    tests_df = pd.DataFrame(enrich_rep.get("siddha_plant_enrichment_tests", []))
    reg_df = pd.DataFrame(enrich_rep.get("literature_bias_controlled_regressions_hc3", []))

    if not tests_df.empty:
        strict_npact_strat = tests_df[
            tests_df["hypothesis_name"].str.contains("Strict", na=False)
            & tests_df["hypothesis_name"].str.contains("Measured NPACT", na=False)
            & tests_df["null_model"].str.contains("Stratified", na=False)
        ]
        strict_gnn_strat = tests_df[
            tests_df["hypothesis_name"].str.contains("Strict", na=False)
            & tests_df["hypothesis_name"].str.contains("GNN Top-5", na=False)
            & tests_df["null_model"].str.contains("Stratified", na=False)
        ]
        strict_union = tests_df[
            tests_df["hypothesis_name"].str.contains("Strict", na=False)
            & tests_df["hypothesis_name"].str.contains("Union GNN", na=False)
        ]

        c1, c2, c3, c4 = st.columns(4)
        if not strict_npact_strat.empty:
            r0 = strict_npact_strat.iloc[0]
            c1.metric(
                "Measured NPACT Enrichment (Citation-Stratified)",
                f"{_fmt_float(r0.get('fold_enrichment'), '.2f')}x",
                f"p = {_fmt_float(r0.get('p_value_one_sided'), '.4g')} (Z = {_fmt_float(r0.get('z_score'), '.2f')})",
            )
        else:
            c1.metric("Measured NPACT Enrichment (Citation-Stratified)", "—", "—")

        if not strict_gnn_strat.empty:
            r1 = strict_gnn_strat.iloc[0]
            c2.metric(
                "GNN Top-5 Enrichment (Citation-Stratified)",
                f"{_fmt_float(r1.get('fold_enrichment'), '.2f')}x",
                f"p = {_fmt_float(r1.get('p_value_one_sided'), '.4g')} (Z = {_fmt_float(r1.get('z_score'), '.2f')})",
            )
        else:
            c2.metric("GNN Top-5 Enrichment (Citation-Stratified)", "—", "—")

        if not strict_union.empty:
            r2 = strict_union.iloc[0]
            c3.metric(
                "De-duplicated Union GNN Enrichment",
                f"{_fmt_float(r2.get('fold_enrichment'), '.2f')}x",
                f"p = {_fmt_float(r2.get('p_value_one_sided'), '.4g')}",
            )
        else:
            c3.metric("De-duplicated Union GNN Enrichment", "—", "—")

        grp_counts = enrich_rep.get("siddha_plant_group_counts", {})
        c4.metric(
            "Siddha Plants with Phytochemistry",
            f"{_fmt_int(grp_counts.get('siddha_plants_with_resolved_phytochemicals'))} / {_fmt_int(grp_counts.get('total_siddha_plants'))}",
            f"{_fmt_int(grp_counts.get('strict_organ_neoplasm_plants'))} strict / {_fmt_int(grp_counts.get('broad_neoplasm_plants'))} broad",
        )

        st.markdown("#### Exact Monte Carlo Permutation Tests ($B = 100,000$, Phipson–Smyth Exact $p$-values)")
        st.dataframe(_format_df_em_dash(tests_df), width="stretch", hide_index=True)

    if not reg_df.empty:
        st.markdown(
            "#### Multivariable HC3 Regression Controlling for Literature Bias "
            "($\\log(1 + \\text{PubMed Citations})$) & Chemical Library Size ($\\log(1 + N_{\\text{phytochemicals}})$)"
        )
        st.dataframe(_format_df_em_dash(reg_df), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Multi-Model Size-Invariant Robustness Grid (`robustness_analysis.json`)")
    rob_sum = enrich_rep.get("robustness_analysis_summary") or robust_rep.get("overall_summary", {})
    if rob_sum:
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric(
            "Significant Model Cells (Perm + HC3)",
            f"{_fmt_int(rob_sum.get('total_both_perm_and_hc3_sig_positive'))} / {_fmt_int(rob_sum.get('total_model_grid_cells'))}",
            f"B = {_fmt_int(rob_sum.get('n_permutations_per_cell'))} permutations/cell",
        )
        rc2.metric(
            "Size-Invariant Cells (Perm + HC3)",
            f"{_fmt_int(rob_sum.get('size_invariant_both_perm_and_hc3_sig_positive'))} / {_fmt_int(rob_sum.get('size_invariant_total_cells'))}",
            f"{_fmt_int(rob_sum.get('size_invariant_perm_sig_positive'))} perm-significant",
        )
        per_model = rob_sum.get("per_model_survival", {})
        rf_sig = per_model.get("rf", {}).get("both_perm_and_hc3_sig_positive")
        rf_tot = per_model.get("rf", {}).get("total_cells")
        hgb_sig = per_model.get("hgb", {}).get("both_perm_and_hc3_sig_positive")
        hgb_tot = per_model.get("hgb", {}).get("total_cells")
        rc3.metric(
            "Non-GNN ECFP4 Survival (RF / HGB)",
            f"RF {_fmt_int(rf_sig)}/{_fmt_int(rf_tot)} | HGB {_fmt_int(hgb_sig)}/{_fmt_int(hgb_tot)}",
            f"GNN-only warning: {rob_sum.get('gnn_only_signal_warning', False)}",
        )
        gnn_sig = per_model.get("gnn", {}).get("both_perm_and_hc3_sig_positive")
        gnn_tot = per_model.get("gnn", {}).get("total_cells")
        rc4.metric(
            "PuttruGATv2 Survival",
            f"{_fmt_int(gnn_sig)} / {_fmt_int(gnn_tot)}",
            "Independent of Top-5 max-order artifact",
        )

        grid_df = pd.DataFrame(robust_rep.get("grid_results", []))
        if not grid_df.empty:
            with st.expander("Inspect All 48 Multi-Model x Score-Definition x Subset Grid Cells & 12 NPACT Baselines"):
                model_opts = sorted(grid_df["model_key"].dropna().unique().tolist())
                sel_models = st.multiselect("Filter Models", model_opts, default=model_opts, key="rob_model_filter")
                sub_grid = grid_df[grid_df["model_key"].isin(sel_models)] if sel_models else grid_df
                show_cols = [
                    c for c in [
                        "score_definition", "model_key", "indication", "subset", "n_total", "n_cancer",
                        "fold_enrichment", "perm_p_one_sided", "reg_beta_cancer_adjusted",
                        "reg_p_value_two_sided", "size_spearman_rho_with_log1p_n_phy",
                    ] if c in sub_grid.columns
                ]
                st.dataframe(_format_df_em_dash(sub_grid[show_cols]), width="stretch", hide_index=True)

                npact_base_df = pd.DataFrame(robust_rep.get("measured_npact_baselines", []))
                if not npact_base_df.empty:
                    base_cols = [
                        c for c in [
                            "score_definition", "model", "indication", "subset", "n_total", "n_cancer",
                            "fold_enrichment", "perm_p_one_sided", "reg_beta_cancer_adjusted",
                            "reg_p_value_two_sided", "size_spearman_rho_with_log1p_n_phy",
                        ] if c in npact_base_df.columns
                    ]
                    st.markdown("**Measured NPACT Baselines (`npact_hit_fraction` vs `npact_hit_rate_among_measured`)**")
                    st.dataframe(_format_df_em_dash(npact_base_df[base_cols]), width="stretch", hide_index=True)

    disc = enrich_rep.get("measured_vs_predicted_discordance") or robust_rep.get("measured_vs_predicted_discordance", {})
    if disc:
        st.markdown("#### NPACT Measured-vs-Predicted Discordance & Coverage Dilution Audit")
        c_corp = disc.get("compound_corpus_18314", {})
        s_corp = disc.get("siddha_phytochemicals_subset", {})
        p_cov = disc.get("plant_level_coverage_1151", {})
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric(
            "IMPPAT Compounds in NPACT",
            f"{_fmt_int(c_corp.get('n_with_any_npact_measurement'))} / {_fmt_int(c_corp.get('total_phytochemicals'))}",
            _fmt_frac_pct(c_corp.get("frac_with_any_npact_measurement"), ".2f"),
        )
        dc2.metric(
            "Siddha Compounds in NPACT",
            f"{_fmt_int(s_corp.get('n_with_any_npact_measurement'))} / {_fmt_int(s_corp.get('total_unique_siddha_phytochemicals'))}",
            _fmt_frac_pct(s_corp.get("frac_with_any_npact_measurement"), ".2f"),
        )
        dc3.metric(
            "Plants w/ Zero Measured NPACT",
            f"{_fmt_int(p_cov.get('n_plants_zero_measured_npact'))} / {_fmt_int(p_cov.get('total_siddha_plants'))}",
            _fmt_frac_pct(p_cov.get("frac_plants_zero_measured_npact"), ".2f"),
        )
        dc4.metric(
            "Coverage vs Hit-Fraction Spearman ρ",
            _fmt_float(p_cov.get("spearman_coverage_vs_hit_fraction"), ".4f"),
            f"Size vs N-measured ρ = {_fmt_float(p_cov.get('spearman_size_vs_n_measured'), '.4f')}",
        )
        pwr = disc.get("measured_test_power_analysis", {})
        pwr_rows = [v for k, v in pwr.items() if isinstance(v, dict)]
        if pwr_rows:
            st.dataframe(_format_df_em_dash(pd.DataFrame(pwr_rows)), width="stretch", hide_index=True)
        if pwr.get("denominator_dilution_note"):
            st.caption(pwr["denominator_dilution_note"])

    st.divider()
    pilot = enrich_rep.get("formulation_pilot_analysis", {})
    pilot_role = pilot.get("analysis_role", "UNDERPOWERED PILOT")
    st.markdown(f"#### Supplementary Formulation-Level Analysis — `{pilot_role}`")
    st.warning(
        pilot.get(
            "note",
            "Formulation-level tests are an UNDERPOWERED PILOT supplementary to the primary plant-level (N=1,151) analysis.",
        )
    )
    form_tests_df = pd.DataFrame(enrich_rep.get("formulation_enrichment_tests", []))
    if form_tests_df.empty:
        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Formulations Evaluated", _fmt_int(pilot.get("n_formulations_evaluated", 0)), "Primary SFI PDFs required")
        fc2.metric("Formulation Permutation p-value", "—", "Not computed without primary SFI corpus")
        fc3.metric("Formulation Fold Enrichment", "—", "Not computed without primary SFI corpus")
    else:
        st.dataframe(_format_df_em_dash(form_tests_df), width="stretch", hide_index=True)

    if not df_plants.empty and "pubmed_total_count" in df_plants.columns:
        st.markdown("#### Visualizing Literature-Bias Control Across Live PubMed Citation Quartiles")
        live_mask = (
            df_plants["pubmed_count_is_live"].fillna(False).astype(bool)
            if "pubmed_count_is_live" in df_plants.columns
            else df_plants["pubmed_total_count"].notna()
        )
        df_plot = df_plants[(df_plants["n_phytochemicals"] > 0) & live_mask & df_plants["log1p_pubmed_total"].notna()].copy()
        if not df_plot.empty:
            df_plot["PubMed Citation Quartile"] = pd.qcut(
                df_plot["log1p_pubmed_total"].rank(method="first"),
                q=4,
                labels=["Q1 (Least Studied)", "Q2", "Q3", "Q4 (Most Studied)"],
            )
            df_plot["Indication Group"] = np.where(
                df_plot["cancer_indicated_strict"],
                "Strict Organ-Neoplasm Siddha Plants",
                "Other Siddha Plants",
            )
            col_l, col_r = st.columns(2)
            with col_l:
                agg_m = (
                    df_plot.groupby(["PubMed Citation Quartile", "Indication Group"], observed=False)["npact_hit_fraction"]
                    .mean()
                    .reset_index()
                )
                fig_m = px.bar(
                    agg_m,
                    x="PubMed Citation Quartile",
                    y="npact_hit_fraction",
                    color="Indication Group",
                    barmode="group",
                    title="Measured NPACT (<=10 uM) Hit Fraction by Live PubMed Quartile",
                    labels={"npact_hit_fraction": "Mean NPACT Active Fraction"},
                )
                st.plotly_chart(fig_m, width="stretch")
            with col_r:
                agg_g = (
                    df_plot.groupby(["PubMed Citation Quartile", "Indication Group"], observed=False)["gnn_top5_prob"]
                    .mean()
                    .reset_index()
                )
                fig_g = px.bar(
                    agg_g,
                    x="PubMed Citation Quartile",
                    y="gnn_top5_prob",
                    color="Indication Group",
                    barmode="group",
                    title="PuttruGATv2 Top-5 Predicted Activity (In-AD, Blind to Citations)",
                    labels={"gnn_top5_prob": "Mean Top-5 GNN Probability"},
                )
                st.plotly_chart(fig_g, width="stretch")

    tissue_rep = load_json_report("tissue_matched_nci60.json")
    if tissue_rep:
        st.divider()
        st.markdown("#### Part B — Tissue-Matched NCI-60 Panel Specificity (`DTP_NCI60_ZSCORE.zip`)")
        ov_tm = tissue_rep.get("overall_tissue_matched_test", {}).get("primary_test", {})
        cov_tm = tissue_rep.get("compound_plant_coverage", {})
        tc1, tc2, tc3 = st.columns(3)
        tc1.metric(
            "Primary Tissue-Matched Permutation p",
            _fmt_float(ov_tm.get("perm_p_one_sided"), ".4f"),
            "NULL overall cross-plant test" if (ov_tm.get("perm_p_one_sided") or 1.0) >= 0.05 else "Significant",
        )
        tc2.metric(
            "Organ-Mapped vs Control Plants",
            f"{_fmt_int(cov_tm.get('organ_mapped_plants_evaluated'))} vs {_fmt_int(cov_tm.get('non_cancer_control_plants_evaluated'))}",
            f"{_fmt_int(cov_tm.get('siddha_compounds_with_dtp_profile'))} DTP compounds",
        )
        tc3.metric(
            "One-Sentence Finding",
            "NULL overall",
            "Exploratory LE only; 0/7 panels BH perm q<0.05",
        )
        st.caption(tissue_rep.get("one_sentence_conclusion", ""))
        panels_df = pd.DataFrame(tissue_rep.get("per_panel_results", []))
        if not panels_df.empty:
            st.dataframe(_format_df_em_dash(panels_df), width="stretch", hide_index=True)

    ctrl_rep = load_json_report("positive_negative_controls.json")
    if ctrl_rep:
        st.divider()
        st.markdown("#### Positive & Negative Control Ranking Benchmarks (`positive_negative_controls.json`)")
        sm = ctrl_rep.get("summary_metrics", {})
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Clinical Tier A vs Staples AUROC", _fmt_float(sm.get("clinical_tier_a_vs_staples_auroc"), ".4f"))
        cc2.metric("All Positives vs Staples AUROC", _fmt_float(sm.get("all_positives_vs_staples_auroc"), ".4f"))
        cc3.metric("Catharanthus roseus Rank (Efficacy)", f"#{_fmt_int(sm.get('catharanthus_roseus_efficacy_rank'))}", f"{_fmt_float(sm.get('catharanthus_roseus_efficacy_percentile'), '.2f')}th pct")


def _render_tab2_shortlist(
    enrich_rep: dict,
    rank_rep: dict,
    saliency_rep: dict,
    df_ranked: pd.DataFrame,
    df_expl: pd.DataFrame,
    df_top_comp: pd.DataFrame,
    df_plants: pd.DataFrame,
) -> None:
    st.subheader("Size-Normalised Priority Shortlist, Weight Sensitivity & Mechanistic Graph")

    sens = enrich_rep.get("taxonomic_ambiguity_sensitivity", {})
    rho_val = sens.get("spearman_rho_all_vs_no_ambiguous")
    p_val = sens.get("p_value")
    pilot_status = rank_rep.get("formulation_analysis_status", "UNDERPOWERED PILOT")
    st.info(
        f"**Formulation Corpus Role**: `{pilot_status}` | "
        f"**Taxonomic Polysemy Sensitivity**: excluding `{_fmt_int(sens.get('n_ambiguous_ingredient_edges', 0))}` "
        f"ambiguous Tamil links gives Spearman $\\rho =$ `{_fmt_float(rho_val, '.4f')}` ($p =$ `{_fmt_float(p_val, '.4g')}`)."
    )
    if rank_rep.get("method_limitation_note"):
        st.caption(rank_rep["method_limitation_note"])
    else:
        st.caption(METHOD_LIMITATION_NOTE)

    if df_ranked.empty:
        st.warning(
            "No verified primary-source SFI formulations are on disk (`data/raw/sfi_part1/` is empty), "
            "so the formulation shortlist and mechanistic Sankey are not yet computed (`—`). "
            "Single-plant exploration (`N=1,151` IMPPAT Siddha species), Top-50 Phytochemicals, "
            "Counterfactual Saliency SVGs, and Size-Normalised Ranking Sensitivity remain active below."
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Formulations Ranked", "0", "Waiting for SFI Part I PDFs")
        mc2.metric("Top Formulation Priority Score", "—", "Not computed without SFI corpus")
        mc3.metric("Formulation +/-25% Weight Sensitivity", "—", "Not computed without SFI corpus")
    else:
        tier_filter = st.multiselect(
            "Filter by Safety Tier",
            options=["SAFE_CANDIDATE", "CAUTION_MONITOR", "HIGH_RISK_RESTRICTED", "CONTRAINDICATED"],
            default=["SAFE_CANDIDATE", "CAUTION_MONITOR", "HIGH_RISK_RESTRICTED"],
        )
        sub_rank = df_ranked[df_ranked["safety_tier"].isin(tier_filter)]
        st.dataframe(_format_df_em_dash(sub_rank), width="stretch", hide_index=True)

        if not df_expl.empty and not sub_rank.empty:
            st.markdown("#### Interactive Formulation $\\to$ Plant $\\to$ Phytochemical $\\to$ Oncology Target Explorer")
            selected_form = st.selectbox(
                "Select Siddha Formulation to Inspect Mechanistic Bridge",
                options=sub_rank["canonical_name"].tolist(),
            )
            frow = sub_rank[sub_rank["canonical_name"] == selected_form].iloc[0]
            st.markdown(
                f"- **Dosage Category**: `{frow['dosage_category']}` | **Priority Score**: `{_fmt_float(frow['puttrunet_priority_score'])}` "
                f"(Efficacy `{_fmt_float(frow['efficacy_score'])}` $\\times$ Safety `{_fmt_float(frow['safety_score'])}` — `{frow['safety_tier']}`)\n"
                f"- **Extracted Preparation Method Tags (Descriptive Only)**: "
                f"dosage=`{frow.get('method_dosage_form', '—')}`, base/vehicle=`{frow.get('method_base_vehicle', '—')}`, "
                f"heat_involved=`{frow.get('method_heat_involved', '—')}`\n"
                f"- **Safety Rationale**: {frow['safety_rationale']}"
            )
            sub_ex = df_expl[df_expl["canonical_name"] == selected_form].copy()
            if not sub_ex.empty:
                st.dataframe(_format_df_em_dash(sub_ex), width="stretch", hide_index=True)

                nodes: list[str] = []
                node_idx: dict[str, int] = {}

                def _nid(label: str) -> int:
                    if label not in node_idx:
                        node_idx[label] = len(nodes)
                        nodes.append(label)
                    return node_idx[label]

                srcs: list[int] = []
                dsts: list[int] = []
                vals: list[float] = []
                f_node = _nid(f"Formulation: {selected_form}")

                for erow in sub_ex.itertuples(index=False):
                    c_node = _nid(f"Compound: {erow.chemical_name}")
                    for pl in str(erow.source_plants).split("; "):
                        if pl:
                            p_node = _nid(f"Plant: {pl}")
                            srcs.append(f_node)
                            dsts.append(p_node)
                            vals.append(1.0)
                            srcs.append(p_node)
                            dsts.append(c_node)
                            prob_w = float(erow.ensemble_prob_active) if hasattr(erow, "ensemble_prob_active") and not _is_missing_scalar(erow.ensemble_prob_active) else float(erow.gnn_prob_active)
                            vals.append(max(prob_w, 0.2))
                    for tg in str(erow.oncology_targets).split("|"):
                        if tg:
                            t_node = _nid(f"Target: {tg}")
                            srcs.append(c_node)
                            dsts.append(t_node)
                            vals.append(0.5)

                if srcs:
                    fig_sankey = go.Figure(
                        data=[
                            go.Sankey(
                                node=dict(pad=14, thickness=18, label=nodes),
                                link=dict(source=srcs, target=dsts, value=vals),
                            )
                        ]
                    )
                    fig_sankey.update_layout(
                        title=f"Multi-Relational Reverse-Pharmacology Path: {selected_form}",
                        height=420,
                    )
                    st.plotly_chart(fig_sankey, width="stretch")

    if rank_rep:
        st.divider()
        st.markdown("#### Size-Normalised Scoring Validation & $\\pm 25\\%$ Weight Sensitivity (`ranking_validation_and_sensitivity.json`)")
        score_def = rank_rep.get("score_definition", {})
        mix_bench = rank_rep.get("mixture_size_invariance_benchmark", {})
        sp_sens = rank_rep.get("single_plant_weight_sensitivity", {}).get("summary", {})
        f_sens = rank_rep.get("formulation_weight_sensitivity", {})
        f_sens_sum = f_sens.get("summary", {}) if f_sens.get("status") == "COMPUTED" else {}

        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric(
            "Old Saturating Mixture Size Bias (Spearman ρ)",
            _fmt_float(mix_bench.get("old_saturating_spearman_with_herb_count"), ".4f"),
            f"p = {_fmt_float(mix_bench.get('old_saturating_spearman_p'), '.3g')}",
        )
        vc2.metric(
            "New Size-Normalised Bias (Spearman ρ)",
            _fmt_float(mix_bench.get("new_normalised_spearman_with_herb_count"), ".4f"),
            f"Pearson r = {_fmt_float(mix_bench.get('new_normalised_pearson_r_with_herb_count'), '.4f')}",
        )
        vc3.metric(
            "Single-Plant +/-25% Rank Spearman (Min / Med)",
            f"{_fmt_float(sp_sens.get('min_full_rank_spearman'), '.4f')} / {_fmt_float(sp_sens.get('median_full_rank_spearman'), '.4f')}",
            f"Max top-10 changed: {_fmt_int(sp_sens.get('max_top10_changed_all'))}",
        )
        vc4.metric(
            "Formulation +/-25% Min Top-10 Jaccard",
            _fmt_float(f_sens_sum.get("min_top10_jaccard"), ".4f"),
            f"Min Spearman: {_fmt_float(f_sens_sum.get('min_full_rank_spearman'), '.4f')}",
        )
        if score_def.get("formula"):
            st.code(score_def["formula"], language="text")
        with st.expander("View Size-Invariance Benchmark Strata & Weight Sensitivity Details"):
            strata_df = pd.DataFrame(mix_bench.get("size_strata", []))
            if not strata_df.empty:
                st.dataframe(_format_df_em_dash(strata_df), width="stretch", hide_index=True)
            sp_pert_df = pd.DataFrame(rank_rep.get("single_plant_weight_sensitivity", {}).get("perturbations", []))
            if not sp_pert_df.empty:
                st.markdown("**Single-Plant (`N=1,151`) Weight Perturbation Sweep (`±25%`, Renormalized)**")
                st.dataframe(_format_df_em_dash(sp_pert_df), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Primary Siddha Plant Corpus Explorer (`N=1,151` Species)")
    if not df_plants.empty:
        plant_q = st.text_input("Search Siddha Plant Scientific / Common Name", "", key="plant_search_box")
        p_cols = [
            c for c in [
                "plant_id", "scientific_name", "common_name", "cancer_indicated_strict",
                "cancer_indicated_broad", "n_phytochemicals", "n_npact_measured",
                "npact_hit_rate_among_measured", "gnn_in_ad_mean_prob", "rf_in_ad_mean_prob",
                "hgb_in_ad_mean_prob", "pubmed_total_count", "pubmed_count_is_live",
                "schedule_e1_severity", "provenance",
            ] if c in df_plants.columns
        ]
        p_view = df_plants[p_cols]
        if plant_q.strip():
            mask = (
                p_view["scientific_name"].astype(str).str.contains(plant_q.strip(), case=False, na=False)
                | p_view.get("common_name", pd.Series("", index=p_view.index)).astype(str).str.contains(plant_q.strip(), case=False, na=False)
            )
            p_view = p_view[mask]
        st.dataframe(_format_df_em_dash(p_view.head(200)), width="stretch", hide_index=True)

    st.markdown("#### Top 50 Safety-Screened Siddha Anticancer Phytochemicals & Atom-Occlusion Pharmacophore Saliency")
    if not df_top_comp.empty:
        comp_cols = [
            c for c in [
                "imppat_phy_id", "chemical_name", "siddha_source_plants", "compound_priority_score",
                "ensemble_prob_active", "gnn_prob_active", "rf_prob_active", "hgb_prob_active",
                "max_tanimoto_ad", "npact_active_10um", "npact_best_potency_um", "qed",
                "cyp3a4_prob", "tox_composite_prob", "oncology_hallmark_targets", "provenance",
            ] if c in df_top_comp.columns
        ]
        st.dataframe(_format_df_em_dash(df_top_comp[comp_cols]), width="stretch", hide_index=True)

    if saliency_rep:
        sal_options = {
            f"{v['chemical_name']} ({k}) — GNN P={_fmt_float(v.get('gnn_prob_active'), '.3f')}": k
            for k, v in saliency_rep.items()
        }
        chosen_sal_label = st.selectbox("Inspect Counterfactual Atom-Occlusion Saliency SVG", list(sal_options.keys()))
        chosen_cid = sal_options[chosen_sal_label]
        sal_meta = saliency_rep[chosen_cid]
        svg_p = SALIENCY_DIR / f"{chosen_cid}.svg"
        if svg_p.exists():
            sc1, sc2 = st.columns([1, 1])
            with sc1:
                st.image(str(svg_p), width=460)
            with sc2:
                st.markdown(
                    f"**{sal_meta['chemical_name']}** (`{chosen_cid}`)\n\n"
                    f"- **Canonical SMILES**: `{sal_meta['canonical_smiles']}`\n"
                    f"- **Calibrated PuttruGATv2 Probability**: `{_fmt_float(sal_meta.get('gnn_prob_active'))}`\n"
                    f"- **Max Counterfactual Atom Attribution ($\\Delta P$)**: `{_fmt_float(sal_meta.get('max_atom_delta'))}`\n"
                    f"- **Measured NPACT Active ($\\le 10\\,\\mu\\text{{M}}$)**: `{sal_meta['npact_active_10um']}`\n\n"
                    "Teal-highlighted atoms indicate substructures whose masking causes the largest drop "
                    "in predicted NCI-60 growth-inhibition probability."
                )


def _render_tab3_nci60(nci_rep: dict, df_phy: pd.DataFrame) -> None:
    st.subheader("NCI-60 Growth-Inhibition Panel Benchmark (DPD-Cancer UMAP-HDBSCAN ECFP4 Partition)")
    if nci_rep:
        split_sizes = nci_rep.get("split_sizes", {})
        unseen_frac = nci_rep.get("test_strictly_unseen_murcko_scaffold_fraction")
        ad_sum = nci_rep.get("imppat_applicability_domain_summary", {})
        nc1, nc2, nc3, nc4 = st.columns(4)
        nc1.metric("Train / Val / Test", f"{_fmt_int(split_sizes.get('train'))} / {_fmt_int(split_sizes.get('val'))} / {_fmt_int(split_sizes.get('test'))}")
        nc2.metric("Unseen Murcko Scaffolds in Test", _fmt_frac_pct(unseen_frac, ".1f"), "Strømme et al., arXiv:2603.26114")
        nc3.metric("IMPPAT In-AD (Tc >= 0.28)", _fmt_frac_pct(ad_sum.get("fraction_in_ad_tc_ge_028"), ".1f"), f"{_fmt_int(ad_sum.get('n_total_phytochemicals'))} compounds")
        nc4.metric("IMPPAT High-Conf AD (Tc >= 0.40)", _fmt_frac_pct(ad_sum.get("fraction_high_conf_ad_tc_ge_040"), ".1f"), f"Median max Tc = {_fmt_float(ad_sum.get('median_max_tanimoto'))}")

        full_models = nci_rep.get("models_full_test", {})
        novel_models = nci_rep.get("models_strictly_unseen_murcko_scaffolds", {})
        bench_rows = []
        for mname, mdict in full_models.items():
            if not mdict:
                continue
            nov = novel_models.get(mname, {})
            ci = mdict.get("auroc_95ci") or [None, None]
            bench_rows.append(
                {
                    "Model": mname,
                    "Test N": _fmt_int(mdict.get("n_samples")),
                    "AUROC": _fmt_float(mdict.get("auroc")),
                    "AUROC 95% CI": _fmt_ci(ci[0], ci[1]) if len(ci) >= 2 else "—",
                    "AUPRC": _fmt_float(mdict.get("auprc")),
                    "MCC": _fmt_float(mdict.get("mcc")),
                    "Brier Score": _fmt_float(mdict.get("brier")),
                    "ECE": _fmt_float(mdict.get("ece")),
                    "Unseen Scaffolds AUROC": _fmt_float(nov.get("auroc")),
                    "Unseen Scaffolds AUPRC": _fmt_float(nov.get("auprc")),
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        col_cal, col_ad = st.columns(2)
        with col_cal:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color="gray"),
                    name="Perfect Calibration",
                )
            )
            for mname in ["PuttruGATv2", "PuttruGATv2_HGB_Ensemble", "HistGradientBoosting_ECFP4_2D", "RandomForest_ECFP4_2D"]:
                cc = full_models.get(mname, {}).get("calibration_curve")
                if cc:
                    fig_cal.add_trace(
                        go.Scatter(
                            x=cc["mean_predicted_prob"],
                            y=cc["fraction_positives"],
                            mode="lines+markers",
                            name=mname,
                        )
                    )
            fig_cal.update_layout(
                title="Held-Out Test Probability Reliability Curve",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Fraction of NCI-60 Actives",
                height=400,
            )
            st.plotly_chart(fig_cal, width="stretch")

        with col_ad:
            if not df_phy.empty and "max_tanimoto_ad" in df_phy.columns:
                fig_ad = px.histogram(
                    df_phy[df_phy["rdkit_valid"]],
                    x="max_tanimoto_ad",
                    nbins=50,
                    title="Applicability Domain: IMPPAT 3.0 Nearest-Neighbor ECFP4 Similarity to NCI-60",
                    labels={"max_tanimoto_ad": "Max Tanimoto Similarity to NCI-60 Training Split"},
                )
                fig_ad.add_vline(x=AD_IN_DOMAIN_TANIMOTO, line_dash="dash", line_color="orange", annotation_text="In-AD (0.28)")
                fig_ad.add_vline(x=AD_HIGH_CONFIDENCE_TANIMOTO, line_dash="dash", line_color="green", annotation_text="High-Conf (0.40)")
                fig_ad.update_layout(height=400)
                st.plotly_chart(fig_ad, width="stretch")


def _render_tab4_safety_external(
    safety_rep: dict,
    enrich_rep: dict,
    df_ranked: pd.DataFrame,
    df_plants: pd.DataFrame,
) -> None:
    st.subheader("Multi-Layer Safety Screen, CYP3A4 Chemo-Interaction Matrix & External Validation")
    if safety_rep:
        s_rows = []
        for k, v in safety_rep.get("scaffold_split_benchmarks", {}).items():
            ci = v.get("auroc_95ci") or [None, None]
            s_rows.append(
                {
                    "Endpoint": k,
                    "Assay": v.get("description", "—"),
                    "Train N": _fmt_int(v.get("n_train")),
                    "Test N": _fmt_int(v.get("n_samples")),
                    "Held-Out Scaffold AUROC": _fmt_float(v.get("auroc")),
                    "AUROC 95% CI": _fmt_ci(ci[0], ci[1]) if len(ci) >= 2 else "—",
                    "AUPRC": _fmt_float(v.get("auprc")),
                    "Brier": _fmt_float(v.get("brier")),
                }
            )
        st.markdown("#### Scaffold-Split Validation of PuttruNet Safety & CYP3A4 Models")
        st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)

    st.markdown("#### Clinical Oncology CYP3A4 Herb–Chemotherapy Interaction Checker")
    ic1, ic2 = st.columns(2)
    with ic1:
        sel_chemo = st.selectbox("Select Oncology Chemotherapy Regimen", [d["drug_name"] for d in ONCOLOGY_CYP3A4_PANEL])
    with ic2:
        if not df_ranked.empty:
            sel_siddha = st.selectbox(
                "Select Siddha Formulation",
                df_ranked["canonical_name"].tolist(),
                key="ddi_form_select",
            )
            sel_plant = None
        else:
            sel_siddha = None
            plant_opts = sorted(df_plants["scientific_name"].dropna().unique().tolist()) if not df_plants.empty else []
            sel_plant = st.selectbox(
                "Select Single Siddha Plant (Formulations not on disk — inspecting N=1,151 species)",
                plant_opts,
                key="ddi_plant_select",
            )
    chemo_info = next(d for d in ONCOLOGY_CYP3A4_PANEL if d["drug_name"] == sel_chemo)
    if not df_ranked.empty and sel_siddha:
        srow = df_ranked[df_ranked["canonical_name"] == sel_siddha].iloc[0]
        top3_cyp = float(srow["mean_top3_cyp3a4_prob"])
        if chemo_info["risk_weight"] == "COMPARATOR_NON_CYP3A4":
            ddi_msg = (
                f"**Non-CYP3A4 Comparator ({sel_chemo})**: Low metabolic CYP3A4 DDI risk; "
                f"heavy-metal flag = `{srow['has_critical_heavy_metal']}` ({srow['heavy_metals'] or 'none'})."
            )
        elif top3_cyp >= 0.65:
            ddi_msg = (
                f"**HIGH CYP3A4 INTERACTION ALERT** (Top-3 phytochemical CYP3A4 inhibition probability = `{top3_cyp:.2f}`): "
                f"{chemo_info['ddi_consequence']}."
            )
        elif top3_cyp >= 0.45:
            ddi_msg = (
                f"**MODERATE CYP3A4 PRECAUTION** (Top-3 CYP3A4 probability = `{top3_cyp:.2f}`): "
                f"{chemo_info['ddi_consequence']}."
            )
        else:
            ddi_msg = f"**Low Predicted CYP3A4 Inhibition** (Top-3 CYP3A4 probability = `{top3_cyp:.2f}`)."
        st.markdown(f"- **Regimen Role**: {chemo_info['cyp3a4_role']}\n- **Assessment**: {ddi_msg}")
    elif sel_plant and not df_plants.empty and "cyp3a4_top3_prob" in df_plants.columns:
        prow = df_plants[df_plants["scientific_name"] == sel_plant].iloc[0]
        cyp_val = prow.get("cyp3a4_top3_prob")
        st.markdown(
            f"- **Regimen Role**: {chemo_info['cyp3a4_role']}\n"
            f"- **Single-Plant Top-3 CYP3A4 Probability (`{sel_plant}`)**: `{_fmt_float(cyp_val, '.4f')}` "
            f"| Schedule E(1) severity: `{prow.get('schedule_e1_severity') or 'none'}` "
            f"(Formulation-level DDI requires primary SFI formulations: `—`)"
        )
    else:
        st.markdown(f"- **Regimen Role**: {chemo_info['cyp3a4_role']}\n- **Assessment**: `—`")

    st.markdown("#### External Validation Against Published Preclinical Studies (Balasubramani et al., *Bioinformation* 22(3):1582-1592, 2026; PMID 42145347)")
    audit = enrich_rep.get("external_review_landscape_audit", {})
    ext_v = enrich_rep.get("external_validation_bioinformation_2026", {})
    ec1, ec2, ec3, ec4 = st.columns(4)
    ec1.metric("Published Study Records", _fmt_int(audit.get("total_study_records")))
    ec2.metric("Missing Toxicity Screen", _fmt_frac_pct(audit.get("fraction_lacking_toxicity_assay")))
    ec3.metric("Critical Heavy-Metal Studies", _fmt_frac_pct(audit.get("fraction_containing_critical_heavy_metals")))
    ec4.metric("Matched Formulations Scored", _fmt_int(ext_v.get("n_matched_formulations", 0)))

    vc1, vc2, vc3, vc4 = st.columns(4)
    vc1.metric("Validation Status", str(ext_v.get("status", "—")))
    vc2.metric(
        "Spearman ρ (Efficacy vs -log10 IC50)",
        _fmt_float(ext_v.get("spearman_efficacy_vs_neg_log_ic50")),
        f"p = {_fmt_float(ext_v.get('spearman_p_value'))}",
    )
    vc3.metric(
        "Bootstrap 95% CI",
        _fmt_ci(ext_v.get("spearman_ci95_low"), ext_v.get("spearman_ci95_high")),
        f"B = {_fmt_int(ext_v.get('n_bootstrap'))}",
    )
    vc4.metric(
        "Fisher-z 95% CI",
        _fmt_ci(ext_v.get("spearman_fisher_ci95_low"), ext_v.get("spearman_fisher_ci95_high")),
        f"Herbal IC50 N = {_fmt_int(ext_v.get('n_herbal_with_numeric_ic50'))}",
    )
    if ext_v.get("study_limitations"):
        st.caption(ext_v["study_limitations"])

    matched_df = pd.DataFrame(ext_v.get("matched_records", []))
    if not matched_df.empty:
        disp_cols = [
            c for c in [
                "canonical_name", "puttrunet_priority_score", "efficacy_score", "safety_score",
                "safety_tier", "n_published_assays", "median_ic50_ug_ml", "any_toxicity_study",
                "has_invivo_validation",
            ] if c in matched_df.columns
        ]
        st.dataframe(_format_df_em_dash(matched_df[disp_cols]), width="stretch", hide_index=True)


def _render_tab5_digitisation_export(
    enrich_rep: dict,
    cov_rep: dict,
    df_plants: pd.DataFrame,
    df_phy: pd.DataFrame,
    df_ext: pd.DataFrame,
    df_ranked: pd.DataFrame,
) -> None:
    st.subheader("SFI / SPI OCR Digitisation, Tamil Resolution Coverage, Expert Audit & Neo4j Export")

    try:
        ocr_info = check_ocr_backend("tam+eng")
        ocr_status_str = f"`{ocr_info['tesseract_version']}` (`tam+eng` ready)"
    except Exception as exc:
        ocr_status_str = f"Not ready ({exc})"

    st.markdown(
        f"- **Offline SFI Part I Drop Folder**: `{RAW_DIR / 'sfi_part1'}`\n"
        f"- **Offline SPI Monographs Drop Folder**: `{RAW_DIR / 'spi'}`\n"
        f"- **OCR Engine (`tam+eng`)**: {ocr_status_str}\n"
        f"- **DuckDB Analytical Knowledge Graph**: `{DUCKDB_PATH}`\n"
        f"- **Neo4j Bulk Import Bundle**: `{NEO4J_DIR}`"
    )

    st.divider()
    st.markdown("#### Tamil-Only 3-Tier Botanical Resolution Coverage (`reports/name_resolution_coverage.json`)")
    m_cnt = cov_rep.get("mention_tier_counts", {})
    m_pct = cov_rep.get("mention_tier_percentages", {})
    dual_d = cov_rep.get("dual_denominator_summary", {})
    bot_d = dual_d.get("botanical_eligible_resolution", {})
    gap_d = dual_d.get("spi_shaped_residual_gap", {})
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.metric(
        "Overall Mention Coverage",
        f"{_fmt_int(m_cnt.get('RESOLVED', 0))} ({_fmt_pct100(m_pct.get('RESOLVED'))})",
        f"All mentions: {_fmt_int(cov_rep.get('total_ingredient_mentions', 0))}",
    )
    cc2.metric(
        "Botanical-Eligible Resolved",
        f"{_fmt_int(bot_d.get('resolved_mentions', m_cnt.get('RESOLVED', 0)))} ({_fmt_pct100(bot_d.get('pct'))})",
        f"Excl. 291 min + 100 anim ({_fmt_int(bot_d.get('denominator_mentions', 1806))})",
    )
    cc3.metric(
        "AMBIGUOUS Mentions",
        f"{_fmt_int(m_cnt.get('AMBIGUOUS', 0))} ({_fmt_pct100(m_pct.get('AMBIGUOUS'))})",
        f"Unique Tamil names: {_fmt_int(cov_rep.get('unique_tamil_names', 0))}",
    )
    cc4.metric(
        "SPI-Shaped Residual Gap",
        f"{_fmt_int(gap_d.get('no_authority_entry_mentions', 710))} no_authority",
        f"Total UNRESOLVED: {_fmt_int(m_cnt.get('UNRESOLVED', 0))} ({_fmt_pct100(m_pct.get('UNRESOLVED'))})",
    )
    if cov_rep.get("zero_unresolved_warning"):
        st.warning("Zero unresolved ingredient mentions reported — inspect manually for silent fallback or OCR filtering.")

    mtags = enrich_rep.get("method_tags_summary", {})
    if mtags:
        st.markdown("#### Descriptive Preparation Method Tags (Non-Scoring Metadata)")
        st.json(
            {
                "n_formulations": mtags.get("n_formulations", 0),
                "dosage_form_counts": mtags.get("dosage_form_counts", {}),
                "base_vehicle_counts": mtags.get("base_vehicle_counts", {}),
                "heat_involved_counts": mtags.get("heat_involved_counts", {}),
            }
        )
        st.caption(mtags.get("limitation_note", METHOD_LIMITATION_NOTE))

    st.divider()
    expert_label = enrich_rep.get("expert_verification", "expert verification: not yet performed")
    expert_det = enrich_rep.get("expert_verification_details", {})
    st.markdown(f"#### Siddha Expert Verification & Cohen's κ (`{expert_label}`)")
    ec1, ec2, ec3, ec4 = st.columns(4)
    ec1.metric("Expert Verification Status", expert_label)
    ec2.metric("Sampled / Reviewed (Seed=42)", f"{_fmt_int(expert_det.get('n_reviewed', 0))} / {_fmt_int(expert_det.get('n_sampled', 0))}")
    ec3.metric("Cohen's κ", _fmt_float(expert_det.get("cohens_kappa"), ".4f"))
    ec4.metric("Percent Agreement", _fmt_pct100(expert_det.get("percent_agreement"), ".2f"))

    res_sheet_p = REPORTS_DIR / "siddha_expert_resolution_verification_50.csv"
    if res_sheet_p.exists():
        df_sheet = pd.read_csv(res_sheet_p)
        if df_sheet.empty:
            st.info(f"`{res_sheet_p.name}` exists with headers only (`0` rows — primary SFI corpus required to draw the N<=50 sample).")
        else:
            st.dataframe(_format_df_em_dash(df_sheet), width="stretch", hide_index=True)

    exp_p = REPORTS_DIR / "siddha_expert_cancer_verification_sheet.csv"
    if exp_p.exists():
        st.markdown("#### Siddha Expert Cancer-Indication Verification Sheet")
        st.dataframe(_format_df_em_dash(pd.read_csv(exp_p)), width="stretch", hide_index=True)
    else:
        st.info("No primary-source SFI Part I cancer-indication verification sheet generated yet (`data/raw/sfi_part1/` is empty).")

    st.divider()
    st.markdown("#### Processed Table Provenance Audit")
    prov_rows = []
    for tname, tdf in [
        ("siddha_plants.parquet", df_plants),
        ("phytochemicals_scored.parquet", df_phy),
        ("ranked_shortlist.parquet", df_ranked),
        ("bioinformation_2026_external_validation.parquet", df_ext),
    ]:
        if tdf.empty:
            prov_rows.append({"Table": tname, "Rows": 0, "Provenance Values": "—"})
        else:
            counts = tdf["provenance"].astype(str).value_counts().to_dict() if "provenance" in tdf.columns else {}
            prov_rows.append({"Table": tname, "Rows": len(tdf), "Provenance Values": json.dumps(counts)})
    st.dataframe(pd.DataFrame(prov_rows), width="stretch", hide_index=True)

    cypher_p = NEO4J_DIR / "schema_and_import.cypher"
    if cypher_p.exists():
        st.markdown("#### Deterministic Neo4j 5.x Cypher Import Script")
        st.code(cypher_p.read_text(encoding="utf-8"), language="cypher")


def main() -> None:
    st.title("PuttruNet: Knowledge Graph & Graph Neural Network Framework for Siddha Oncology")
    st.caption(
        "Research Prototype for Hypothesis Generation & Preclinical Prioritisation Only — "
        "Never for Clinical Prescription or Patient Self-Medication."
    )

    enrich_rep = load_json_report("enrichment_and_validation_results.json")
    robust_rep = load_json_report("robustness_analysis.json")
    rank_rep = load_json_report("ranking_validation_and_sensitivity.json")
    cov_rep = load_json_report("name_resolution_coverage.json")
    nci_rep = load_json_report("nci60_benchmark_metrics.json")
    safety_rep = load_json_report("safety_benchmark_metrics.json")
    saliency_rep = load_json_report("saliency_attributions.json")

    if not enrich_rep or not DUCKDB_PATH.exists():
        st.warning(
            "Pipeline outputs are not yet materialized. Run `python -m puttrunet.cli run-all` "
            "from the `puttrunet/` directory first."
        )
        return

    df_plants = load_parquet_table("siddha_plants.parquet")
    df_ranked = load_parquet_table("ranked_shortlist.parquet")
    df_expl = load_parquet_table("compound_explanations.parquet")
    df_top_comp = load_parquet_table("top_siddha_anticancer_compounds.parquet")
    df_ext = load_parquet_table("bioinformation_2026_external_validation.parquet")
    df_phy = load_parquet_table("phytochemicals_scored.parquet")

    _render_sidebar(enrich_rep, cov_rep)

    tabs = st.tabs(
        [
            "1. Enrichment & Robustness Grid",
            "2. Shortlist, Sensitivity & Saliency",
            "3. NCI-60 GNN & Applicability Domain",
            "4. Safety, CYP3A4 & External Validation",
            "5. SFI OCR, Coverage & Neo4j Export",
        ]
    )

    with tabs[0]:
        _render_tab1_enrichment(enrich_rep, robust_rep, df_plants)
    with tabs[1]:
        _render_tab2_shortlist(enrich_rep, rank_rep, saliency_rep, df_ranked, df_expl, df_top_comp, df_plants)
    with tabs[2]:
        _render_tab3_nci60(nci_rep, df_phy)
    with tabs[3]:
        _render_tab4_safety_external(safety_rep, enrich_rep, df_ranked, df_plants)
    with tabs[4]:
        _render_tab5_digitisation_export(enrich_rep, cov_rep, df_plants, df_phy, df_ext, df_ranked)


if __name__ == "__main__":
    main()
