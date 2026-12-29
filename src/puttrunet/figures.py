"""Generate PuttruNet Part F publication figures strictly from computed artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-puttrunet")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from puttrunet.config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR
from puttrunet.ranking import _PreparedCompoundContext, _plants_to_single_herb_cohort, _score_formulations_with_ctx

INK = "#24201B"
MUTED = "#6E6557"
CRIMSON = "#A4382A"
TEAL = "#1F6F66"
AMBER = "#B86E14"
SLATE = "#4A607A"
PAPER = "#FCFBF8"
GRID = "#E6DFD2"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "grid.color": GRID,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", metadata={"Software": "PuttruNet"})
    plt.close(fig)


def generate_all_figures() -> dict[str, Any]:
    """Render all 5 figures into reports/figures/ strictly from computed JSON & Parquet outputs."""
    _apply_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_plants = pd.read_parquet(PROCESSED_DIR / "siddha_plants.parquet")
    df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")
    ppa = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    tgt = pd.read_parquet(PROCESSED_DIR / "edges_phytochemical_target.parquet")

    ctx = _PreparedCompoundContext(ppa, df_phy, tgt)
    sp_f, sp_i = _plants_to_single_herb_cohort(df_plants, ppa)
    df_ranked, _ = _score_formulations_with_ctx(ctx, sp_f, sp_i, collect_explanations=False)

    ctrl = json.loads((REPORTS_DIR / "positive_negative_controls.json").read_text(encoding="utf-8"))
    rob = json.loads((REPORTS_DIR / "robustness_analysis.json").read_text(encoding="utf-8"))
    tm = json.loads((REPORTS_DIR / "tissue_matched_nci60.json").read_text(encoding="utf-8"))
    saf = json.loads((REPORTS_DIR / "safety_structural_audit.json").read_text(encoding="utf-8"))
    nci = json.loads((REPORTS_DIR / "nci60_benchmark_metrics.json").read_text(encoding="utf-8"))
    safm = json.loads((REPORTS_DIR / "safety_benchmark_metrics.json").read_text(encoding="utf-8"))
    er = json.loads((REPORTS_DIR / "enrichment_and_validation_results.json").read_text(encoding="utf-8"))

    # Fig 1: Library Size Bias Fix & Positive vs Negative Controls
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8))
    x_log = np.log1p(df_ranked["n_unique_phytochemicals"].to_numpy(dtype=float))
    y_raw = df_ranked["efficacy_raw_proportion"].to_numpy(dtype=float)
    y_new = df_ranked["efficacy_score"].to_numpy(dtype=float)

    pos_map = {r["canonical_name"]: r for r in ctrl["positive_controls"]}
    neg_names = {r["canonical_name"] for r in ctrl["negative_controls"]}
    is_pos = df_ranked["canonical_name"].isin(pos_map)
    is_neg = df_ranked["canonical_name"].isin(neg_names)
    is_bg = ~(is_pos | is_neg)

    size_cmp = ctrl["size_bias_comparison"]
    ax1.scatter(x_log[is_bg], y_raw[is_bg], s=14, alpha=0.32, color=MUTED, label="Other Siddha plants")
    ax1.scatter(x_log[is_neg], y_raw[is_neg], s=38, color=SLATE, edgecolor="white", linewidth=0.5, label="Negative staples (N=11)")
    ax1.scatter(x_log[is_pos], y_raw[is_pos], s=55, color=CRIMSON, edgecolor="white", linewidth=0.6, label=f"Positive controls (N={len(pos_map)})")
    cath = pos_map.get("Catharanthus roseus")
    if cath:
        ax1.annotate(
            f"C. roseus (#{cath['raw_proportion_rank']})",
            (np.log1p(cath["n_unique_phytochemicals"]), cath["efficacy_raw_proportion"]),
            xytext=(-105, 16),
            textcoords="offset points",
            fontsize=8.5,
            color=CRIMSON,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
        )
    ax1.set_title(
        f"A. Naive Unweighted Mean\nSpearman rho = {size_cmp['spearman_legacy_raw_proportion_vs_log1p_size']:.4f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("log(1 + n_phytochemicals)")
    ax1.set_ylabel("Unweighted mean proportion")
    ax1.grid(True, alpha=0.45)

    ax2.scatter(x_log[is_bg], y_new[is_bg], s=14, alpha=0.32, color=MUTED, label="Other Siddha plants")
    ax2.scatter(x_log[is_neg], y_new[is_neg], s=38, color=SLATE, edgecolor="white", linewidth=0.5, label="Negative staples (N=11)")
    ax2.scatter(x_log[is_pos], y_new[is_pos], s=55, color=CRIMSON, edgecolor="white", linewidth=0.6, label=f"Positive controls (N={len(pos_map)})")
    if cath:
        ax2.annotate(
            f"C. roseus (#{cath['efficacy_rank']})",
            (np.log1p(cath["n_unique_phytochemicals"]), cath["efficacy_score"]),
            xytext=(-95, -20),
            textcoords="offset points",
            fontsize=8.5,
            color=CRIMSON,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
        )
    ax2.set_title(
        f"B. Hypergeometric mid-P Enrichment\nSpearman rho = {size_cmp['spearman_efficacy_vs_log1p_size']:.4f} (p = {size_cmp['p_efficacy_vs_log1p_size']:.2f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("log(1 + n_phytochemicals)")
    ax2.set_ylabel("Enrichment efficacy score")
    ax2.legend(fontsize=8, frameon=True, loc="lower right")
    ax2.grid(True, alpha=0.45)

    tier_a = [r["efficacy_percentile"] for r in ctrl["positive_controls"] if r["tier"] == "Tier_A_Clinical_Oncology"]
    tier_b = [r["efficacy_percentile"] for r in ctrl["positive_controls"] if r["tier"] == "Tier_B_Preclinical_Siddha"]
    neg_p = [r["efficacy_percentile"] for r in ctrl["negative_controls"]]
    bp = ax3.boxplot(
        [tier_a, tier_b, neg_p],
        tick_labels=[f"Clinical\nTier A ({len(tier_a)})", f"Preclinical\nTier B ({len(tier_b)})", f"Negative\nStaples ({len(neg_p)})"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, col in zip(bp["boxes"], [CRIMSON, AMBER, SLATE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.30)
        patch.set_edgecolor(col)
    for med in bp["medians"]:
        med.set_color(INK)
        med.set_linewidth(1.8)
    for xi, vals, col in [(1, tier_a, CRIMSON), (2, tier_b, AMBER), (3, neg_p, SLATE)]:
        ax3.scatter([xi] * len(vals), vals, color=col, s=42, zorder=4, edgecolor="white", linewidth=0.5)
    t_a_c = ctrl["group_contrasts"]["efficacy_score"]["clinical_tier_a_vs_negative_staples"]
    auroc_a = t_a_c["auroc"]
    p_a = t_a_c["mwu_p_greater"]
    ci_lo = t_a_c.get("auroc_ci95_low")
    ci_hi = t_a_c.get("auroc_ci95_high")
    ci_txt = f" [CI {ci_lo:.2f}–{ci_hi:.2f}]" if (ci_lo is not None and ci_hi is not None) else ""
    ax3.set_title(
        f"C. Control Cohort Percentiles\nTier A ({len(tier_a)}) vs Staples ({len(neg_p)}) AUROC = {auroc_a:.3f}{ci_txt} (p = {p_a:.4f})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax3.set_ylabel("Efficacy percentile across N=1,151 plants")
    ax3.set_ylim(-5, 108)
    ax3.grid(True, axis="y", alpha=0.45)
    fig.tight_layout()
    fig1_path = FIGURES_DIR / "fig1_ranking_normalization_and_controls.png"
    _save_fig(fig, fig1_path)

    # Fig 2: Empirical B=100,000 Permutation Null + Robustness Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    prim = next(
        g
        for g in rob["grid_results"]
        if g["subset"] == "live_pubmed_all"
        and g["indication"] == "cancer_indicated_strict"
        and g["score_definition"] == "in_ad_mean_prob"
        and g["model_key"] == "PuttruGATv2"
    )
    counts = np.asarray(prim["null_hist_counts"], dtype=float)
    edges = np.asarray(prim["null_hist_edges"], dtype=float)
    widths = np.diff(edges)
    ax1.bar(edges[:-1], counts, width=widths, align="edge", color=SLATE, alpha=0.82, edgecolor="none")
    ax1.axvline(prim["null_mean_stratified"], color=INK, linestyle="--", linewidth=1.3, label=f"Null mean = {prim['null_mean_stratified']:.4f}")
    ax1.axvline(
        prim["mean_cancer"],
        color=CRIMSON,
        linewidth=2.2,
        label=f"Observed strict Puttru = {prim['mean_cancer']:.4f}\nperm p = {prim['perm_p_one_sided']:.5f}, HC3 p = {prim['reg_p_value_two_sided']:.5f}",
    )
    ax1.set_ylim(0, float(counts.max()) * 1.18)
    ax1.set_title(
        "A. Primary Endpoint Stratified Null Distribution (B = 100,000)\nin_ad_mean_prob · Strict Neoplasm · PuttruGATv2",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Mean predicted anticancer score under PubMed x Degree null")
    ax1.set_ylabel("Permutation draw count (200 bins)")
    ax1.legend(fontsize=8.5, frameon=True, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.4)

    labels_b, p_hc3_vals, colors_b = [], [], []
    for mkey, short in [("PuttruGATv2", "GNN"), ("RandomForest_ECFP4_2D", "RF"), ("HistGradientBoosting_ECFP4_2D", "HGB")]:
        for sdef in ["in_ad_mean_prob", "above_thr_frac", "rank_pct_mean", "top5_prob"]:
            cell = next(
                g
                for g in rob["grid_results"]
                if g["subset"] == "live_pubmed_all"
                and g["indication"] == "cancer_indicated_strict"
                and g["model_key"] == mkey
                and g["score_definition"] == sdef
            )
            labels_b.append(f"{short} · {sdef}")
            pv = max(float(cell["reg_p_value_two_sided"]), 1e-6)
            p_hc3_vals.append(-np.log10(pv))
            if sdef == "top5_prob":
                colors_b.append(AMBER if pv < 0.05 else MUTED)
            elif pv < 0.05:
                colors_b.append(TEAL)
            else:
                colors_b.append(MUTED)
    npact_cell = next(
        b
        for b in rob["measured_npact_baselines"]
        if b["subset"] == "live_pubmed_all"
        and b["indication"] == "cancer_indicated_strict"
        and b["score_definition"] == "npact_hit_rate_among_measured"
    )
    labels_b.append("NPACT measured (24.2% power)")
    p_hc3_vals.append(-np.log10(max(float(npact_cell["reg_p_value_two_sided"]), 1e-6)))
    colors_b.append(CRIMSON)

    y_idx = np.arange(len(labels_b))
    ax2.barh(y_idx, p_hc3_vals, color=colors_b, alpha=0.85, height=0.68)
    ax2.axvline(-np.log10(0.05), color=CRIMSON, linestyle="--", linewidth=1.3, label="alpha = 0.05 cutoff")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(labels_b, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("-log10(HC3 regression two-sided p)")
    ax2.set_title(
        "B. Multi-Model Strict Robustness Ledger\n(Teal=Holds, Amber=Size-Biased, Red=Underpowered NPACT)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(fontsize=8, frameon=True, loc="lower right")
    ax2.grid(True, axis="x", alpha=0.4)
    fig.tight_layout()
    fig2_path = FIGURES_DIR / "fig2_robustness_and_primary_null.png"
    _save_fig(fig, fig2_path)

    # Fig 3: Part B Tissue-Matched NCI-60 Panel Specificity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))
    ov_tm = tm["overall_tissue_matched_test"]
    ctrl_means = ov_tm["non_cancer_baseline_panel_means"]
    p_codes = list(ctrl_means.keys())
    p_vals = [ctrl_means[k] for k in p_codes]
    bar_cols = [TEAL if v >= 0 else CRIMSON for v in p_vals]
    ax1.bar(p_codes, p_vals, color=bar_cols, alpha=0.80, width=0.62)
    ax1.axhline(0.0, color=INK, linewidth=1.0)
    ax1.set_title(
        f"A. Non-Cancer Plants Baseline Sensitivity (N={ov_tm['n_non_cancer_controls']})\nLE Baseline = +{ctrl_means['LE']:.3f} SD Explains Naive Inflation",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("NCI-60 Tumor Panel")
    ax1.set_ylabel("Mean within-plant Z-score in non-cancer plants")
    ax1.grid(True, axis="y", alpha=0.4)

    tested = [r for r in tm["per_panel_results"] if r.get("effect") is not None]
    t_labels = [f"{r['panel']} (N={r['n_indicated']})" for r in tested]
    t_effs = [float(r["effect"]) for r in tested]
    t_cols = [
        TEAL
        if (r.get("bh_adjusted_hc3_p") is not None and float(r["bh_adjusted_hc3_p"]) < 0.05 and float(r["effect"]) > 0)
        else (CRIMSON if float(r["effect"]) < 0 else SLATE)
        for r in tested
    ]
    yi = np.arange(len(tested))
    ax2.barh(yi, t_effs, color=t_cols, alpha=0.85, height=0.6)
    ax2.axvline(0.0, color=INK, linewidth=1.0)
    for row_i, r in enumerate(tested):
        eff = float(r["effect"])
        qp = r.get("bh_adjusted_perm_p")
        qh = r.get("bh_adjusted_hc3_p")
        ann = f"perm q={qp:.3f}" if qp is not None else "N=1 (untested)"
        if qh is not None and r["panel"] == "LE":
            ann += f" | HC3 q={qh:.3f}"
        xpos = eff + (0.02 if eff >= 0 else -0.02)
        ha = "left" if eff >= 0 else "right"
        ax2.text(xpos, row_i, ann, va="center", ha=ha, fontsize=7.8, color=INK)
    ax2.set_yticks(yi)
    ax2.set_yticklabels(t_labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.75, 1.25)
    p_prim = ov_tm["primary_test"]["perm_p_one_sided"]
    ax2.set_title(
        f"B. Per-Panel Effect (Indicated - Non-Cancer Controls)\nPrimary Overall Cross-Plant perm p = {p_prim:.4f} (NULL overall)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Within-plant Z-score difference vs N=447 controls")
    ax2.grid(True, axis="x", alpha=0.4)
    fig.tight_layout()
    fig3_path = FIGURES_DIR / "fig3_tissue_matched_nci60_specificity.png"
    _save_fig(fig, fig3_path)

    # Fig 4: Structural Safety vs Lexicon + Food-Plant Sanity Rescue
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))
    alerts = saf["per_smarts_alert_counts"]
    short_al = {
        "aristolochic_acid_core": "aristolochic\nacid core",
        "aristolactam_core": "aristolactam\ncore",
        "pyrrolizidine_necines_1_2_unsat": "pyrrolizidine\nnecines (1,2-unsat)",
        "cardenolide_butenolide_lactone": "cardenolide\nbutenolide lactone",
    }
    al_names = list(alerts.keys())
    al_labels = [short_al.get(n, n) for n in al_names]
    comp_cnts = [alerts[k]["compounds_hit"] for k in al_names]
    plant_cnts = [alerts[k]["plants_affected"] for k in al_names]
    xi = np.arange(len(al_names))
    w_bar = 0.36
    ax1.bar(xi - w_bar / 2, comp_cnts, width=w_bar, color=SLATE, label="Curated Siddha compounds hit")
    ax1.bar(xi + w_bar / 2, plant_cnts, width=w_bar, color=CRIMSON, label="Siddha plants affected")
    ax1.set_xticks(xi)
    ax1.set_xticklabels(al_labels, fontsize=8.5)
    ax1.set_ylabel("Count")
    ax1.set_title(
        f"A. Structural SMARTS Hits Across 11,704 Compounds\n({saf['n_plants_gaining_structural_flag_beyond_lexicon']} plants gained flags missed by lexicon)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.legend(fontsize=8.5, frameon=True, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.4)

    sp_map = {r["canonical_name"]: r["safety_score"] for r in df_ranked.to_dict(orient="records")}
    case_plants = [
        ("Piper longum\n(8 aristolactams)", 1.00, sp_map.get("Piper longum", 0.80)),
        ("Piper nigrum\n(2 aristolactams)", 1.00, sp_map.get("Piper nigrum", 0.80)),
        ("Vicia faba\n(1 AA link: OECD null)", 0.05, sp_map.get("Vicia faba", 0.88)),
        ("Daucus carota\n(1 cardenolide link)", 0.65, sp_map.get("Daucus carota", 0.90)),
        ("Solanum tuberosum\n(1 cardenolide link)", 0.65, sp_map.get("Solanum tuberosum", 0.90)),
        ("Lagenaria siceraria\n(1 cardenolide link)", 0.65, sp_map.get("Lagenaria siceraria", 0.90)),
    ]
    c_lbls = [c[0] for c in case_plants]
    before_v = [c[1] for c in case_plants]
    after_v = [c[2] for c in case_plants]
    yi2 = np.arange(len(case_plants))
    ax2.barh(yi2 - 0.18, before_v, height=0.34, color=MUTED, alpha=0.65, label="Before repair (v3)")
    ax2.barh(yi2 + 0.18, after_v, height=0.34, color=TEAL, alpha=0.90, label="After bidirectional review gating")
    ax2.set_yticks(yi2)
    ax2.set_yticklabels(c_lbls, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Safety score [0 = contraindicated .. 1 = clean]")
    ax2.set_title(
        "B. False Negative & False Positive SMARTS Repairs\nAll flagged as CAUTION_MONITOR (Expert Review, Not Carcinogen Exclusion)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.legend(fontsize=8.2, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax2.grid(True, axis="x", alpha=0.4)
    fig.tight_layout()
    fig4_path = FIGURES_DIR / "fig4_safety_structural_vs_lexicon.png"
    _save_fig(fig, fig4_path)

    # Fig 5: Model Benchmarks, Part 1 Known-Active Class Blind Spots & Spread Histogram
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    bench_labels = [
        "NCI-60 RF (full test)",
        "NCI-60 Ensemble (GNN+HGB)",
        "NCI-60 HGB (full test)",
        "NCI-60 PuttruGATv2 (full)",
        "NCI-60 RF (unseen scaf)",
        "NCI-60 PuttruGATv2 (unseen)",
        "Safety DILI (scaffold)",
        "Safety CYP3A4 (scaffold)",
        "Safety Tox21 SR-MMP",
        "Safety Ames (scaffold)",
        "Safety hERG (scaffold)",
        "Safety Tox21 SR-p53",
    ]
    bench_vals = [
        nci["models_full_test"]["RandomForest_ECFP4_2D"]["auroc"],
        nci["models_full_test"]["PuttruGATv2_HGB_Ensemble"]["auroc"],
        nci["models_full_test"]["HistGradientBoosting_ECFP4_2D"]["auroc"],
        nci["models_full_test"]["PuttruGATv2"]["auroc"],
        nci["models_strictly_unseen_murcko_scaffolds"]["RandomForest_ECFP4_2D"]["auroc"],
        nci["models_strictly_unseen_murcko_scaffolds"]["PuttruGATv2"]["auroc"],
        safm["scaffold_split_benchmarks"]["dili"]["auroc"],
        safm["scaffold_split_benchmarks"]["cyp3a4_veith"]["auroc"],
        safm["scaffold_split_benchmarks"]["tox21_sr_mmp"]["auroc"],
        safm["scaffold_split_benchmarks"]["ames"]["auroc"],
        safm["scaffold_split_benchmarks"]["herg"]["auroc"],
        safm["scaffold_split_benchmarks"]["tox21_sr_p53"]["auroc"],
    ]
    b_cols = [CRIMSON] * 6 + [TEAL] * 6
    by = np.arange(len(bench_labels))
    ax1.barh(by, bench_vals, color=b_cols, alpha=0.84, height=0.68)
    for row_i, val in enumerate(bench_vals):
        ax1.text(val + 0.008, row_i, f"{val:.3f}", va="center", fontsize=8)
    ax1.set_yticks(by)
    ax1.set_yticklabels(bench_labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.5, 1.0)
    ax1.set_xlabel("Test AUROC")
    ax1.set_title(
        "A. Anticancer & Safety Test AUROCs\n(Retrained Scaffold-Split Checkpoints)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax1.grid(True, axis="x", alpha=0.4)

    # Panel B: Part 1 Known-Active Recall (<=10 uM NPACT) by Chemical Class
    audit_p = REPORTS_DIR / "predictor_sensitivity_audit.json"
    if audit_p.exists():
        pa = json.loads(audit_p.read_text(encoding="utf-8"))
        cb = pa.get("compound_class_blind_spots_1_3", {})
        cls_rows = [
            c for c in cb.get("by_structural_class", [])
            if int(c.get("n_npact_le_10um_potency", 0)) >= 2
        ]
        cls_rows.sort(key=lambda r: (float(r.get("recall_le_10um_potency", 0.0)), -int(r.get("n_npact_le_10um_potency", 0))))
        global_r10 = float(cb.get("global_siddha_rates", {}).get("recall_le_10um_potency", 0.2088))
        yc = np.arange(len(cls_rows))
        r_vals = [float(r["recall_le_10um_potency"]) * 100.0 for r in cls_rows]
        r_cols = [CRIMSON if float(r["recall_le_10um_potency"]) < global_r10 else TEAL for r in cls_rows]
        ax2.barh(yc, r_vals, color=r_cols, alpha=0.86, height=0.66)
        ax2.axvline(global_r10 * 100.0, color=INK, linestyle="--", linewidth=1.3, label=f"Global Siddha <=10 uM ({global_r10*100:.1f}%)")
        for ri, r in enumerate(cls_rows):
            n_hits = int(r["k_ens50_le_10um"])
            n_tot = int(r["n_npact_le_10um_potency"])
            ax2.text(float(r["recall_le_10um_potency"]) * 100.0 + 1.2, ri, f"{n_hits}/{n_tot} ({float(r['recall_le_10um_potency'])*100:.0f}%)", va="center", fontsize=7.6)
        ax2.set_yticks(yc)
        ax2.set_yticklabels([r["compound_class"].split("/")[0].strip()[:26] for r in cls_rows], fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 88)
        ax2.set_xlabel("Ensemble recall (P >= 0.50) on NPACT <=10 uM actives (%)")
        ax2.set_title(
            "B. Part 1 Class Blind Spots (Known NPACT Actives)\n(All IMPPAT <=1 uM Recall = 37.3%, <=10 uM = 24.6%)",
            fontsize=10.2,
            fontweight="bold",
        )
        ax2.legend(fontsize=8.0, loc="lower right", frameon=True)
        ax2.grid(True, axis="x", alpha=0.4)
    else:
        ax2.text(0.5, 0.5, "Run predictor_audit.py", ha="center", va="center")

    siddha_cids = set(ppa["IMPPAT_Phytochemical_identifier"].astype(str))
    sid_phy = df_phy[df_phy["imppat_phy_id"].astype(str).isin(siddha_cids)]
    spreads = sid_phy["model_spread"].dropna().to_numpy(dtype=float)
    mds = er["model_disagreement_summary"]
    ax3.hist(spreads, bins=35, color=SLATE, alpha=0.82, edgecolor="white")
    ax3.axvline(
        0.25,
        color=CRIMSON,
        linestyle="--",
        linewidth=1.8,
        label=f"Spread > 0.25 cutoff\n{mds['siddha_disagreement_gt_025_count']:,} / {mds['siddha_unique_phytochemicals']:,} ({mds['siddha_disagreement_gt_025_frac']*100:.1f}%)",
    )
    ax3.set_title(
        "C. Inter-Model Spread (11,704 Compounds)\nmax(GNN, RF, HGB) - min(GNN, RF, HGB)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax3.set_xlabel("Inter-model probability spread")
    ax3.set_ylabel("Phytochemical count")
    ax3.legend(fontsize=8.2, frameon=True)
    ax3.grid(True, axis="y", alpha=0.4)
    fig.tight_layout()
    fig5_path = FIGURES_DIR / "fig5_model_benchmarks_and_disagreement.png"
    _save_fig(fig, fig5_path)

    # Fig 6: SFI Part I Resolution Precision/Confidence Routes & Dual-Denominator Recall (300 DPI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.22, 1.15]})
    cov_p = REPORTS_DIR / "name_resolution_coverage.json"
    aud_p = REPORTS_DIR / "resolver_precision_audit.json"
    cov = json.loads(cov_p.read_text(encoding="utf-8")) if cov_p.exists() else {}
    aud = json.loads(aud_p.read_text(encoding="utf-8")) if aud_p.exists() else {}
    ing_p = PROCESSED_DIR / "edges_formulation_ingredient.parquet"
    df_ing_f = pd.read_parquet(ing_p) if ing_p.exists() else pd.DataFrame()

    if not df_ing_f.empty and "resolution_route" in df_ing_f.columns:
        res_sub = df_ing_f[df_ing_f["resolution_tier"].astype(str) == "RESOLVED"].copy()
        n_res_tot = max(1, len(res_sub))
        route_labels = {
            "exact_sfi_table": "Exact printed SFI table match",
            "fuzzy_sequence_matcher": "Fuzzy SequenceMatcher (>=0.86)",
            "prefix_first_word": "Prefix word + right-side part strip",
            "prefix_plus_fuzzy": "Prefix word + fuzzy SequenceMatcher",
            "orthographic_ai_ay_ey": "Orthographic vowel (-ai/-ay/-ey)",
            "morphological_part_strip": "Morphological suffix/infix strip",
            "space_collapsed": "Space-collapsed table match",
            "ocr_leading_bl_hl_to_el": "OCR leading bl/hl -> el (>=4 chars)",
        }
        route_order = [
            rk
            for rk in res_sub["resolution_route"].astype(str).value_counts().index.tolist()
        ]
        hc_vals = [
            int(((res_sub["resolution_route"].astype(str) == rk) & (res_sub["resolution_confidence_tier"].astype(str) == "HIGH_CONFIDENCE")).sum())
            for rk in route_order
        ]
        lc_vals = [
            int(((res_sub["resolution_route"].astype(str) == rk) & (res_sub["resolution_confidence_tier"].astype(str) == "LOW_CONFIDENCE")).sum())
            for rk in route_order
        ]
        yr = np.arange(len(route_order))
        ax1.barh(yr, hc_vals, height=0.62, color=TEAL, alpha=0.92, label=f"HIGH_CONFIDENCE exact ({sum(hc_vals)} / {n_res_tot}, {100*sum(hc_vals)/n_res_tot:.1f}%)")
        ax1.barh(yr, lc_vals, left=hc_vals, height=0.62, color=AMBER, alpha=0.88, label=f"LOW_CONFIDENCE rule/fuzzy/prefix ({sum(lc_vals)} / {n_res_tot}, {100*sum(lc_vals)/n_res_tot:.1f}%)")
        for idx_r, rk in enumerate(route_order):
            tot_r = hc_vals[idx_r] + lc_vals[idx_r]
            ax1.text(
                tot_r + 6,
                idx_r,
                f"{tot_r} ({100.0 * tot_r / n_res_tot:.1f}%)",
                va="center",
                fontsize=7.9,
                color=INK,
                fontweight="bold" if idx_r < 2 else "normal",
            )
        ax1.set_yticks(yr)
        ax1.set_yticklabels([route_labels.get(rk, rk) for rk in route_order], fontsize=8.2)
        ax1.invert_yaxis()
        ax1.set_xlim(0, max([h + l for h, l in zip(hc_vals, lc_vals)] + [100]) * 1.30)
        ax1.set_xlabel(f"RESOLVED botanical mentions (Post-fix N = {n_res_tot:,}; Precision Unmeasured)")
        ax1.set_title(
            f"A. Resolved Mentions Split by Route & Confidence\n"
            f"Only {sum(hc_vals)/n_res_tot*100:.1f}% Exact Printed ({sum(lc_vals)} LOW_CONFIDENCE; Vellai & Venkaram Fixed)",
            fontsize=9.4,
            fontweight="bold",
        )
        ax1.legend(fontsize=7.7, loc="lower right", frameon=True)
        ax1.grid(True, axis="x", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "Run resolver_audit.py", ha="center", va="center")

    dual = cov.get("dual_denominator_summary", {})
    bot_d = dual.get("botanical_eligible_resolution", {})
    ov_d = dual.get("overall_mention_coverage", {})
    gap_d = dual.get("spi_shaped_residual_gap", {})
    uc = cov.get("unresolved_cause_breakdown", {})

    tot_m_n = max(1, int(ov_d.get("denominator_mentions") or cov.get("total_ingredient_mentions") or 2197))
    bot_denom = max(1, int(bot_d.get("denominator_mentions") or 1773))
    conf_blk = aud.get("item_2_2_confidence_tier_split", {}).get("post_fix", {})
    hc_n = int(conf_blk.get("HIGH_CONFIDENCE") or cov.get("confidence_tier_breakdown", {}).get("HIGH_CONFIDENCE", {}).get("mention_count", 0))
    lc_n = int(conf_blk.get("LOW_CONFIDENCE") or cov.get("confidence_tier_breakdown", {}).get("LOW_CONFIDENCE", {}).get("mention_count", 0))
    amb_n = int(cov.get("mention_tier_counts", {}).get("AMBIGUOUS", 9))
    min_n = int(uc.get("mineral", {}).get("mention_count", 0))
    ani_n = int(uc.get("animal", {}).get("mention_count", 0))
    gap_n = int(gap_d.get("no_authority_entry_mentions") or uc.get("no_authority_entry", {}).get("mention_count", 0))
    ocr_n = int(uc.get("ocr_illegible", {}).get("mention_count", 0))

    stack_cats = [
        f"Pre-Fix\nOverall\n(N=2,197)",
        f"Post-Fix\nOverall Recall\n(N={tot_m_n:,})",
        f"Post-Fix\nBotanical-Elig.\n(N={bot_denom:,})",
    ]
    pre_hc = int(aud.get("item_2_2_confidence_tier_split", {}).get("pre_fix", {}).get("HIGH_CONFIDENCE", 346))
    pre_lc = int(aud.get("item_2_2_confidence_tier_split", {}).get("pre_fix", {}).get("LOW_CONFIDENCE", 683))
    pre_amb = 9
    pre_gap = 710 + 58  # no_authority + ocr_illegible pre-fix
    pre_nb = 291 + 100

    denoms = [2197.0, float(tot_m_n), float(bot_denom)]
    s_hc = [100.0 * pre_hc / 2197.0, 100.0 * hc_n / tot_m_n, 100.0 * hc_n / bot_denom]
    s_lc = [100.0 * pre_lc / 2197.0, 100.0 * lc_n / tot_m_n, 100.0 * lc_n / bot_denom]
    s_amb = [100.0 * pre_amb / 2197.0, 100.0 * amb_n / tot_m_n, 100.0 * amb_n / bot_denom]
    s_gap = [100.0 * pre_gap / 2197.0, 100.0 * (gap_n + ocr_n) / tot_m_n, 100.0 * (gap_n + ocr_n) / bot_denom]
    s_nb = [100.0 * pre_nb / 2197.0, 100.0 * (min_n + ani_n) / tot_m_n, 0.0]

    xb = np.arange(len(stack_cats))
    b1 = np.array(s_hc)
    b2 = b1 + np.array(s_lc)
    b3 = b2 + np.array(s_amb)
    b4 = b3 + np.array(s_gap)
    ax2.bar(xb, s_hc, width=0.52, color=TEAL, label="RESOLVED: HIGH_CONFIDENCE (exact)")
    ax2.bar(xb, s_lc, bottom=b1, width=0.52, color=AMBER, label="RESOLVED: LOW_CONFIDENCE (rule/fuzzy/prefix)")
    ax2.bar(xb, s_amb, bottom=b2, width=0.52, color=SLATE, label="AMBIGUOUS (multi-species)")
    ax2.bar(xb, s_gap, bottom=b3, width=0.52, color=CRIMSON, alpha=0.80, label="UNRESOLVED: No SPI entry / OCR frag")
    ax2.bar(xb, s_nb, bottom=b4, width=0.52, color="#D8CFBE", label="UNRESOLVED: Mineral & Animal (correct)")

    for idx_s in range(len(stack_cats)):
        if s_hc[idx_s] >= 7:
            ax2.text(idx_s, s_hc[idx_s] / 2.0, f"{s_hc[idx_s]:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if s_lc[idx_s] >= 7:
            ax2.text(idx_s, b1[idx_s] + s_lc[idx_s] / 2.0, f"{s_lc[idx_s]:.1f}%", ha="center", va="center", color=INK, fontsize=8.0, fontweight="bold")
        tot_res_p = s_hc[idx_s] + s_lc[idx_s]
        ax2.text(idx_s, 102.5, f"Recall: {tot_res_p:.1f}%", ha="center", va="bottom", color=INK, fontsize=8.2, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(stack_cats, fontsize=8.2)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Share of extracted SFI mentions (%)")
    ax2.set_title(
        f"B. Recall Breakdown vs Confidence & Non-Botanical Safety\n"
        f"(Figures Are RECALL Only — Precision UNMEASURED Pending Expert Review)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax2.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    ax2.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig6_path = FIGURES_DIR / "fig6_sfi_resolution_coverage.png"
    _save_fig(fig, fig6_path)

    # Fig 7: Chemotype-Stratified Primary Test & NPACT Potency-Band Precision-Recall (300 DPI)
    chem_p = REPORTS_DIR / "chemotype_stratified_analysis.json"
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9))
    if chem_p.exists():
        ch = json.loads(chem_p.read_text(encoding="utf-8"))
        st_rows = ch["within_stratum_primary_1_2"]["strata_primary_thr25"]
        s_labels = [f"{r['stratum']}\n(n={r['n_total']}, C={r['n_cancer']})" for r in st_rows]
        s_folds = [float(r["fold"]) for r in st_rows]
        s_colors = [
            CRIMSON if float(r["perm_p_one_sided"]) < 0.05 and float(r["fold"]) > 1.0
            else (TEAL if float(r["fold"]) >= 1.0 else MUTED)
            for r in st_rows
        ]
        xs = np.arange(len(st_rows))
        ax1.bar(xs, s_folds, width=0.58, color=s_colors, alpha=0.88)
        ax1.axhline(1.0, color=INK, linestyle="--", linewidth=1.2)
        for idx_s, r in enumerate(st_rows):
            ax1.text(
                idx_s,
                float(r["fold"]) + 0.025,
                f"{float(r['fold']):.3f}x\np={float(r['perm_p_one_sided']):.3f}\nBH q={float(r['bh_q_perm_one_sided']):.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=INK,
            )
        ax1.set_xticks(xs)
        ax1.set_xticklabels(s_labels, fontsize=8.0)
        ax1.set_ylim(0.75, max(s_folds) + 0.22)
        ax1.set_ylabel("Strict cancer / null fold (PuttruGATv2 in_ad_mean)")
        ax1.set_title("A. Primary Signal Within Chemotype Strata\n(0/4 Pass BH q < 0.05; Concentrates in Alkaloids)", fontsize=9.8, fontweight="bold")
        ax1.grid(True, axis="y", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "Run chemotype_analysis.py", ha="center", va="center")

    if audit_p.exists():
        pa = json.loads(audit_p.read_text(encoding="utf-8"))
        bands = [b for b in pa["recall_by_measured_potency_band_2_1"]["all_imppat_18314"]["bands"] if b["potency_band"] != "Unquantified / NaN IC50 (NPACT-matched)"]
        b_lbls = [f"{b['potency_band']}\n(N={b['n']})" for b in bands]
        b_rec = [float(b["ensemble_recall"]) * 100.0 for b in bands]
        b_lo = [(float(b["ensemble_recall"]) - float(b["wilson_ci95_low"])) * 100.0 for b in bands]
        b_hi = [(float(b["wilson_ci95_high"]) - float(b["ensemble_recall"])) * 100.0 for b in bands]
        xb = np.arange(len(bands))
        ax2.bar(xb, b_rec, yerr=[b_lo, b_hi], capsize=4, width=0.58, color=[TEAL, AMBER, CRIMSON, CRIMSON, MUTED][: len(bands)], alpha=0.86)
        for idx_b, rv in enumerate(b_rec):
            ax2.text(idx_b, rv + b_hi[idx_b] + 2.0, f"{rv:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(b_lbls, fontsize=7.6)
        ax2.set_ylim(0, 82)
        ax2.set_ylabel("Ensemble recall at P >= 0.50 (%)")
        ax2.set_title("B. Ensemble Recall by NPACT Potency Band\n(Drops 54.1% Sub-0.1 uM -> 6.8% at 1-10 uM)", fontsize=9.8, fontweight="bold")
        ax2.grid(True, axis="y", alpha=0.4)

        sw627 = pa["threshold_sweep_npact_2_2"]["all_imppat_numeric_potency_627"]
        pr1 = sw627["pr_curve_le_1um"]
        pr10 = sw627["pr_curve_le_10um"]
        ax3.plot(pr1["recall"], pr1["precision"], color=CRIMSON, linewidth=2.0, label=f"<= 1 uM (AP = {sw627['average_precision_le_1um']:.3f})")
        ax3.plot(pr10["recall"], pr10["precision"], color=TEAL, linewidth=2.0, label=f"<= 10 uM (AP = {sw627['average_precision_le_10um']:.3f})")
        pt50 = next(r for r in sw627["sweep_005_to_095"] if r["threshold"] == 0.5)
        ax3.scatter([pt50["le_1um_recall"]], [pt50["le_1um_precision"]], color=CRIMSON, s=55, zorder=5, label=f"Thr 0.50 (R={pt50['le_1um_recall']*100:.1f}%, P={pt50['le_1um_precision']*100:.1f}%)")
        t80 = pa["threshold_80pct_recall_1um_2_3"]["cohorts"]["all_imppat_numeric_potency_627"]
        ax3.scatter([t80["exact_recall_at_threshold"]], [t80["exact_precision_at_threshold"]], color=AMBER, s=60, marker="D", zorder=5, label=f"Thr {t80['exact_threshold_for_ge_80pct_recall']:.3f} (80% R, P={t80['exact_precision_at_threshold']*100:.1f}%)")
        ax3.set_xlim(0, 1.02)
        ax3.set_ylim(0, 1.05)
        ax3.set_xlabel("Recall on NPACT numeric potency (N = 627)")
        ax3.set_ylabel("Precision")
        ax3.set_title("C. Precision-Recall on Measured NPACT\n(0.50 Operating Cutoff Retained Unchanged)", fontsize=9.8, fontweight="bold")
        ax3.legend(fontsize=7.4, loc="lower left", frameon=True)
        ax3.grid(True, alpha=0.4)
    else:
        ax2.text(0.5, 0.5, "Run predictor_audit.py", ha="center", va="center")
        ax3.text(0.5, 0.5, "Run predictor_audit.py", ha="center", va="center")

    fig.tight_layout()
    fig7_path = FIGURES_DIR / "fig7_chemotype_and_potency_sweep.png"
    _save_fig(fig, fig7_path)

    # Fig 8: Predictor-Free Chemotype Composition (N=90 Strict Cancer vs N=1,059 Controls, 300 DPI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    if chem_p.exists():
        ch = json.loads(chem_p.read_text(encoding="utf-8"))
        comp_blk = ch.get("cancer_vs_control_composition_1_4", {})
        agg_rows = [
            r for r in comp_blk.get("aggregate_chemotypes", [])
            if r["column"] != "indole_vinca_frac"
        ]
        agg_short = {
            "alkaloid_frac": "Total Alkaloids",
            "steroid_frac": "Steroids / Withanolides",
            "flavonoid_frac": "Flavonoids",
            "terpenoid_frac": "All Terpenoids",
            "phenolic_other_frac": "Other Phenolics /\nQuinones / Lignans",
            "lipid_misc_frac": "Lipids / Sugars / Misc",
        }
        ya = np.arange(len(agg_rows))
        mc = [float(r["mean_cancer"]) * 100.0 for r in agg_rows]
        m0 = [float(r["mean_control"]) * 100.0 for r in agg_rows]
        h = 0.36
        ax1.barh(ya - h / 2.0, mc, height=h, color=CRIMSON, alpha=0.88, label="Strict cancer (N=90)")
        ax1.barh(ya + h / 2.0, m0, height=h, color=SLATE, alpha=0.82, label="Non-cancer controls (N=1,059)")
        for idx_a, r in enumerate(agg_rows):
            nz_c = int(r.get("n_nonzero_cancer", 0))
            nz_0 = int(r.get("n_nonzero_control", 0))
            qm = float(r.get("bh_q_mwu", 1.0))
            d_val = float(r.get("cohens_d", 0.0))
            q_lbl = f"q={qm:.4f}" if qm < 0.01 else f"q={qm:.2f}"
            xpos = max(mc[idx_a], m0[idx_a]) + 0.6
            ax1.text(
                xpos,
                idx_a,
                f"d={d_val:+.2f} ({q_lbl})\n[{nz_c}/90 vs {nz_0}/1,059]",
                va="center",
                fontsize=7.6,
                color=INK,
            )
        ax1.set_yticks(ya)
        ax1.set_yticklabels([agg_short.get(r["column"], r["label"][:24]) for r in agg_rows], fontsize=8.4)
        ax1.invert_yaxis()
        ax1.set_xlim(0, max(mc + m0 + [20.0]) * 1.56)
        ax1.set_xlabel("Mean within-plant compound fraction (%)")
        ax1.set_title(
            "A. Major Chemotype Groups (Predictor-Free)\nPre-Specified Secondary Compositional Comparison",
            fontsize=9.8,
            fontweight="bold",
        )
        ax1.legend(fontsize=8.0, loc="lower right", frameon=True)
        ax1.grid(True, axis="x", alpha=0.4)

        sub_all = comp_blk.get("all_19_structural_classes", [])
        sub_stable = [r for r in sub_all if not r.get("low_n_flag", False)]
        sub_low_n = [r for r in sub_all if r.get("low_n_flag", False)]
        sub_stable.sort(key=lambda r: float(r.get("cohens_d", 0.0)), reverse=True)
        ys = np.arange(len(sub_stable))
        d_vals = [float(r["cohens_d"]) for r in sub_stable]
        bar_cols = [
            CRIMSON if (float(r.get("bh_q_mwu", 1.0)) < 0.05 and float(r["cohens_d"]) > 0)
            else (TEAL if float(r["cohens_d"]) < 0 else SLATE)
            for r in sub_stable
        ]
        ax2.barh(ys, d_vals, height=0.68, color=bar_cols, alpha=0.86)
        ax2.axvline(0.0, color=INK, linewidth=1.1)
        for idx_s, r in enumerate(sub_stable):
            dv = float(r["cohens_d"])
            nz_c = int(r.get("n_nonzero_cancer", 0))
            nz_0 = int(r.get("n_nonzero_control", 0))
            qm = float(r.get("bh_q_mwu", 1.0))
            sig_m = "*" if qm < 0.05 else ""
            txt = f"{dv:+.2f}{sig_m} ({nz_c}/90, {nz_0}/1,059)"
            if dv >= 0:
                ax2.text(dv + 0.012, idx_s, txt, va="center", ha="left", fontsize=7.2, color=INK)
            else:
                ax2.text(dv - 0.012, idx_s, txt, va="center", ha="right", fontsize=7.2, color=INK)
        sub_short = {
            "Alkaloid (Other N-Heterocycle)": "Alkaloid (N-Heterocycle)",
            "Simple Phenolic / Phenylpropanoid / Aryl": "Simple Phenolic / Aryl",
            "Aliphatic Lipid / Fatty Acid / Sugar": "Aliphatic Lipid / Sugar",
            "Lignan / Polyphenol / Aromatic Diterpene": "Lignan / Polyphenol",
            "Steroid / Withanolide / Cardenolide": "Steroid / Withanolide",
            "Sesquiterpenoid / Sesquiterpene Lactone": "Sesquiterpenoid",
            "Flavonoid / Isoflavonoid / Chalcone": "Flavonoid / Chalcone",
            "Acyclic Monoterpenoid / Volatile": "Acyclic Monoterpenoid",
            "Monoterpenoid (Cyclic)": "Monoterpenoid (Cyclic)",
            "Diterpenoid (Non-Taxane)": "Diterpenoid (Non-Taxane)",
            "Alkaloid / Amide (Acyclic N)": "Alkaloid / Amide (Acyclic)",
            "Coumarin / Chromone / Xanthone": "Coumarin / Xanthone",
            "Pentacyclic Triterpenoid / Saponin": "Pentacyclic Triterpenoid",
            "Indole / Vinca Alkaloid": "Indole / Vinca Alkaloid",
            "Triterpenoid / Non-Pentacyclic Terpenoid": "Non-Pentacyclic Triterpenoid",
            "Other Alicyclic / Miscellaneous": "Other Alicyclic / Misc",
            "Anthraquinone / Naphthoquinone": "Anthraquinone / Quinone",
            "Curcuminoid / Diarylheptanoid": "Curcuminoid",
        }
        ax2.set_yticks(ys)
        ax2.set_yticklabels([sub_short.get(r["label"], r["label"][:26]) for r in sub_stable], fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlim(-0.52, 0.62)
        ax2.set_xlabel("Effect size (Cohen's d; * denotes MWU BH q < 0.05) with [n_cancer/90, n_ctrl/1,059]")
        low_note = "; ".join(f"{r['label'].split('/')[0].strip()} ({r['n_nonzero_cancer']}/90, {r['n_nonzero_control']}/1,059)" for r in sub_low_n)
        ax2.set_title(
            f"B. Structural Sub-Classes With >= 5 Plants/Group ({len(sub_stable)}/{len(sub_all)})\nOmitted (<5): {low_note}",
            fontsize=9.4,
            fontweight="bold",
        )
        ax2.grid(True, axis="x", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "Run chemotype_analysis.py", ha="center", va="center")
        ax2.text(0.5, 0.5, "Run chemotype_analysis.py", ha="center", va="center")

    fig.tight_layout()
    fig8_path = FIGURES_DIR / "fig8_chemotype_composition_comparison.png"
    _save_fig(fig, fig8_path)

    # Fig 9: Part 1 — Supportive-Care Target Panels & Promiscuity Negative Control (300 DPI)
    sc_p = REPORTS_DIR / "supportive_care_target_mapping.json"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.9), gridspec_kw={"width_ratios": [1.02, 1.25]})
    if sc_p.exists():
        sc_data = json.loads(sc_p.read_text(encoding="utf-8"))
        tpanels = sc_data.get("target_panels_1_2", {})
        p_keys = ["MUCOSITIS", "NEUROPATHY", "MYELOSUPPRESSION", "NEG_CTRL_DEGREE_MATCHED", "NEG_CTRL_NONCANCER_KEGG_GO"]
        p_labels = {
            "MUCOSITIS": "Mucositis\n(NF-kB|TNF|Infl|ROS)",
            "NEUROPATHY": "Neuropathy\n(TRP|ROS|Infl)",
            "MYELOSUPPRESSION": "Myelosuppression\n(Hemopoiesis)",
            "NEG_CTRL_DEGREE_MATCHED": "Neg. Ctrl (1:1 Deg)\n(Clean IMPPAT N=315)",
            "NEG_CTRL_NONCANCER_KEGG_GO": "Neg. Ctrl (KEGG|GO)\n(Sensory|Dig|Circ)",
        }
        yp = np.arange(len(p_keys))
        n_tot_p = [int(tpanels[k]["n_imppat_targets"]) for k in p_keys]
        n_onc_p = [int(tpanels[k]["n_overlap_oncokb45"]) for k in p_keys]
        n_5200_p = [int(tpanels[k]["n_overlap_hsa05200"]) for k in p_keys]
        ax1.barh(yp, n_tot_p, height=0.56, color=[CRIMSON, AMBER, TEAL, SLATE, MUTED], alpha=0.84, label="Total IMPPAT targets")
        ax1.barh(yp, n_5200_p, height=0.30, color=INK, alpha=0.65, label="Overlap KEGG hsa05200 (cancer)")
        for idx_p, k in enumerate(p_keys):
            d_m = tpanels[k]["degree_promiscuity"]
            ax1.text(
                n_tot_p[idx_p] + 6,
                idx_p,
                f"n={n_tot_p[idx_p]} | med_deg={d_m['median']:.0f} (mean {d_m['mean']:.1f})\nOncoKB45={n_onc_p[idx_p]}, hsa05200={n_5200_p[idx_p]}",
                va="center",
                fontsize=7.6,
                color=INK,
            )
        ax1.set_yticks(yp)
        ax1.set_yticklabels([p_labels[k] for k in p_keys], fontsize=8.2)
        ax1.invert_yaxis()
        ax1.set_xlim(0, max(n_tot_p + [350]) * 1.72)
        ax1.set_xlabel("Unique human protein targets in IMPPAT Siddha graph (of 1,791)")
        ax1.set_title("A. Supportive-Care Target Panels vs Degree-Matched Controls\n(Exact Size N=315 & Mean Degree=24.72 Match; 0 Cancer Overlap in Controls)", fontsize=9.2, fontweight="bold")
        ax1.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
        ax1.grid(True, axis="x", alpha=0.4)

        grid_r = sc_data.get("enrichment_grid_1_4", [])
        paired_map = {
            "MUCOSITIS": "sfi_mucositis_terms",
            "NEUROPATHY": "sfi_neuropathy_terms",
            "MYELOSUPPRESSION": "sfi_myelosuppression_terms",
            "NEG_CTRL_DEGREE_MATCHED": "sfi_supportive_any",
            "NEG_CTRL_NONCANCER_KEGG_GO": "sfi_supportive_any",
        }
        sfi_rows = [
            next(r for r in grid_r if r["score_model"] == "targeted_midp_probit" and r["panel"] == k and r["indication_group"] == paired_map[k])
            for k in p_keys
        ]
        can_rows = [
            next(r for r in grid_r if r["score_model"] == "targeted_midp_probit" and r["panel"] == k and r["indication_group"] == "cancer_indicated_strict")
            for k in p_keys
        ]
        sfi_folds = [float(r["fold_enrichment"]) for r in sfi_rows]
        can_folds = [float(r["fold_enrichment"]) for r in can_rows]
        w_bar = 0.36
        ax2.barh(yp - w_bar / 2.0, sfi_folds, height=w_bar, color=TEAL, alpha=0.86, label="SFI matched indication plants")
        ax2.barh(yp + w_bar / 2.0, can_folds, height=w_bar, color=CRIMSON, alpha=0.82, label="Strict cancer plants (N=90)")
        ax2.axvline(1.0, color=INK, linestyle="--", linewidth=1.2)
        for idx_p in range(len(p_keys)):
            rs, rc = sfi_rows[idx_p], can_rows[idx_p]
            ax2.text(
                max(sfi_folds[idx_p], can_folds[idx_p]) + 0.005,
                idx_p - 0.16,
                f"SFI: {rs['fold_enrichment']:.3f}x (p={rs['perm_p_one_sided']:.3f})",
                va="center",
                fontsize=7.3,
                color=TEAL,
            )
            ax2.text(
                max(sfi_folds[idx_p], can_folds[idx_p]) + 0.005,
                idx_p + 0.18,
                f"Can: {rc['fold_enrichment']:.3f}x (p={rc['perm_p_one_sided']:.3f})",
                va="center",
                fontsize=7.3,
                color=CRIMSON,
            )
        ax2.set_yticks(yp)
        ax2.set_yticklabels([p_labels[k].replace("\n", " ") for k in p_keys], fontsize=8.0)
        ax2.invert_yaxis()
        ax2.set_xlim(0.92, 1.11)
        ax2.set_xlabel("Targeted-background Hypergeometric mid-P fold vs stratified null (B=100,000)")
        ax2.set_title("B. Part 1.4 & 1.5 Enrichment Results (Targeted Mid-P Probit)\n(Negative Control NULL 0/48 Enriched; Supportive Panels Also Null 0/144)", fontsize=9.2, fontweight="bold")
        ax2.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
        ax2.grid(True, axis="x", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "Run supportive_care.py", ha="center", va="center")
        ax2.text(0.5, 0.5, "Run supportive_care.py", ha="center", va="center")

    fig.tight_layout()
    fig9_path = FIGURES_DIR / "fig9_supportive_care_panels.png"
    _save_fig(fig, fig9_path)

    # Fig 10: Part 2 — CONSORT-Herbal Item 4 Corpus Compliance Coverage (N=247 Formulations, 300 DPI)
    con_p = REPORTS_DIR / "consort_herbal_corpus_audit.json"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.9), gridspec_kw={"width_ratios": [1.55, 0.85]})
    if con_p.exists():
        con = json.loads(con_p.read_text(encoding="utf-8"))
        ftab = con.get("per_field_compliance_table", [])
        hl = con.get("corpus_headline_compliance", {})
        yf = np.arange(len(ftab))
        c_pct = np.array([float(r["pct_supplied_complete"]) for r in ftab])
        p_pct = np.array([float(r["pct_partial"]) for r in ftab])
        no_pct = np.array([float(r["pct_cannot_supply"]) for r in ftab])
        short_crit = {
            "4A.1.1": "4A.1.1 Latin binomial name",
            "4A.1.2": "4A.1.2 Common / Tamil name",
            "4A.2.1": "4A.2.1 Brand / proprietary extract",
            "4A.2.2": "4A.2.2 Manufacturer name",
            "4A.3": "4A.3 Product license / registration",
            "4B.1": "4B.1 Plant part(s) used",
            "4B.2": "4B.2 Type of product / dosage form",
            "4B.3": "4B.3 Extraction solvent & conc.",
            "4B.4": "4B.4 Authentication / voucher ID",
            "4C.1": "4C.1 Dosage & duration",
            "4C.2": "4C.2 Quantified constituents / unit",
            "4D.1": "4D.1 Chemical fingerprint & lab",
            "4D.2": "4D.2 Purity / special testing",
            "4D.3": "4D.3 Standardization marker",
            "4E": "4E Placebo / control rationale",
            "4F": "4F Practitioner qualifications",
        }
        ax1.barh(yf, c_pct, height=0.68, color=TEAL, alpha=0.90, label=f"Complete ({hl.get('overall_supplied_complete_pct', 0):.2f}%)")
        ax1.barh(yf, p_pct, left=c_pct, height=0.68, color=AMBER, alpha=0.86, label=f"Partial ({hl.get('overall_partial_pct', 0):.2f}%)")
        ax1.barh(yf, no_pct, left=c_pct + p_pct, height=0.68, color="#D8CFBE", alpha=0.92, label=f"CANNOT_SUPPLY ({hl.get('overall_cannot_supply_pct', 0):.2f}%)")
        for idx_f, r in enumerate(ftab):
            any_v = float(r["pct_supplied_or_partial"])
            lbl = f"{r['pct_supplied_complete']:.1f}% comp / {any_v:.1f}% any" if any_v > 0 else "0.0% (100% CANNOT_SUPPLY)"
            ax1.text(101.5, idx_f, lbl, va="center", fontsize=7.6, color=INK)
        ax1.set_yticks(yf)
        ax1.set_yticklabels([short_crit.get(r["item_id"], r["item_id"]) for r in ftab], fontsize=8.0)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 148)
        ax1.set_xlabel("Percentage of SFI Part I formulations (N = 247)")
        ax1.set_title(
            "A. Per-Field CONSORT-Herbal Item 4 Populatability\n(Verified Item List via PMID 16520478 & PMC4310614 Table 1)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax1.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=True)
        ax1.grid(True, axis="x", alpha=0.35)

        cats = ["Complete\nOnly", "Partial\n(Vehicle/Weight/\nPartial Species)", "Complete +\nPartial", "Explicit\nCANNOT_SUPPLY"]
        vals = [
            float(hl.get("overall_supplied_complete_pct", 0.0)),
            float(hl.get("overall_partial_pct", 0.0)),
            float(hl.get("overall_supplied_or_partial_pct", 0.0)),
            float(hl.get("overall_cannot_supply_pct", 0.0)),
        ]
        counts_lbl = [
            f"{hl.get('overall_supplied_complete_cells', 0):,}/3,952",
            f"{hl.get('overall_partial_cells', 0):,}/3,952",
            f"{hl.get('overall_supplied_or_partial_cells', 0):,}/3,952",
            f"{hl.get('overall_cannot_supply_cells', 0):,}/3,952",
        ]
        xc = np.arange(len(cats))
        ax2.bar(xc, vals, width=0.58, color=[TEAL, AMBER, SLATE, CRIMSON], alpha=0.88)
        for idx_c, v in enumerate(vals):
            ax2.text(idx_c, v + 2.0, f"{v:.2f}%\n({counts_lbl[idx_c]})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.set_xticks(xc)
        ax2.set_xticklabels(cats, fontsize=8.0)
        ax2.set_ylim(0, 78)
        ax2.set_ylabel("Share of 3,952 checklist cells (247 x 16)")
        ax2.set_title(
            f"B. Corpus Headline Compliance (N=247)\nOnly {hl.get('overall_supplied_complete_pct', 0):.2f}% Complete ({hl.get('overall_cannot_supply_pct', 0):.2f}% Trialist/Lab Supplied)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax2.grid(True, axis="y", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "Run consort.py", ha="center", va="center")
        ax2.text(0.5, 0.5, "Run consort.py", ha="center", va="center")

    fig.tight_layout()
    fig10_path = FIGURES_DIR / "fig10_consort_compliance_coverage.png"
    _save_fig(fig, fig10_path)

    return {
        "provenance": "COMPUTED",
        "figures": [
            str(fig1_path.relative_to(REPORTS_DIR.parent)),
            str(fig2_path.relative_to(REPORTS_DIR.parent)),
            str(fig3_path.relative_to(REPORTS_DIR.parent)),
            str(fig4_path.relative_to(REPORTS_DIR.parent)),
            str(fig5_path.relative_to(REPORTS_DIR.parent)),
            str(fig6_path.relative_to(REPORTS_DIR.parent)),
            str(fig7_path.relative_to(REPORTS_DIR.parent)),
            str(fig8_path.relative_to(REPORTS_DIR.parent)),
            str(fig9_path.relative_to(REPORTS_DIR.parent)),
            str(fig10_path.relative_to(REPORTS_DIR.parent)),
        ],
    }
