"""
End-to-End Scientific Execution Pipeline for PuttruNet:
  1. Phytochemical Standardization & Molar NPACT Harmonization
  2. Multi-Endpoint Safety & CYP3A4 Scaffold-Split Training + Empirical HTS Lookup
  3. NCI-60 PuttruGATv2 vs. RF/HGB Benchmark, Calibration, AD, & Saliency SVGs
  4. Dual-Backend Knowledge Graph Construction (DuckDB/Parquet + Neo4j Bundle)
  5. Exact Permutation Enrichment Suite with Live PubMed Literature-Bias Controls
  6. Safety-Screened Candidate Shortlist & External Bioinformation (2026) Validation
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from puttrunet.chem import (
    MolGraph,
    compute_tanimoto_applicability_domain,
    morgan_plus_physchem_matrix,
    smiles_to_graph,
    standardize_smiles,
)
from puttrunet.config import (
    AD_HIGH_CONFIDENCE_TANIMOTO,
    AD_IN_DOMAIN_TANIMOTO,
    DUCKDB_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    SALIENCY_DIR,
    TOP_COMPOUND_CYP3A4_PENALTY_WEIGHT,
    TOP_COMPOUND_TOX_PENALTY_WEIGHT,
    TOP_COMPOUND_WEIGHT_NPACT,
    TOP_COMPOUND_WEIGHT_PRED,
    TOP_COMPOUND_WEIGHT_QED,
)
from puttrunet.enrichment import (
    covariate_controlled_regression,
    exact_monte_carlo_permutation_test,
    unique_chemical_union_permutation_test,
)
from puttrunet.gnn import (
    PuttruGATv2,
    build_hgb_baseline,
    build_rf_baseline,
    collate_mol_graphs,
    compute_atom_occlusion_attributions,
    evaluate_binary_predictions,
    optimal_mcc_threshold,
    render_saliency_svg,
)
from puttrunet.kg import (
    attach_npact_to_phytochemicals,
    build_canonical_phytochemical_table,
    build_duckdb_and_neo4j_kg,
    build_npact_measured_activity_table,
    build_siddha_plants_master,
    filter_imppat_culture_artifacts,
)
from puttrunet.ranking import (
    ONCOLOGY_HALLMARK_TARGETS,
    generate_ranking_validation_and_sensitivity_report,
    score_and_rank_formulations,
    validate_against_published_invitro,
)
from puttrunet.schemas import CancerIndicationTier, Provenance, ResolutionTier, SFIIngredientExtract, SFIFormulationExtract
from puttrunet.sfi_extractor import (
    METHOD_LIMITATION_NOTE,
    MissingPrimarySourceError,
    classify_indication_text,
    compute_expert_verification_kappa,
    export_expert_verification_sheet,
    export_resolution_expert_verification_sheet,
    ingest_sfi_directory,
    ingest_spi_pdfs,
)
from puttrunet.robustness import (
    compute_plant_multi_model_scores,
    load_model_thresholds_and_benchmarks,
    run_full_robustness_grid,
)
from puttrunet.taxonomy_resolver import (
    SiddhaTaxonomyResolver,
    build_name_resolution_coverage_report,
    standardise_plant_part,
)


def _platt_calibrate_probs(
    val_raw_probs: np.ndarray,
    val_y: np.ndarray,
    eval_raw_probs: np.ndarray,
) -> tuple[LogisticRegression, np.ndarray]:
    """Fit 1D Platt scaling on validation log-odds so class-weighted trees output true probabilities."""
    eps = 1e-6
    val_logits = logit(np.clip(val_raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    eval_logits = logit(np.clip(eval_raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    cal = LogisticRegression(C=10.0, solver="lbfgs", max_iter=200)
    cal.fit(val_logits, val_y.astype(int))
    return cal, cal.predict_proba(eval_logits)[:, 1]


def _apply_platt(cal: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    logits = logit(np.clip(raw_probs, eps, 1.0 - eps)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def _calibration_curve_dict(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return {
        "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
        "fraction_positives": [round(float(y), 4) for y in prob_true],
    }


# ---------------------------------------------------------------------------
# Stage 1: Phytochemical & NPACT Molar Standardization
# ---------------------------------------------------------------------------
def prepare_phytochemicals_and_npact() -> pd.DataFrame:
    print("[Stage 1] Standardizing 18,314 IMPPAT 3.0 phytochemicals & 1,505 NPACT records...", flush=True)
    t0 = time.perf_counter()
    df_phy = build_canonical_phytochemical_table()
    df_npact = build_npact_measured_activity_table(df_phy)
    df_joined = attach_npact_to_phytochemicals(df_phy, df_npact)
    n_valid = int(df_joined["rdkit_valid"].sum())
    n_npact = int((df_joined["npact_id"] != "").sum())
    n_act10 = int(df_joined["npact_active_10um"].sum())
    print(
        f"  [OK] {len(df_joined):,} phytochemicals ({n_valid:,} RDKit-valid), "
        f"{n_npact:,} matched to NPACT ({n_act10:,} active <= 10 uM) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return df_joined


# ---------------------------------------------------------------------------
# Stage 2: Multi-Endpoint Safety & CYP3A4 Scaffold-Split Training + Scoring
# ---------------------------------------------------------------------------
SAFETY_TASKS: list[dict[str, str]] = [
    {
        "key": "cyp3a4_veith",
        "csv": "safety/tdc_cyp3a4_veith.csv",
        "splits": "safety/tdc_cyp3a4_veith_splits.json",
        "smiles_col": "SMILES",
        "label_col": "Y",
        "description": "PubChem AID 1851 / Veith Cytochrome P450 3A4 Inhibition (N=12,328)",
    },
    {
        "key": "ames",
        "csv": "safety/tdc_ames.csv",
        "splits": "safety/tdc_ames_splits.json",
        "smiles_col": "SMILES",
        "label_col": "Y",
        "description": "Hansen AMES Bacterial Mutagenicity (N=7,278)",
    },
    {
        "key": "dili",
        "csv": "safety/tdc_dili.csv",
        "splits": "safety/tdc_dili_splits.json",
        "smiles_col": "SMILES",
        "label_col": "Y",
        "description": "FDA Drug-Induced Liver Injury / DILIrank (N=475)",
    },
    {
        "key": "herg",
        "csv": "safety/tdc_herg.csv",
        "splits": "safety/tdc_herg_splits.json",
        "smiles_col": "SMILES",
        "label_col": "Y",
        "description": "hERG Potassium Channel Blockade Cardiotoxicity (N=655)",
    },
    {
        "key": "tox21_sr_mmp",
        "csv": "safety/tox21.csv",
        "splits": "safety/ogb_splits_tox21.json",
        "smiles_col": "SMILES",
        "label_col": "SR-MMP",
        "description": "NIH Tox21 Mitochondrial Membrane Potential Disruption (SR-MMP)",
    },
    {
        "key": "tox21_sr_p53",
        "csv": "safety/tox21.csv",
        "splits": "safety/ogb_splits_tox21.json",
        "smiles_col": "SMILES",
        "label_col": "SR-p53",
        "description": "NIH Tox21 DNA-Damage p53 Stress Pathway Activation (SR-p53)",
    },
]


def train_and_score_safety_models(
    df_phy: pd.DataFrame,
    force_retrain: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "safety_models.joblib"
    metrics_path = REPORTS_DIR / "safety_benchmark_metrics.json"

    if bundle_path.exists() and metrics_path.exists() and not force_retrain:
        print("[Stage 2] Loading cached scaffold-validated safety & CYP3A4 models...", flush=True)
        bundle = joblib.load(bundle_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        print("[Stage 2] Training 6 scaffold-split safety & CYP3A4 models on TDC/Tox21...", flush=True)
        bundle = {"models": {}, "calibrators": {}, "empirical_ik14": {}}
        metrics = {"scaffold_split_benchmarks": {}}

        # Cache featurization per unique CSV to avoid re-featurizing tox21.csv twice
        csv_cache: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]] = {}

        for spec in SAFETY_TASKS:
            key = spec["key"]
            csv_rel = spec["csv"]
            if csv_rel not in csv_cache:
                df_raw = pd.read_csv(RAW_DIR / csv_rel)
                smi_list = df_raw[spec["smiles_col"]].fillna("").astype(str).tolist()
                feats_valid, valid_mask = morgan_plus_physchem_matrix(smi_list)
                full_feats = np.zeros((len(df_raw), feats_valid.shape[1]), dtype=np.float32)
                full_feats[valid_mask] = feats_valid
                ik14_list: list[str] = []
                for smi in smi_list:
                    std = standardize_smiles(smi, strip_salts=True)
                    ik14_list.append(std.inchikey14 if std else "")
                csv_cache[csv_rel] = (df_raw, full_feats, valid_mask, ik14_list)

            df_raw, full_feats, valid_mask, ik14_list = csv_cache[csv_rel]
            splits = json.loads((RAW_DIR / spec["splits"]).read_text(encoding="utf-8"))
            y_series = pd.to_numeric(df_raw[spec["label_col"]], errors="coerce")

            def _subset(indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
                idx_arr = np.asarray(indices, dtype=int)
                ok = valid_mask[idx_arr] & y_series.iloc[idx_arr].notna().to_numpy()
                sel = idx_arr[ok]
                return full_feats[sel], y_series.iloc[sel].to_numpy(dtype=int)

            X_tr, y_tr = _subset(splits["train"])
            X_va, y_va = _subset(splits["valid"])
            X_te, y_te = _subset(splits["test"])

            # Ensemble of HistGradientBoosting + RandomForest for robust out-of-scaffold generalization
            hgb = build_hgb_baseline(seed=42)
            rf = build_rf_baseline(seed=42)
            hgb.fit(X_tr, y_tr)
            rf.fit(X_tr, y_tr)

            val_raw = 0.55 * hgb.predict_proba(X_va)[:, 1] + 0.45 * rf.predict_proba(X_va)[:, 1]
            te_raw = 0.55 * hgb.predict_proba(X_te)[:, 1] + 0.45 * rf.predict_proba(X_te)[:, 1]
            cal, te_cal = _platt_calibrate_probs(val_raw, y_va, te_raw)
            val_cal = _apply_platt(cal, val_raw)
            thr = optimal_mcc_threshold(y_va, val_cal)

            eval_res = evaluate_binary_predictions(y_te, te_cal, threshold=thr, n_bootstrap=500, seed=42)
            eval_res["description"] = spec["description"]
            eval_res["n_train"] = int(len(y_tr))
            eval_res["n_val"] = int(len(y_va))
            metrics["scaffold_split_benchmarks"][key] = eval_res

            # Build empirical HTS lookup by InChIKey14 across all measured compounds
            emp_map: dict[str, float] = {}
            for ik14, y_val in zip(ik14_list, y_series.to_numpy()):
                if ik14 and not np.isnan(y_val):
                    # Conservative safety rule: if replicate rows disagree, keep max hazard label
                    emp_map[ik14] = max(emp_map.get(ik14, 0.0), float(y_val))

            bundle["models"][key] = (hgb, rf)
            bundle["calibrators"][key] = cal
            bundle["empirical_ik14"][key] = emp_map
            print(
                f"  [OK] {key:14s} | Test N={eval_res['n_samples']:4d} | "
                f"AUROC={eval_res['auroc']:.4f} {eval_res['auroc_95ci']} | "
                f"AUPRC={eval_res['auprc']:.4f} | Brier={eval_res['brier']:.4f}",
                flush=True,
            )

        joblib.dump(bundle, bundle_path)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Score all 18,314 IMPPAT phytochemicals
    print("  [Safety] Scoring 18,314 IMPPAT 3.0 phytochemicals across all 6 endpoints...", flush=True)
    smi_all = df_phy["canonical_smiles"].fillna("").astype(str).tolist()
    X_phy_valid, phy_mask = morgan_plus_physchem_matrix(smi_all)
    ik14_all = df_phy["inchikey14"].fillna("").astype(str).tolist()

    out = df_phy.copy()
    for spec in SAFETY_TASKS:
        key = spec["key"]
        hgb, rf = bundle["models"][key]
        cal = bundle["calibrators"][key]
        emp_map = bundle["empirical_ik14"][key]

        ml_probs = np.full(len(out), np.nan, dtype=np.float32)
        if len(X_phy_valid) > 0:
            raw_p = 0.55 * hgb.predict_proba(X_phy_valid)[:, 1] + 0.45 * rf.predict_proba(X_phy_valid)[:, 1]
            ml_probs[phy_mask] = _apply_platt(cal, raw_p).astype(np.float32)

        emp_flags = np.full(len(out), -1, dtype=np.int8)
        blended = ml_probs.copy()
        for idx, ik14 in enumerate(ik14_all):
            if ik14 and ik14 in emp_map:
                e_val = emp_map[ik14]
                emp_flags[idx] = int(round(e_val))
                if not np.isnan(ml_probs[idx]):
                    blended[idx] = float(0.75 * e_val + 0.25 * ml_probs[idx])
                else:
                    blended[idx] = float(e_val)

        out[f"{key}_ml_prob"] = np.round(ml_probs, 4)
        out[f"{key}_empirical"] = emp_flags
        out[f"{key}_prob"] = np.round(blended, 4)

    out["cyp3a4_prob"] = out["cyp3a4_veith_prob"]
    out["tox_composite_prob"] = np.round(
        0.25 * out["ames_prob"].fillna(0.0)
        + 0.25 * out["dili_prob"].fillna(0.0)
        + 0.20 * out["herg_prob"].fillna(0.0)
        + 0.15 * out["tox21_sr_mmp_prob"].fillna(0.0)
        + 0.15 * out["tox21_sr_p53_prob"].fillna(0.0),
        4,
    )
    return out, metrics


# ---------------------------------------------------------------------------
# Stage 3: NCI-60 PuttruGATv2 & Classical Baselines + Calibration + AD + Saliency
# ---------------------------------------------------------------------------
def _predict_gnn_logits(
    model: PuttruGATv2,
    graphs: list[MolGraph],
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            bg = collate_mol_graphs(graphs[start : start + batch_size]).to(device)
            logits = model.forward_logits(bg).detach().cpu().numpy()
            preds.append(logits)
    return np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)


def _predict_gnn_proba(
    model: PuttruGATv2,
    graphs: list[MolGraph],
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            bg = collate_mol_graphs(graphs[start : start + batch_size]).to(device)
            probs = model.predict_proba(bg).detach().cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)


def add_model_disagreement_columns(df_phy: pd.DataFrame, spread_threshold: float = 0.25) -> pd.DataFrame:
    """Compute per-compound consensus (median of GNN/RF/HGB), spread (max - min), and disagreement flag."""
    req = ("gnn_prob_active", "rf_prob_active", "hgb_prob_active")
    missing = [col for col in req if col not in df_phy.columns]
    if missing:
        raise ValueError(f"Missing required model prediction columns for disagreement calculation: {missing}")
    out = df_phy.copy()
    probs = np.column_stack([out[col].to_numpy(dtype=np.float64) for col in req])
    has_any = np.any(np.isfinite(probs), axis=1)
    consensus = np.full(len(out), np.nan, dtype=np.float64)
    spread = np.full(len(out), np.nan, dtype=np.float64)
    if has_any.any():
        valid_probs = probs[has_any]
        consensus[has_any] = np.nanmedian(valid_probs, axis=1)
        spread[has_any] = np.nanmax(valid_probs, axis=1) - np.nanmin(valid_probs, axis=1)
    out["model_consensus_prob"] = np.round(consensus, 4)
    out["model_spread"] = np.round(spread, 4)
    out["model_disagreement"] = np.where(np.isfinite(spread), spread > spread_threshold, False).astype(bool)
    return out


def train_and_benchmark_nci60(
    df_phy: pd.DataFrame,
    epochs: int = 16,
    batch_size: int = 384,
    force_retrain: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_DIR.mkdir(parents=True, exist_ok=True)

    gnn_ckpt_path = MODELS_DIR / "puttrugatv2_nci60.pt"
    base_ckpt_path = MODELS_DIR / "nci60_baselines.joblib"
    metrics_path = REPORTS_DIR / "nci60_benchmark_metrics.json"
    scored_parquet = PROCESSED_DIR / "phytochemicals_scored.parquet"

    if (
        gnn_ckpt_path.exists()
        and base_ckpt_path.exists()
        and metrics_path.exists()
        and scored_parquet.exists()
        and not force_retrain
    ):
        print("[Stage 3] Loading cached NCI-60 PuttruGATv2, baselines, and scored phytochemicals...", flush=True)
        df_cached = pd.read_parquet(scored_parquet)
        dirty = False
        if "provenance" not in df_cached.columns:
            df_cached["provenance"] = Provenance.COMPUTED.value
            dirty = True
        if "model_disagreement" not in df_cached.columns:
            df_cached = add_model_disagreement_columns(df_cached)
            dirty = True
        if dirty:
            df_cached.to_parquet(scored_parquet, index=False)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return df_cached, metrics

    print("[Stage 3] Loading NCI-60 Growth-Inhibition UMAP-HDBSCAN Splits (50,855 molecules; DPD-Cancer arXiv:2603.26114)...", flush=True)
    df_tr = pd.read_csv(RAW_DIR / "nci60" / "dpd_cancer_train.csv")
    df_va = pd.read_csv(RAW_DIR / "nci60" / "dpd_cancer_val.csv")
    df_te = pd.read_csv(RAW_DIR / "nci60" / "dpd_cancer_test.csv")
    df_split_stats = pd.read_csv(RAW_DIR / "nci60" / "dpd_cancer_split_statistics.csv")

    # Compute exact Bemis-Murcko scaffolds to verify unseen-scaffold generalization on test set
    def _scaffolds(smis: list[str]) -> list[str]:
        out_s: list[str] = []
        for s in smis:
            std = standardize_smiles(s, strip_salts=False)
            out_s.append(std.murcko_scaffold if std else "")
        return out_s

    tr_smis = df_tr["smiles"].astype(str).tolist()
    va_smis = df_va["smiles"].astype(str).tolist()
    te_smis = df_te["smiles"].astype(str).tolist()

    tr_scaffolds = set(_scaffolds(tr_smis)) - {""}
    te_scaf_list = _scaffolds(te_smis)
    novel_scaf_mask_full = np.array([(sc != "" and sc not in tr_scaffolds) for sc in te_scaf_list], dtype=bool)
    print(
        f"  [Split Audit] Train={len(df_tr):,} | Val={len(df_va):,} | Test={len(df_te):,} "
        f"(Strictly Unseen Bemis-Murcko Scaffolds in Test: {novel_scaf_mask_full.mean()*100:.2f}%)",
        flush=True,
    )

    # 3A. Classical Fingerprint + 2D Descriptor Baselines (RandomForest & HistGradientBoosting)
    print("  [3A] Training RandomForest & HistGradientBoosting baselines (ECFP4 + 2D physchem)...", flush=True)
    t_b0 = time.perf_counter()
    X_tr, m_tr = morgan_plus_physchem_matrix(tr_smis)
    X_va, m_va = morgan_plus_physchem_matrix(va_smis)
    X_te, m_te = morgan_plus_physchem_matrix(te_smis)

    y_tr_fp = df_tr["Activity"].to_numpy(dtype=int)[m_tr]
    y_va_fp = df_va["Activity"].to_numpy(dtype=int)[m_va]
    y_te_fp = df_te["Activity"].to_numpy(dtype=int)[m_te]
    novel_fp_mask = novel_scaf_mask_full[m_te]

    rf = build_rf_baseline(seed=42)
    rf.fit(X_tr, y_tr_fp)
    rf_cal, rf_te_prob = _platt_calibrate_probs(rf.predict_proba(X_va)[:, 1], y_va_fp, rf.predict_proba(X_te)[:, 1])
    rf_va_prob = _apply_platt(rf_cal, rf.predict_proba(X_va)[:, 1])
    rf_thr = optimal_mcc_threshold(y_va_fp, rf_va_prob)
    rf_metrics = evaluate_binary_predictions(y_te_fp, rf_te_prob, threshold=rf_thr, n_bootstrap=500, seed=42)
    rf_novel_metrics = evaluate_binary_predictions(
        y_te_fp[novel_fp_mask], rf_te_prob[novel_fp_mask], threshold=rf_thr, n_bootstrap=300, seed=42
    )
    rf_metrics["calibration_curve"] = _calibration_curve_dict(y_te_fp, rf_te_prob)
    print(
        f"    RandomForest         | Test AUROC={rf_metrics['auroc']:.4f} {rf_metrics['auroc_95ci']} | "
        f"AUPRC={rf_metrics['auprc']:.4f} | MCC={rf_metrics['mcc']:.4f} | ECE={rf_metrics['ece']:.4f}",
        flush=True,
    )

    hgb = build_hgb_baseline(seed=42)
    hgb.fit(X_tr, y_tr_fp)
    hgb_cal, hgb_te_prob = _platt_calibrate_probs(
        hgb.predict_proba(X_va)[:, 1], y_va_fp, hgb.predict_proba(X_te)[:, 1]
    )
    hgb_va_prob = _apply_platt(hgb_cal, hgb.predict_proba(X_va)[:, 1])
    hgb_thr = optimal_mcc_threshold(y_va_fp, hgb_va_prob)
    hgb_metrics = evaluate_binary_predictions(y_te_fp, hgb_te_prob, threshold=hgb_thr, n_bootstrap=500, seed=42)
    hgb_novel_metrics = evaluate_binary_predictions(
        y_te_fp[novel_fp_mask], hgb_te_prob[novel_fp_mask], threshold=hgb_thr, n_bootstrap=300, seed=42
    )
    hgb_metrics["calibration_curve"] = _calibration_curve_dict(y_te_fp, hgb_te_prob)
    print(
        f"    HistGradientBoosting | Test AUROC={hgb_metrics['auroc']:.4f} {hgb_metrics['auroc_95ci']} | "
        f"AUPRC={hgb_metrics['auprc']:.4f} | MCC={hgb_metrics['mcc']:.4f} | ECE={hgb_metrics['ece']:.4f} "
        f"({time.perf_counter()-t_b0:.1f}s)",
        flush=True,
    )

    joblib.dump({"rf": rf, "rf_cal": rf_cal, "hgb": hgb, "hgb_cal": hgb_cal}, base_ckpt_path)

    # 3B. PuttruGATv2 Edge-Featured Graph Neural Network
    t_g0 = time.perf_counter()

    def _to_graphs(smis: list[str], ys: np.ndarray) -> tuple[list[MolGraph], np.ndarray, np.ndarray]:
        gs: list[MolGraph] = []
        valid_y: list[int] = []
        mask = np.zeros(len(smis), dtype=bool)
        for idx, (s, yv) in enumerate(zip(smis, ys)):
            g = smiles_to_graph(s)
            if g is not None:
                gs.append(g)
                valid_y.append(int(yv))
                mask[idx] = True
        return gs, np.asarray(valid_y, dtype=np.float32), mask

    g_va, y_va_g, _ = _to_graphs(va_smis, df_va["Activity"].to_numpy())
    g_te, y_te_g, m_te_g = _to_graphs(te_smis, df_te["Activity"].to_numpy())
    novel_g_mask = novel_scaf_mask_full[m_te_g]

    torch.manual_seed(42)
    np.random.seed(42)
    # Apple M2 CPU executes sparse index_add_/scatter_reduce_ deterministically without MPS shader stalls
    device = torch.device("cpu")

    if gnn_ckpt_path.exists() and not force_retrain:
        print(f"  [3B] Reusing verified PuttruGATv2 checkpoint ({gnn_ckpt_path.name}); evaluating Val/Test...", flush=True)
        ckpt = torch.load(gnn_ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {"hidden_dim": 128, "num_layers": 4, "heads": 4, "dropout": 0.18})
        model = PuttruGATv2(**cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        best_temp = float(ckpt.get("temperature", float(model.temperature.item())))
        history = list(ckpt.get("training_history", []))
        gnn_thr = float(ckpt.get("optimal_threshold", 0.5))
    else:
        print("  [3B] Building molecular graphs & training PuttruGATv2 (4-layer EdgeGATv2 + JK)...", flush=True)
        g_tr, y_tr_g, _ = _to_graphs(tr_smis, df_tr["Activity"].to_numpy())
        print(f"    Graphs built in {time.perf_counter()-t_g0:.1f}s (Train={len(g_tr):,}, Val={len(g_va):,}, Test={len(g_te):,})", flush=True)

        model = PuttruGATv2(hidden_dim=128, num_layers=4, heads=4, dropout=0.18).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=8e-5)

        best_val_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        history = []
        rng = np.random.default_rng(42)

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            perm = rng.permutation(len(g_tr))
            total_loss = 0.0
            n_seen = 0

            for start in range(0, len(g_tr), batch_size):
                batch_idx = perm[start : start + batch_size]
                batch_graphs = [g_tr[int(i)] for i in batch_idx]
                batch_labels = y_tr_g[batch_idx]
                bg = collate_mol_graphs(batch_graphs, batch_labels).to(device)

                optimizer.zero_grad()
                logits = model.forward_logits(bg)
                loss = F.binary_cross_entropy_with_logits(logits, bg.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()

                bs = len(batch_idx)
                total_loss += float(loss.item()) * bs
                n_seen += bs

            scheduler.step()
            val_logits = _predict_gnn_logits(model, g_va, device=device, batch_size=512)
            val_probs = expit(val_logits)
            val_eval = evaluate_binary_predictions(y_va_g.astype(int), val_probs, threshold=0.5, n_bootstrap=0)
            composite_sel = 0.55 * val_eval["auroc"] + 0.45 * val_eval["auprc"]

            if composite_sel > best_val_score:
                best_val_score = composite_sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            ep_dt = time.perf_counter() - ep_t0
            history.append(
                {
                    "epoch": epoch,
                    "train_bce": round(total_loss / max(n_seen, 1), 4),
                    "val_auroc": val_eval["auroc"],
                    "val_auprc": val_eval["auprc"],
                    "seconds": round(ep_dt, 2),
                }
            )
            print(
                f"    Epoch {epoch:02d}/{epochs:02d} | loss={total_loss/max(n_seen,1):.4f} | "
                f"val_AUROC={val_eval['auroc']:.4f} | val_AUPRC={val_eval['auprc']:.4f} ({ep_dt:.1f}s)",
                flush=True,
            )

        assert best_state is not None
        model.load_state_dict(best_state)

        # Post-hoc Temperature Scaling on validation split
        val_logits_best = torch.tensor(_predict_gnn_logits(model, g_va, device=device), dtype=torch.float32)
        best_temp = model.calibrate_temperature(val_logits_best, torch.tensor(y_va_g, dtype=torch.float32))
        val_cal_tmp = _predict_gnn_proba(model, g_va, device=device)
        gnn_thr = optimal_mcc_threshold(y_va_g.astype(int), val_cal_tmp)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "temperature": best_temp,
                "optimal_threshold": gnn_thr,
                "config": {"hidden_dim": 128, "num_layers": 4, "heads": 4, "dropout": 0.18},
                "training_history": history,
            },
            gnn_ckpt_path,
        )

    val_cal_probs = _predict_gnn_proba(model, g_va, device=device)
    gnn_thr = optimal_mcc_threshold(y_va_g.astype(int), val_cal_probs)

    te_cal_probs = _predict_gnn_proba(model, g_te, device=device)
    gnn_metrics = evaluate_binary_predictions(
        y_te_g.astype(int), te_cal_probs, threshold=gnn_thr, n_bootstrap=500, seed=42
    )
    gnn_novel_metrics = evaluate_binary_predictions(
        y_te_g.astype(int)[novel_g_mask],
        te_cal_probs[novel_g_mask],
        threshold=gnn_thr,
        n_bootstrap=300,
        seed=42,
    )
    gnn_metrics["temperature_T"] = round(best_temp, 4)
    gnn_metrics["calibration_curve"] = _calibration_curve_dict(y_te_g.astype(int), te_cal_probs)
    print(
        f"    PuttruGATv2 (T={best_temp:.3f}) | Test AUROC={gnn_metrics['auroc']:.4f} {gnn_metrics['auroc_95ci']} | "
        f"AUPRC={gnn_metrics['auprc']:.4f} | MCC={gnn_metrics['mcc']:.4f} | ECE={gnn_metrics['ece']:.4f}",
        flush=True,
    )
    print(
        f"    Unseen Scaffolds Only (N={gnn_novel_metrics['n_samples']}) | "
        f"PuttruGATv2 AUROC={gnn_novel_metrics['auroc']:.4f} vs RF={rf_novel_metrics['auroc']:.4f} vs HGB={hgb_novel_metrics['auroc']:.4f}",
        flush=True,
    )

    # Also evaluate Structure-Graph Fusion Ensemble (0.55 PuttruGATv2 + 0.45 HGB) on aligned test rows
    if len(te_cal_probs) == len(hgb_te_prob):
        ens_va = 0.55 * val_cal_probs + 0.45 * hgb_va_prob
        ens_te = 0.55 * te_cal_probs + 0.45 * hgb_te_prob
        ens_thr = optimal_mcc_threshold(y_va_g.astype(int), ens_va)
        ens_metrics = evaluate_binary_predictions(
            y_te_g.astype(int), ens_te, threshold=ens_thr, n_bootstrap=500, seed=42
        )
    else:
        ens_metrics = {}

    # 3C. Score all 18,314 IMPPAT 3.0 Phytochemicals + Tanimoto Applicability Domain
    print("  [3C] Computing Tanimoto Applicability Domain & GNN/RF/HGB scores for 18,314 phytochemicals...", flush=True)
    t_ad0 = time.perf_counter()
    phy_smis = df_phy["canonical_smiles"].fillna("").astype(str).tolist()
    max_tc, top5_tc = compute_tanimoto_applicability_domain(phy_smis, tr_smis, top_k=5)

    X_phy_fp, m_phy_fp = morgan_plus_physchem_matrix(phy_smis)
    rf_phy = np.zeros(len(df_phy), dtype=np.float32)
    hgb_phy = np.zeros(len(df_phy), dtype=np.float32)
    if len(X_phy_fp) > 0:
        rf_phy[m_phy_fp] = _apply_platt(rf_cal, rf.predict_proba(X_phy_fp)[:, 1]).astype(np.float32)
        hgb_phy[m_phy_fp] = _apply_platt(hgb_cal, hgb.predict_proba(X_phy_fp)[:, 1]).astype(np.float32)

    phy_graphs: list[MolGraph] = []
    phy_g_idx: list[int] = []
    for idx, smi in enumerate(phy_smis):
        g = smiles_to_graph(smi)
        if g is not None:
            phy_graphs.append(g)
            phy_g_idx.append(idx)

    gnn_phy = np.zeros(len(df_phy), dtype=np.float32)
    if phy_graphs:
        gnn_preds = _predict_gnn_proba(model, phy_graphs, device=device, batch_size=512)
        gnn_phy[np.asarray(phy_g_idx, dtype=int)] = gnn_preds.astype(np.float32)

    out = df_phy.copy()
    out["max_tanimoto_ad"] = np.round(max_tc, 4)
    out["top5_tanimoto_ad"] = np.round(top5_tc, 4)
    out["in_applicability_domain"] = out["max_tanimoto_ad"] >= AD_IN_DOMAIN_TANIMOTO
    out["high_conf_ad"] = out["max_tanimoto_ad"] >= AD_HIGH_CONFIDENCE_TANIMOTO
    out["gnn_prob_active"] = np.round(gnn_phy, 4)
    out["rf_prob_active"] = np.round(rf_phy, 4)
    out["hgb_prob_active"] = np.round(hgb_phy, 4)
    out["ensemble_prob_active"] = np.round(0.55 * gnn_phy + 0.45 * hgb_phy, 4)
    out = add_model_disagreement_columns(out)
    print(
        f"    Scored 18,314 phytochemicals in {time.perf_counter()-t_ad0:.1f}s "
        f"(In-AD >= {AD_IN_DOMAIN_TANIMOTO}: {out['in_applicability_domain'].mean()*100:.1f}%)",
        flush=True,
    )

    # 3D. Render Counterfactual Atom-Occlusion Saliency SVGs for Top 30 Siddha Phytochemicals
    print("  [3D] Generating counterfactual atom-occlusion saliency SVGs for top 30 Siddha leads...", flush=True)
    ppa_raw = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    ppa_df, _ = filter_imppat_culture_artifacts(ppa_raw)
    plants_df = pd.read_csv(RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv", sep="\t", dtype=str).fillna("")
    siddha_pids = set(plants_df[plants_df["System_of_Medicine"].str.contains("Siddha")]["Plant_identifier"])
    siddha_cids = set(ppa_df[ppa_df["Plant_identifier"].isin(siddha_pids)]["IMPPAT_Phytochemical_identifier"])

    siddha_leads = (
        out[
            out["imppat_phy_id"].isin(siddha_cids)
            & out["rdkit_valid"]
            & out["in_applicability_domain"]
            & (out["mw"] >= 150.0)
            & (out["mw"] <= 850.0)
        ]
        .copy()
        .assign(
            _rank_key=lambda d: 0.55 * d["gnn_prob_active"]
            + 0.30 * d["npact_active_10um"].astype(float)
            + 0.15 * d["qed"]
        )
        .sort_values("_rank_key", ascending=False)
        .head(30)
    )

    saliency_manifest: dict[str, Any] = {}
    for row in siddha_leads.itertuples(index=False):
        cid = row.imppat_phy_id
        smi = row.canonical_smiles
        occ = compute_atom_occlusion_attributions(model, smi, device=device)
        if occ is None:
            continue
        base_p, deltas = occ
        svg_path = SALIENCY_DIR / f"{cid}.svg"
        svg_txt = render_saliency_svg(smi, deltas, out_svg_path=svg_path)
        if svg_txt:
            saliency_manifest[cid] = {
                "imppat_phy_id": cid,
                "chemical_name": row.chemical_name,
                "canonical_smiles": smi,
                "gnn_prob_active": round(base_p, 4),
                "npact_active_10um": bool(row.npact_active_10um),
                "max_atom_delta": round(float(max(deltas)) if deltas else 0.0, 4),
                "svg_file": str(svg_path.relative_to(REPORTS_DIR.parent)),
            }

    out["provenance"] = Provenance.COMPUTED.value
    (REPORTS_DIR / "saliency_attributions.json").write_text(json.dumps(saliency_manifest, indent=2), encoding="utf-8")
    out.to_parquet(scored_parquet, index=False)

    metrics_payload = {
        "benchmark_dataset": "NCI-60 Human Tumor Cell Line Growth Inhibition Panel (DPD-Cancer UMAP-HDBSCAN ECFP4 Distance Partition; Strømme et al., arXiv:2603.26114)",
        "split_sizes": {"train": int(len(df_tr)), "val": int(len(df_va)), "test": int(len(df_te))},
        "test_strictly_unseen_murcko_scaffold_fraction": round(float(novel_scaf_mask_full.mean()), 4),
        "published_split_statistics": df_split_stats.to_dict(orient="records"),
        "models_full_test": {
            "PuttruGATv2": gnn_metrics,
            "HistGradientBoosting_ECFP4_2D": hgb_metrics,
            "RandomForest_ECFP4_2D": rf_metrics,
            "PuttruGATv2_HGB_Ensemble": ens_metrics,
        },
        "models_strictly_unseen_murcko_scaffolds": {
            "PuttruGATv2": gnn_novel_metrics,
            "HistGradientBoosting_ECFP4_2D": hgb_novel_metrics,
            "RandomForest_ECFP4_2D": rf_novel_metrics,
        },
        "imppat_applicability_domain_summary": {
            "n_total_phytochemicals": int(len(out)),
            "fraction_in_ad_tc_ge_028": round(float(out["in_applicability_domain"].mean()), 4),
            "fraction_high_conf_ad_tc_ge_040": round(float(out["high_conf_ad"].mean()), 4),
            "median_max_tanimoto": round(float(np.median(max_tc)), 4),
        },
        "training_history": history,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return out, metrics_payload


# ---------------------------------------------------------------------------
# Stage 4: Formulations Resolution, KG Build, Statistical Enrichment & Ranking
# ---------------------------------------------------------------------------
def _empty_formulations_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "formulation_id": pd.Series(dtype="object"),
            "canonical_name": pd.Series(dtype="object"),
            "formulation_name_tamil_script": pd.Series(dtype="object"),
            "dosage_category": pd.Series(dtype="object"),
            "classical_indication": pd.Series(dtype="object"),
            "cancer_indicated_strict": pd.Series(dtype="bool"),
            "cancer_indicated_broad": pd.Series(dtype="bool"),
            "matched_terms": pd.Series(dtype="object"),
            "corpus_source": pd.Series(dtype="object"),
            "source_file": pd.Series(dtype="object"),
            "source_page": pd.Series(dtype="Int64"),
            "extraction_method": pd.Series(dtype="object"),
            "field_pages_json": pd.Series(dtype="object"),
            "method_dosage_form": pd.Series(dtype="object"),
            "method_base_vehicle": pd.Series(dtype="object"),
            "method_heat_involved": pd.Series(dtype="object"),
            "method_heat_evidence": pd.Series(dtype="object"),
            "method_source_page": pd.Series(dtype="Int64"),
            "method_extraction_note": pd.Series(dtype="object"),
            "reference": pd.Series(dtype="object"),
            "provenance": pd.Series(dtype="object"),
        }
    )


def _empty_formulation_ingredients_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tamil_name_query": pd.Series(dtype="object"),
            "resolution_tier": pd.Series(dtype="object"),
            "origin_category": pd.Series(dtype="object"),
            "resolved_scientific_name": pd.Series(dtype="object"),
            "imppat_plant_id": pd.Series(dtype="object"),
            "standardised_part": pd.Series(dtype="object"),
            "authority_source": pd.Series(dtype="object"),
            "authority_file": pd.Series(dtype="object"),
            "source_page": pd.Series(dtype="Int64"),
            "provenance": pd.Series(dtype="object"),
            "confidence_score": pd.Series(dtype="float64"),
            "is_ambiguous": pd.Series(dtype="bool"),
            "candidate_species": pd.Series(dtype="object"),
            "safety_mineral_hint": pd.Series(dtype="object"),
            "resolution_route": pd.Series(dtype="object"),
            "imppat_match_route": pd.Series(dtype="object"),
            "resolution_confidence_tier": pd.Series(dtype="object"),
            "resolution_rule_details": pd.Series(dtype="object"),
            "formulation_id": pd.Series(dtype="object"),
            "ingredient_page": pd.Series(dtype="Int64"),
            "botanical_name_printed": pd.Series(dtype="object"),
            "tamil_script_verbatim": pd.Series(dtype="object"),
            "part_page": pd.Series(dtype="Int64"),
            "quantity_page": pd.Series(dtype="Int64"),
            "field_pages_json": pd.Series(dtype="object"),
        }
    )


def ingest_and_resolve_formulations(
    resolver: SiddhaTaxonomyResolver,
    require_sfi: bool = False,
    sfi_dir: Path | None = None,
    part_num: int = 1,
    ocr_lang: str = "tam+eng",
    force_ocr: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Ingest primary Siddha Formulary of India PDFs/JSONLs from `data/raw/sfi_part1/` via
    `ingest_sfi_directory` (with Tamil OCR + per-field page validation).
    When `require_sfi=True`, raises `MissingPrimarySourceError` if no primary files exist.
    Never falls back to unverified LLM formulations; when `require_sfi=False` and SFI is
    absent, returns empty schema-valid DataFrames with `corpus_mode = "no_primary_sfi_on_disk"`.
    """
    target_sfi_dir = sfi_dir or (RAW_DIR / "sfi_part1")
    sfi_extracts: list[SFIFormulationExtract] = []
    corpus_mode = "no_primary_sfi_on_disk"

    try:
        sfi_extracts = ingest_sfi_directory(
            target_sfi_dir,
            part_num=part_num,
            ocr_lang=ocr_lang,
            force_ocr=force_ocr,
        )
    except MissingPrimarySourceError as exc:
        if require_sfi:
            raise
        print(f"  [WARN] {exc} Proceeding with primary plant-level (N=1,151) analysis only.", flush=True)

    form_rows: list[dict[str, Any]] = []
    ing_rows: list[dict[str, Any]] = []

    if sfi_extracts:
        sfi_table_tsv = PROCESSED_DIR / "sfi_part1_single_drugs_appendix.tsv"
        if sfi_table_tsv.exists():
            resolver.load_sfi_table(sfi_table_tsv, raw_sfi_dir=target_sfi_dir)
        corpus_mode = f"sfi_part{part_num}_extracted_{len(sfi_extracts)}"
        export_expert_verification_sheet(
            sfi_extracts,
            REPORTS_DIR / "siddha_expert_cancer_verification_sheet.csv",
        )
        for f in sfi_extracts:
            if f.provenance == Provenance.UNVERIFIED_LLM:
                continue
            mt = f.method_tags
            form_rows.append(
                {
                    "formulation_id": f.sfi_id,
                    "canonical_name": f.formulation_name_tamil_translit,
                    "formulation_name_tamil_script": f.formulation_name_tamil_script or "",
                    "dosage_category": f.dosage_category,
                    "classical_indication": f.indications_verbatim,
                    "cancer_indicated_strict": f.indication_tier == CancerIndicationTier.TIER1_STRICT,
                    "cancer_indicated_broad": f.indication_tier
                    in {CancerIndicationTier.TIER1_STRICT, CancerIndicationTier.TIER2_BROAD},
                    "matched_terms": "|".join(f.matched_indication_terms),
                    "corpus_source": f"SFI_Part_{part_num}",
                    "source_file": f.source_file,
                    "source_page": int(f.source_page),
                    "extraction_method": f.extraction_method,
                    "field_pages_json": json.dumps(f.field_pages),
                    "method_dosage_form": mt.dosage_form,
                    "method_base_vehicle": mt.base_vehicle,
                    "method_heat_involved": mt.heat_involved,
                    "method_heat_evidence": mt.heat_evidence_verbatim,
                    "method_source_page": int(mt.source_page),
                    "method_extraction_note": "descriptive_only_never_modifies_scores",
                    "reference": f"Siddha Formulary of India Part {part_num} ({f.source_file}, p.{f.source_page})",
                    "provenance": f.provenance.value,
                }
            )
            for ing in f.ingredients:
                # Part 5.2: resolve strictly from Tamil name alone against on-disk SPI authority files
                res = resolver.resolve(
                    ing.tamil_name_verbatim,
                    raw_part=ing.part_used_verbatim,
                )
                d = res.model_dump()
                d["resolution_tier"] = res.resolution_tier.value
                d["origin_category"] = res.origin_category.value
                d["provenance"] = res.provenance.value
                d["candidate_species"] = "|".join(res.candidate_species)
                d["formulation_id"] = f.sfi_id
                d["ingredient_page"] = int(ing.source_page)
                d["botanical_name_printed"] = ing.botanical_name_printed or ""
                d["tamil_script_verbatim"] = ing.tamil_script_verbatim or ""
                d["part_page"] = ing.field_pages.get("part_used_verbatim")
                d["quantity_page"] = ing.field_pages.get("quantity_verbatim")
                d["field_pages_json"] = json.dumps(ing.field_pages)
                ing_rows.append(d)

    df_forms = pd.DataFrame(form_rows) if form_rows else _empty_formulations_df()
    df_ings = pd.DataFrame(ing_rows) if ing_rows else _empty_formulation_ingredients_df()
    return df_forms, df_ings, corpus_mode


def run_kg_enrichment_and_ranking(
    df_phy: pd.DataFrame | None = None,
    require_sfi: bool = False,
) -> dict[str, Any]:
    from puttrunet.safety import detect_phytotoxin_alerts

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if df_phy is None:
        df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")
    df_phy = add_model_disagreement_columns(df_phy)
    df_phy["phytotoxin_alerts"] = df_phy["canonical_smiles"].fillna("").map(
        lambda s: "|".join(detect_phytotoxin_alerts(str(s)))
    )
    df_phy.to_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet", index=False)

    print("[Stage 4] Building 1,151 Siddha plant table, resolving formulations & materializing KG...", flush=True)
    pm_tsv = RAW_DIR / "imppat3" / "Siddha_Plants_PubMed_Counts.tsv"
    df_plants = build_siddha_plants_master(pubmed_tsv=pm_tsv)

    spi_dir = RAW_DIR / "spi"
    ingest_spi_pdfs(spi_dir)
    spi_extra = spi_dir / "spi_authority_overrides.tsv"
    resolver = SiddhaTaxonomyResolver(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        spi_dir=spi_dir,
        extra_authority_tsv=spi_extra if spi_extra.exists() else None,
    )
    df_forms, df_form_ing, corpus_mode = ingest_and_resolve_formulations(
        resolver,
        require_sfi=require_sfi,
    )

    # Part 5.2 & 5.3: Export N=50 verification sheet (preserve completed human labels if already returned)
    expert_res_sheet = REPORTS_DIR / "siddha_expert_resolution_verification_50.csv"
    pre_verif = compute_expert_verification_kappa(expert_res_sheet)
    if pre_verif["status"] == "expert verification: not yet performed":
        export_resolution_expert_verification_sheet(df_form_ing, expert_res_sheet, n_sample=50, seed=42)
    expert_verif = compute_expert_verification_kappa(expert_res_sheet)
    expert_status_str = str(expert_verif["status"])

    coverage_report = build_name_resolution_coverage_report(
        df_form_ing,
        resolver.spi_authority_files,
        expert_verification_status=expert_status_str,
        sfi_authority_files=resolver.sfi_authority_files,
    )
    coverage_report["corpus_mode"] = corpus_mode
    coverage_report["expert_verification_details"] = expert_verif
    (REPORTS_DIR / "name_resolution_coverage.json").write_text(
        json.dumps(coverage_report, indent=2), encoding="utf-8"
    )
    from puttrunet.resolver_audit import build_resolver_precision_audit

    build_resolver_precision_audit(
        df_form_ing=df_form_ing,
        expert_sheet_path=expert_res_sheet,
        write_outputs=True,
    )

    # Compute plant-level anticancer efficacy aggregates across all 1,151 Siddha plants
    ppa_raw = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    phy_name_map = dict(zip(df_phy["imppat_phy_id"].astype(str), df_phy["chemical_name"].astype(str)))
    ppa_df, curation_audit = filter_imppat_culture_artifacts(
        ppa_raw,
        siddha_plant_ids=set(df_plants["plant_id"]),
        phy_name_map=phy_name_map,
    )
    (REPORTS_DIR / "imppat_curation_audit.json").write_text(
        json.dumps(curation_audit, indent=2), encoding="utf-8"
    )
    ppa_siddha = ppa_df[ppa_df["Plant_identifier"].isin(set(df_plants["plant_id"]))].copy()
    ppa_siddha["plant_part_std"] = ppa_siddha["Plant_part"].map(
        lambda p: standardise_plant_part(p) or "unspecified"
    )

    phy_idx = df_phy.set_index("imppat_phy_id")
    plant_to_cids: dict[str, set[str]] = (
        ppa_siddha.groupby("Plant_identifier")["IMPPAT_Phytochemical_identifier"].apply(set).to_dict()
    )

    plant_npact_frac: list[float] = []
    plant_npact_hits: list[int] = []
    plant_gnn_in_ad_mean: list[float] = []
    plant_gnn_top5: list[float] = []
    plant_gnn_unscreened_mean: list[float] = []
    plant_cyp3a4_top3: list[float] = []
    plant_phy_sets: list[set[str]] = []

    for row in df_plants.itertuples(index=False):
        cids = sorted(c for c in plant_to_cids.get(row.plant_id, set()) if c in phy_idx.index)
        plant_phy_sets.append(set(cids))
        if not cids:
            plant_npact_frac.append(np.nan)
            plant_npact_hits.append(0)
            plant_gnn_in_ad_mean.append(np.nan)
            plant_gnn_top5.append(np.nan)
            plant_gnn_unscreened_mean.append(np.nan)
            plant_cyp3a4_top3.append(np.nan)
            continue

        sub = phy_idx.loc[cids]
        hits = int(sub["npact_active_10um"].sum())
        plant_npact_hits.append(hits)
        plant_npact_frac.append(hits / len(sub))

        in_ad = sub[sub["in_applicability_domain"]]
        if not in_ad.empty:
            gvals = np.sort(in_ad["gnn_prob_active"].to_numpy(dtype=float))[::-1]
            plant_gnn_in_ad_mean.append(float(gvals.mean()))
            plant_gnn_top5.append(float(gvals[: min(5, len(gvals))].mean()))
        else:
            plant_gnn_in_ad_mean.append(np.nan)
            plant_gnn_top5.append(np.nan)

        unscreened_ad = sub[(sub["npact_id"] == "") & sub["in_applicability_domain"]]
        if not unscreened_ad.empty:
            plant_gnn_unscreened_mean.append(float(unscreened_ad["gnn_prob_active"].mean()))
        else:
            plant_gnn_unscreened_mean.append(np.nan)

        cvals = np.sort(sub["cyp3a4_prob"].dropna().to_numpy(dtype=float))[::-1]
        plant_cyp3a4_top3.append(float(cvals[: min(3, len(cvals))].mean()) if len(cvals) > 0 else np.nan)

    df_plants["n_npact_active_10um"] = plant_npact_hits
    df_plants["npact_hit_fraction"] = plant_npact_frac
    df_plants["gnn_in_ad_mean_prob"] = plant_gnn_in_ad_mean
    df_plants["gnn_top5_prob"] = plant_gnn_top5
    df_plants["gnn_unscreened_mean_prob"] = plant_gnn_unscreened_mean
    df_plants["cyp3a4_top3_prob"] = plant_cyp3a4_top3
    df_plants["log1p_n_phytochemicals"] = np.log1p(df_plants["n_phytochemicals"].to_numpy(dtype=float))
    df_plants["provenance"] = Provenance.COMPUTED.value
    df_phy["provenance"] = Provenance.COMPUTED.value

    model_thresholds, model_benchmarks = load_model_thresholds_and_benchmarks()
    df_plants, df_phy = compute_plant_multi_model_scores(
        df_plants=df_plants,
        plant_to_cids=plant_to_cids,
        df_phy=df_phy,
        thresholds=model_thresholds,
    )

    kg_counts = build_duckdb_and_neo4j_kg(df_plants, df_phy, df_forms, df_form_ing)
    print(f"  [OK] Knowledge Graph materialized: {kg_counts}", flush=True)

    # -----------------------------------------------------------------------
    # Stage 5: Statistical Enrichment Engine (100,000 Permutations + Controls)
    # -----------------------------------------------------------------------
    print("[Stage 5] Running exact Monte Carlo permutation tests (B=100,000) & literature-bias controls...", flush=True)

    # Downstream tests strictly include ONLY rows with n_phytochemicals > 0 AND pubmed_count_is_live == True
    live_pm_all_mask = (
        df_plants["pubmed_count_is_live"].fillna(False).to_numpy(dtype=bool)
        & df_plants["pubmed_total_count"].notna().to_numpy(dtype=bool)
    )
    has_chem_and_live_mask = (df_plants["n_phytochemicals"].to_numpy() > 0) & live_pm_all_mask
    df_p_chem = df_plants[has_chem_and_live_mask].copy().reset_index(drop=True)
    phy_sets_chem = [s for s, m in zip(plant_phy_sets, has_chem_and_live_mask) if m]

    # Joint 16-bin stratification: 4 quartiles of live PubMed citations x 4 quartiles of phytochemical degree
    pm_bins = pd.qcut(df_p_chem["log1p_pubmed_total"].rank(method="first"), q=4, labels=False).to_numpy()
    deg_bins = pd.qcut(df_p_chem["n_phytochemicals"].rank(method="first"), q=4, labels=False).to_numpy()
    joint_strata = pm_bins * 4 + deg_bins

    strict_mask = df_p_chem["cancer_indicated_strict"].to_numpy(dtype=bool)
    broad_mask = df_p_chem["cancer_indicated_broad"].to_numpy(dtype=bool)

    npact_active_ids = set(df_phy[df_phy["npact_active_10um"]]["imppat_phy_id"])
    gnn_high_ids = set(
        df_phy[df_phy["in_applicability_domain"] & (df_phy["gnn_prob_active"] >= 0.50)]["imppat_phy_id"]
    )

    enrichment_tests: list[dict[str, Any]] = []

    for label_name, mask_arr in [
        ("Strict Organ-Specific Neoplasm Siddha Plants", strict_mask),
        ("Broad Neoplasm/Antineoplastic Siddha Plants", broad_mask),
    ]:
        # 1. Measured NPACT Hit Fraction (Unstratified & Citation+Degree Stratified)
        enrichment_tests.append(
            exact_monte_carlo_permutation_test(
                df_p_chem["npact_hit_fraction"].to_numpy(),
                mask_arr,
                strata=None,
                n_permutations=100_000,
                hypothesis_name=f"{label_name} — Measured NPACT (<=10 uM) Hit Fraction",
                null_model_name="Size-Matched Unstratified (B=100,000)",
            ).to_dict()
        )
        enrichment_tests.append(
            exact_monte_carlo_permutation_test(
                df_p_chem["npact_hit_fraction"].to_numpy(),
                mask_arr,
                strata=joint_strata,
                n_permutations=100_000,
                hypothesis_name=f"{label_name} — Measured NPACT (<=10 uM) Hit Fraction",
                null_model_name="PubMed-Citation x Degree Stratified (B=100,000)",
            ).to_dict()
        )

        # 2. De-duplicated Chemical Union Hit Rate (eliminates shared hub-phytochemical inflation)
        enrichment_tests.append(
            unique_chemical_union_permutation_test(
                phy_sets_chem,
                npact_active_ids,
                mask_arr,
                strata=joint_strata,
                n_permutations=20_000,
                hypothesis_name=f"{label_name} — De-duplicated Chemical Union NPACT Hit Rate",
            ).to_dict()
        )
        enrichment_tests.append(
            unique_chemical_union_permutation_test(
                phy_sets_chem,
                gnn_high_ids,
                mask_arr,
                strata=joint_strata,
                n_permutations=20_000,
                hypothesis_name=f"{label_name} — De-duplicated Chemical Union GNN Active Rate",
            ).to_dict()
        )

        # 3. GNN-Predicted Anticancer Activity (In-AD Mean & Top-5 Mean — blind to publication counts)
        enrichment_tests.append(
            exact_monte_carlo_permutation_test(
                df_p_chem["gnn_top5_prob"].to_numpy(),
                mask_arr,
                strata=None,
                n_permutations=100_000,
                hypothesis_name=f"{label_name} — GNN Top-5 Predicted Anticancer Score (In-AD)",
                null_model_name="Size-Matched Unstratified (B=100,000)",
            ).to_dict()
        )
        enrichment_tests.append(
            exact_monte_carlo_permutation_test(
                df_p_chem["gnn_top5_prob"].to_numpy(),
                mask_arr,
                strata=joint_strata,
                n_permutations=100_000,
                hypothesis_name=f"{label_name} — GNN Top-5 Predicted Anticancer Score (In-AD)",
                null_model_name="PubMed-Citation x Degree Stratified (B=100,000)",
            ).to_dict()
        )

        # 4. Unscreened "Dark Phytochemical Space" GNN Score (compounds NEVER screened in NPACT)
        enrichment_tests.append(
            exact_monte_carlo_permutation_test(
                df_p_chem["gnn_unscreened_mean_prob"].to_numpy(),
                mask_arr,
                strata=joint_strata,
                n_permutations=100_000,
                hypothesis_name=f"{label_name} — Unscreened Phytochemicals ('Dark Space') GNN Mean",
                null_model_name="PubMed-Citation x Degree Stratified (B=100,000)",
            ).to_dict()
        )

    # HC3 Multivariable Regressions controlling for log(1 + PubMed citations) & log(1 + n_phytochemicals)
    regressions = [
        covariate_controlled_regression(df_p_chem, "npact_hit_fraction", "cancer_indicated_strict"),
        covariate_controlled_regression(df_p_chem, "gnn_top5_prob", "cancer_indicated_strict"),
        covariate_controlled_regression(df_p_chem, "gnn_unscreened_mean_prob", "cancer_indicated_strict"),
        covariate_controlled_regression(df_p_chem, "npact_hit_fraction", "cancer_indicated_broad"),
        covariate_controlled_regression(df_p_chem, "gnn_top5_prob", "cancer_indicated_broad"),
    ]

    print("[Stage 5b] Running multi-model & size-invariant robustness grid (B=100,000)...", flush=True)
    robustness_report = run_full_robustness_grid(
        df_plants=df_plants,
        df_phy=df_phy,
        ppa_siddha=ppa_siddha,
        thresholds=model_thresholds,
        benchmarks=model_benchmarks,
        n_permutations=100_000,
    )
    robustness_report["expert_verification"] = expert_status_str
    robustness_report["expert_verification_details"] = expert_verif
    robustness_report["analysis_role"] = f"PRIMARY ANALYSIS — Siddha Plants (N={int(len(df_plants))} total; N={int(len(df_p_chem))} in regression)"
    (REPORTS_DIR / "robustness_analysis.json").write_text(
        json.dumps(robustness_report, indent=2), encoding="utf-8"
    )

    # -----------------------------------------------------------------------
    # Stage 6: Candidate Shortlist Ranking, Sensitivity Check & External Validation
    # -----------------------------------------------------------------------
    print("[Stage 6] Ranking Siddha formulations, running ambiguity sensitivity & external validation...", flush=True)
    tgt_df = pd.read_csv(RAW_DIR / "imppat3" / "Target_IMPPAT_Phytochemicals.tsv", sep="\t", dtype=str).fillna("")
    ppa_siddha_std = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")

    df_ranked, df_explanations = score_and_rank_formulations(
        df_forms, df_form_ing, ppa_siddha_std, df_phy, tgt_df, exclude_ambiguous=False
    )
    df_ranked_no_ambig, _ = score_and_rank_formulations(
        df_forms, df_form_ing, ppa_siddha_std, df_phy, tgt_df, exclude_ambiguous=True
    )

    # Formulation-level permutation test STRICTLY on evaluable formulations (`EVALUATED`; excluding `NOT_EVALUABLE_NO_RESOLVED_PLANTS`)
    df_form_eval = df_ranked[
        (df_ranked["evaluation_status"] == "EVALUATED") & df_ranked["efficacy_score"].notna()
    ].copy()
    n_form_not_eval = int((df_ranked["evaluation_status"] == "NOT_EVALUABLE_NO_RESOLVED_PLANTS").sum()) if len(df_ranked) else 0
    formulation_tests: list[dict[str, Any]] = []
    if (
        len(df_form_eval) >= 6
        and 0 < int(df_form_eval["cancer_indicated_strict"].sum()) < len(df_form_eval)
    ):
        for col, label in [
            ("npact_hit_fraction", "Formulation Measured NPACT Hit Fraction"),
            ("pred_score_norm", "Formulation Size-Normalised Predicted Score"),
            ("pred_rank_pct_mean", "Formulation Mean Predicted Rank-Percentile"),
            ("efficacy_score", "Formulation Composite Efficacy Score"),
        ]:
            t_dict = exact_monte_carlo_permutation_test(
                df_form_eval[col].to_numpy(dtype=float),
                df_form_eval["cancer_indicated_strict"].to_numpy(dtype=bool),
                strata=None,
                n_permutations=100_000,
                hypothesis_name=f"[UNDERPOWERED PILOT, N={int(len(df_form_eval))}] Strict Puttru/Vippuruthi Formulations — {label}",
                null_model_name="Size-Matched Formulation Permutations (B=100,000)",
            ).to_dict()
            t_dict["analysis_role"] = f"UNDERPOWERED PILOT (N={int(len(df_form_eval))})"
            t_dict["underpowered_pilot"] = True
            t_dict["n_formulations"] = int(len(df_form_eval))
            formulation_tests.append(t_dict)

    # Taxonomic ambiguity sensitivity comparison
    sens_rho_val: float | None = None
    sens_p_val: float | None = None
    if not df_ranked.empty and not df_ranked_no_ambig.empty:
        merged_sens = df_ranked[["formulation_id", "puttrunet_priority_score", "efficacy_score"]].merge(
            df_ranked_no_ambig[["formulation_id", "puttrunet_priority_score", "efficacy_score"]],
            on="formulation_id",
            suffixes=("_all", "_no_ambig"),
        )
        merged_sens = merged_sens.dropna(subset=["puttrunet_priority_score_all", "puttrunet_priority_score_no_ambig"])
        if (
            len(merged_sens) >= 2
            and merged_sens["puttrunet_priority_score_all"].nunique() > 1
            and merged_sens["puttrunet_priority_score_no_ambig"].nunique() > 1
        ):
            sens_rho, sens_p = spearmanr(
                merged_sens["puttrunet_priority_score_all"], merged_sens["puttrunet_priority_score_no_ambig"]
            )
            if not np.isnan(sens_rho):
                sens_rho_val = round(float(sens_rho), 4)
            if not np.isnan(sens_p):
                sens_p_val = round(float(sens_p), 6)

    # External validation against Balasubramani et al., Bioinformation 22(3):1582-1592 (2026)
    df_bench = pd.read_parquet(PROCESSED_DIR / "bioinformation_2026_external_validation.parquet")
    ext_val = validate_against_published_invitro(df_ranked, df_bench)

    # Part 4: Size-invariance verification & +/-25% weight sensitivity audit
    part4_report = generate_ranking_validation_and_sensitivity_report(
        df_formulations=df_forms,
        df_form_ing=df_form_ing,
        df_ranked=df_ranked,
        df_plants=df_plants,
        ppa_df=ppa_siddha_std,
        df_phy=df_phy,
        tgt_df=tgt_df,
        ext_val=ext_val,
    )
    part4_report["expert_verification"] = expert_status_str
    part4_report["expert_verification_details"] = expert_verif
    part4_report["formulation_analysis_status"] = (
        f"UNDERPOWERED PILOT (N={int(len(df_form_eval))} evaluable, "
        f"N={n_form_not_eval} not evaluable out of N={int(len(df_forms))} extracted)"
    )
    part4_report["method_limitation_note"] = METHOD_LIMITATION_NOTE
    if isinstance(part4_report.get("formulation_weight_sensitivity"), dict):
        part4_report["formulation_weight_sensitivity"]["analysis_role"] = (
            f"UNDERPOWERED PILOT (N={int(len(df_form_eval))} evaluable; {n_form_not_eval} not evaluable)"
        )
    (REPORTS_DIR / "ranking_validation_and_sensitivity.json").write_text(
        json.dumps(part4_report, indent=2), encoding="utf-8"
    )
    controls_rep = part4_report.get("positive_negative_controls", {})
    (REPORTS_DIR / "positive_negative_controls.json").write_text(
        json.dumps(controls_rep, indent=2), encoding="utf-8"
    )

    from puttrunet.ranking import _PreparedCompoundContext, _plants_to_single_herb_cohort, _score_formulations_with_ctx
    from puttrunet.safety import build_safety_structural_audit

    sp_ctx = _PreparedCompoundContext(ppa_siddha_std, df_phy, tgt_df)
    df_sp_f, df_sp_ing = _plants_to_single_herb_cohort(df_plants, ppa_siddha_std)
    df_sp_scored, _ = _score_formulations_with_ctx(sp_ctx, df_sp_f, df_sp_ing, collect_explanations=False)
    safety_structural_audit = build_safety_structural_audit(df_phy, ppa_siddha_std, df_sp_scored)
    (REPORTS_DIR / "safety_structural_audit.json").write_text(
        json.dumps(safety_structural_audit, indent=2), encoding="utf-8"
    )

    from puttrunet.tissue_nci60 import run_tissue_matched_nci60_analysis

    tissue_matched_rep = run_tissue_matched_nci60_analysis(
        df_plants=df_plants,
        df_phy=df_phy,
        ppa_siddha=ppa_siddha_std,
        n_permutations=100_000,
        seed=42,
    )
    (REPORTS_DIR / "tissue_matched_nci60.json").write_text(
        json.dumps(tissue_matched_rep, indent=2), encoding="utf-8"
    )

    # Attach printed preparation method tags AFTER all scoring & sensitivity audits as descriptive metadata ONLY
    method_meta_cols = [
        "method_dosage_form",
        "method_base_vehicle",
        "method_heat_involved",
        "method_heat_evidence",
        "method_source_page",
        "method_extraction_note",
    ]
    if not df_ranked.empty and all(c in df_forms.columns for c in method_meta_cols):
        df_ranked = df_ranked.merge(
            df_forms[["formulation_id", *method_meta_cols]],
            on="formulation_id",
            how="left",
        )
    elif all(c not in df_ranked.columns for c in method_meta_cols):
        for c in method_meta_cols:
            df_ranked[c] = pd.Series(dtype="Int64" if c == "method_source_page" else "object")

    # Also audit ALL 87 records in Bioinformation 2026 through our heavy-metal/safety classifier
    from puttrunet.safety import classify_mineral_or_formulation_name

    bench_metal_flags = df_bench["canonical_name"].map(
        lambda nm: any(h["tier"] == "CRITICAL_HEAVY_METAL" for h in classify_mineral_or_formulation_name(nm))
    )
    external_audit_summary = {
        "total_study_records": int(len(df_bench)),
        "unique_formulations_reviewed": int(df_bench["canonical_name"].nunique()),
        "in_vitro_records": int((df_bench["evidence"] == "in_vitro").sum()),
        "in_vivo_records": int((df_bench["evidence"] == "in_vivo").sum()),
        "fraction_lacking_toxicity_assay": round(float((~df_bench["tox_studied"].astype(bool)).mean()), 4),
        "fraction_containing_critical_heavy_metals": round(float(bench_metal_flags.mean()), 4),
    }

    # Export ranked shortlists (Parquet keeps nullable NA/NaN; human TSVs render '—' strictly)
    df_ranked.to_csv(PROCESSED_DIR / "ranked_shortlist.tsv", sep="\t", index=False, na_rep="—")
    df_ranked.to_parquet(PROCESSED_DIR / "ranked_shortlist.parquet", index=False)
    df_ranked_no_ambig.to_csv(PROCESSED_DIR / "ranked_shortlist_no_ambiguous.tsv", sep="\t", index=False, na_rep="—")
    df_explanations.to_csv(PROCESSED_DIR / "compound_explanations.tsv", sep="\t", index=False)
    df_explanations.to_parquet(PROCESSED_DIR / "compound_explanations.parquet", index=False)

    # Top 50 Safe Siddha Anticancer Phytochemicals shortlist for wet-lab validation
    from puttrunet.safety import SCHEDULE_E1_AND_TOXIC_PLANTS, detect_phytotoxin_alerts

    siddha_cids_all = set(ppa_siddha["IMPPAT_Phytochemical_identifier"])
    tgt_onco = tgt_df[tgt_df["HGNC_Symbol"].isin(ONCOLOGY_HALLMARK_TARGETS)]
    cid_to_onco = (
        tgt_onco.groupby("IMPPAT_Phytochemical_identifier")["HGNC_Symbol"]
        .apply(lambda s: "|".join(sorted(set(s))))
        .to_dict()
    )
    safe_siddha_plants = df_plants[~df_plants["scientific_name"].isin(set(SCHEDULE_E1_AND_TOXIC_PLANTS.keys()))]
    cid_to_safe_plants = (
        ppa_siddha.merge(safe_siddha_plants[["plant_id", "scientific_name"]], left_on="Plant_identifier", right_on="plant_id")
        .groupby("IMPPAT_Phytochemical_identifier")["scientific_name"]
        .apply(lambda s: "; ".join(sorted(set(s))[:5]))
        .to_dict()
    )

    df_phy["phytotoxin_alerts"] = df_phy["canonical_smiles"].map(lambda s: "|".join(detect_phytotoxin_alerts(s)))
    df_top_compounds = (
        df_phy[
            df_phy["imppat_phy_id"].isin(set(cid_to_safe_plants.keys()))
            & df_phy["rdkit_valid"]
            & df_phy["in_applicability_domain"]
            & (df_phy["phytotoxin_alerts"] == "")
            & (df_phy["heavy_metal_atoms"] == "")
            & (df_phy["herg_prob"].fillna(0.0) < 0.48)
            & (df_phy["tox_composite_prob"] < 0.40)
        ]
        .copy()
        .assign(
            siddha_source_plants=lambda d: d["imppat_phy_id"].map(lambda x: cid_to_safe_plants.get(x, "")),
            oncology_hallmark_targets=lambda d: d["imppat_phy_id"].map(lambda x: cid_to_onco.get(x, "")),
            compound_priority_score=lambda d: np.round(
                (
                    TOP_COMPOUND_WEIGHT_PRED * d["ensemble_prob_active"]
                    + TOP_COMPOUND_WEIGHT_NPACT * d["npact_active_10um"].astype(float)
                    + TOP_COMPOUND_WEIGHT_QED * d["qed"]
                )
                * (
                    1.0
                    - TOP_COMPOUND_TOX_PENALTY_WEIGHT * d["tox_composite_prob"]
                    - TOP_COMPOUND_CYP3A4_PENALTY_WEIGHT * d["cyp3a4_prob"].fillna(0.0)
                ),
                4,
            ),
            provenance=Provenance.COMPUTED.value,
        )
        .sort_values("compound_priority_score", ascending=False)
        .head(50)
    )
    df_top_compounds.to_csv(PROCESSED_DIR / "top_siddha_anticancer_compounds.tsv", sep="\t", index=False)
    df_top_compounds.to_parquet(PROCESSED_DIR / "top_siddha_anticancer_compounds.parquet", index=False)

    # Also register ranked_shortlist, compound_explanations, external_validation & top_compounds in DuckDB
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.execute("DROP TABLE IF EXISTS plants")
        df_plants.to_parquet(PROCESSED_DIR / "siddha_plants.parquet", index=False)
        con.execute("CREATE TABLE plants AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "siddha_plants.parquet")])
        con.execute("CREATE OR REPLACE TABLE ranked_shortlist AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "ranked_shortlist.parquet")])
        con.execute("CREATE OR REPLACE TABLE compound_explanations AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "compound_explanations.parquet")])
        con.execute("CREATE OR REPLACE TABLE top_siddha_compounds AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "top_siddha_anticancer_compounds.parquet")])
        con.execute("CREATE OR REPLACE TABLE external_validation AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "bioinformation_2026_external_validation.parquet")])
        if (PROCESSED_DIR / "nci60_zscore_panels.parquet").exists():
            con.execute("CREATE OR REPLACE TABLE nci60_zscore_panels AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "nci60_zscore_panels.parquet")])
    finally:
        con.close()

    from puttrunet.chemotype_analysis import run_chemotype_stratified_analysis
    from puttrunet.predictor_audit import run_predictor_sensitivity_audit

    print("[Stage 6b] Running predictor sensitivity & potency-sweep audit + chemotype-stratified primary test...", flush=True)
    predictor_audit_rep = run_predictor_sensitivity_audit(write_json=True)
    chemotype_rep = run_chemotype_stratified_analysis(
        df_plants=df_plants,
        ppa_siddha=ppa_siddha_std,
        df_phy=df_phy,
        n_permutations=100_000,
        write_outputs=True,
    )

    live_counts_series = df_plants.loc[live_pm_all_mask, "pubmed_total_count"].dropna().astype(int)
    method_tags_summary = {
        "n_formulations": int(len(df_forms)),
        "dosage_form_counts": df_forms["method_dosage_form"].fillna("unspecified").value_counts().to_dict()
        if not df_forms.empty and "method_dosage_form" in df_forms.columns
        else {},
        "base_vehicle_counts": df_forms["method_base_vehicle"].fillna("unspecified").value_counts().to_dict()
        if not df_forms.empty and "method_base_vehicle" in df_forms.columns
        else {},
        "heat_involved_counts": {
            ("true" if k is True else "false" if k is False else "unspecified"): int(v)
            for k, v in df_forms["method_heat_involved"].value_counts(dropna=False).items()
        }
        if not df_forms.empty and "method_heat_involved" in df_forms.columns
        else {},
        "limitation_note": METHOD_LIMITATION_NOTE,
    }
    siddha_sub_phy = df_phy[df_phy["imppat_phy_id"].isin(siddha_cids_all)]
    siddha_disagree_cnt = int(siddha_sub_phy["model_disagreement"].sum())
    model_disagreement_summary = {
        "spread_threshold": 0.25,
        "consensus_definition": "median(gnn_prob_active, rf_prob_active, hgb_prob_active)",
        "spread_definition": "max - min across (gnn_prob_active, rf_prob_active, hgb_prob_active)",
        "total_phytochemical_rows": int(len(df_phy)),
        "total_rows_disagreement_gt_025": int(df_phy["model_disagreement"].sum()),
        "siddha_unique_phytochemicals": int(len(siddha_sub_phy)),
        "siddha_disagreement_gt_025_count": siddha_disagree_cnt,
        "siddha_disagreement_gt_025_frac": round(siddha_disagree_cnt / max(1, len(siddha_sub_phy)), 4),
    }

    results_payload = {
        "corpus_mode": corpus_mode,
        "primary_analysis_label": (
            f"PRIMARY ANALYSIS — Siddha Plants (N={int(len(df_plants))} total; N={int(len(df_p_chem))} in literature-controlled regression)"
        ),
        "model_disagreement_summary": model_disagreement_summary,
        "pubmed_covariate_audit": {
            "source_file": "Siddha_Plants_PubMed_Counts.tsv",
            "total_siddha_plants": int(len(df_plants)),
            "pubmed_count_is_live_true": int(live_pm_all_mask.sum()),
            "pubmed_count_is_live_false": int((~live_pm_all_mask).sum()),
            "n_entering_downstream_tests": int(len(df_p_chem)),
            "pubmed_total_count_min": int(live_counts_series.min()) if len(live_counts_series) else None,
            "pubmed_total_count_median": float(live_counts_series.median()) if len(live_counts_series) else None,
            "pubmed_total_count_max": int(live_counts_series.max()) if len(live_counts_series) else None,
        },
        "pubmed_covariate_complete_rows": int(live_pm_all_mask.sum()),
        "pubmed_source_file": "Siddha_Plants_PubMed_Counts.tsv",
        "knowledge_graph_counts": kg_counts,
        "siddha_plant_group_counts": {
            "total_siddha_plants": int(len(df_plants)),
            "siddha_plants_with_resolved_phytochemicals": int((df_plants["n_phytochemicals"] > 0).sum()),
            "siddha_plants_with_live_pubmed_and_phytochemicals": int(len(df_p_chem)),
            "strict_organ_neoplasm_plants": int(strict_mask.sum()),
            "broad_neoplasm_plants": int(broad_mask.sum()),
        },
        "siddha_plant_enrichment_tests": enrichment_tests,
        "literature_bias_controlled_regressions_hc3": regressions,
        "formulation_pilot_analysis": {
            "analysis_role": (
                f"UNDERPOWERED PILOT (N={int(len(df_form_eval))} evaluable; "
                f"N={n_form_not_eval} not evaluable out of N={int(len(df_forms))} extracted)"
            ),
            "underpowered_pilot": True,
            "n_formulations_extracted": int(len(df_forms)),
            "n_formulations_evaluated": int(len(df_form_eval)),
            "n_formulations_not_evaluable": n_form_not_eval,
            "note": (
                f"Formulation-level tests evaluate ONLY N={int(len(df_form_eval))} formulations with resolved plant chemistry "
                f"(excluding N={n_form_not_eval} NOT_EVALUABLE_NO_RESOLVED_PLANTS out of N={int(len(df_forms))} extracted); "
                "remains an UNDERPOWERED PILOT supplementary to the primary plant-level (N=1,151) analysis."
            ),
            "tests": formulation_tests,
        },
        "formulation_enrichment_tests": formulation_tests,
        "name_resolution_coverage_file": "name_resolution_coverage.json",
        "name_resolution_coverage_summary": coverage_report,
        "method_tags_summary": method_tags_summary,
        "expert_verification": expert_status_str,
        "expert_verification_details": expert_verif,
        "taxonomic_ambiguity_sensitivity": {
            "spearman_rho_all_vs_no_ambiguous": sens_rho_val,
            "p_value": sens_p_val,
            "n_ambiguous_ingredient_edges": int(df_form_ing["is_ambiguous"].astype(bool).sum()) if len(df_form_ing) else 0,
        },
        "external_validation_bioinformation_2026": ext_val,
        "external_review_landscape_audit": external_audit_summary,
        "ranking_validation_and_sensitivity_file": "ranking_validation_and_sensitivity.json",
        "imppat_curation_audit_file": "imppat_curation_audit.json",
        "imppat_curation_audit": curation_audit,
        "safety_structural_audit_file": "safety_structural_audit.json",
        "safety_structural_audit": {
            "per_smarts_alert_counts": safety_structural_audit.get("per_smarts_alert_counts", {}),
            "n_plants_gaining_structural_flag_beyond_lexicon": safety_structural_audit.get(
                "n_plants_gaining_structural_flag_beyond_lexicon", 0
            ),
            "n_food_or_single_compound_review_plants": safety_structural_audit.get(
                "n_food_or_single_compound_review_plants", 0
            ),
            "piper_longum_aristolactam_count": len(
                safety_structural_audit.get("piper_longum_aristolactam_verification", [])
            ),
            "wording_policy": safety_structural_audit.get("wording_policy", ""),
        },
        "positive_negative_controls_file": "positive_negative_controls.json",
        "positive_negative_controls_summary": {
            "summary_metrics": controls_rep.get("summary_metrics", {}),
            "size_bias_comparison": controls_rep.get("size_bias_comparison", {}),
            "clinical_tier_a_vs_negative_staples": (
                controls_rep.get("group_contrasts", {})
                .get("efficacy_score", {})
                .get("clinical_tier_a_vs_negative_staples", {})
            ),
            "all_positives_vs_negative_staples": (
                controls_rep.get("group_contrasts", {})
                .get("efficacy_score", {})
                .get("all_positives_vs_negative_staples", {})
            ),
            "honest_notes": controls_rep.get("honest_notes", []),
        },
        "ranking_size_invariance_summary": part4_report["mixture_size_invariance_benchmark"],
        "ranking_single_plant_weight_sensitivity_summary": part4_report["single_plant_weight_sensitivity"]["summary"],
        "ranking_formulation_weight_sensitivity_summary": part4_report["formulation_weight_sensitivity"]["summary"],
        "robustness_analysis_file": "robustness_analysis.json",
        "robustness_analysis_summary": robustness_report["overall_summary"],
        "tissue_matched_nci60_file": "tissue_matched_nci60.json",
        "tissue_matched_nci60_summary": {
            "one_sentence_conclusion": tissue_matched_rep.get("one_sentence_conclusion"),
            "compound_plant_coverage": tissue_matched_rep.get("compound_plant_coverage"),
            "organ_term_mapping_counts": {
                k: v for k, v in tissue_matched_rep.get("organ_term_mapping", {}).items() if k != "disposition_table"
            },
            "overall_tissue_matched_test": {
                k: (
                    {kk: vv for kk, vv in v.items() if "hist" not in kk}
                    if isinstance(v, dict)
                    else v
                )
                for k, v in tissue_matched_rep.get("overall_tissue_matched_test", {}).items()
            },
            "per_panel_results": tissue_matched_rep.get("per_panel_results", []),
        },
        "chemotype_stratified_analysis_file": "chemotype_stratified_analysis.json",
        "chemotype_stratified_analysis_summary": {
            "cohort": chemotype_rep.get("cohort", {}),
            "strata_primary_thr25": chemotype_rep.get("within_stratum_primary_1_2", {}).get("strata_primary_thr25", []),
            "hc3_puttrugatv2": {
                k: {kk: vv for kk, vv in v.items() if kk != "terms"}
                for k, v in chemotype_rep.get("hc3_chemotype_adjustment_1_3", {}).get("PuttruGATv2", {}).items()
            },
            "verdict_1_5": chemotype_rep.get("verdict_1_5"),
        },
        "predictor_sensitivity_audit_file": "predictor_sensitivity_audit.json",
        "predictor_sensitivity_audit_summary": {
            "known_active_recall_1_1": {
                coh: {
                    crit: {
                        "all_n": blk["all"]["n"],
                        "ensemble_ge_050": blk["all"]["models"]["ensemble"]["at_0_50"],
                    }
                    for crit, blk in det.get("criteria", {}).items()
                }
                for coh, det in predictor_audit_rep.get("known_active_recall_1_1", {}).items()
            },
            "recall_by_measured_potency_band_2_1": predictor_audit_rep.get("recall_by_measured_potency_band_2_1"),
            "threshold_80pct_recall_1um_2_3": predictor_audit_rep.get("threshold_80pct_recall_1um_2_3"),
        },
        "measured_vs_predicted_discordance": robustness_report["measured_vs_predicted_discordance"],
    }
    (REPORTS_DIR / "enrichment_and_validation_results.json").write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )
    from puttrunet.figures import generate_all_figures

    generate_all_figures()
    print("  [OK] Enrichment, safety-screened shortlist, figures & external validation written to reports/", flush=True)
    return results_payload


def run_full_pipeline(force_retrain: bool = False, epochs: int = 16, require_sfi: bool = False) -> dict[str, Any]:
    df_phy = prepare_phytochemicals_and_npact()
    df_phy, safety_metrics = train_and_score_safety_models(df_phy, force_retrain=force_retrain)
    df_phy, nci60_metrics = train_and_benchmark_nci60(df_phy, epochs=epochs, force_retrain=force_retrain)
    enrichment_res = run_kg_enrichment_and_ranking(df_phy, require_sfi=require_sfi)
    return {
        "safety_metrics": safety_metrics,
        "nci60_metrics": nci60_metrics,
        "enrichment_and_validation": enrichment_res,
    }
