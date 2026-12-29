"""
Predictor Validity & Known-Active Sensitivity Audit for PuttruNet (Part 1).

Quantifies:
  1. Known-active recall (+ 95% Wilson CI) on measured NPACT actives (<= 1 uM, <= 10 uM potency,
     and pipeline active flag) across all IMPPAT (18,314) and curated Siddha (11,704) compounds,
     broken down by In-AD (Tc >= 0.28) vs Out-of-AD and per model (PuttruGATv2, RF, HGB, Ensemble).
  2. Specific behavior on Paclitaxel, Curcumin, and clinical/curated Taxus & Curcuma analogues
     including Tanimoto AD distance (1 - Tc), DPD-Cancer label provenance, and model consensus/spread.
  3. Compound-class & Murcko-scaffold blind spots across all 11,704 curated Siddha phytochemicals,
     flagging every class whose known-active recall falls below the global rate.
  4. AD-vs-accuracy diagnosis for Taxus wallichiana, Taxus baccata, and Curcuma longa.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import average_precision_score, precision_recall_curve

from puttrunet.config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.schemas import Provenance


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None, float | None]:
    """Return (proportion, wilson_low, wilson_high) at 95% confidence."""
    if n <= 0:
        return None, None, None
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return round(p, 4), round(lo, 4), round(hi, 4)


_CLASS_SMARTS_DEFS: list[tuple[str, str]] = [
    ("Taxane / Taxoid", "[#6]12-[#6]-[#6]-[#6](=[#6])-[#6]3(-[#6])-[#6]-[#6]-[#6]1-[#6]-[#6]-[#6]-23"),
    ("Curcuminoid / Diarylheptanoid", "c1ccccc1~[#6]~[#6]~[#6](=[OX1])~[#6]~[#6](~[OX1])~[#6]~[#6]~c2ccccc2"),
    ("Curcuminoid / Diarylheptanoid (keto-phenol)", "c1ccccc1~[#6]~[#6]~[#6](=[OX1])~[#6]~[#6]~[#6]~[#6]~c2ccccc2"),
    ("Flavonoid / Isoflavonoid / Chalcone", "O=c1cc(-c2ccccc2)oc2ccccc12"),
    ("Flavonoid / Isoflavonoid / Chalcone", "O=c1c(-c2ccccc2)coc2ccccc12"),
    ("Flavonoid / Isoflavonoid / Chalcone", "O=C1CC(c2ccccc2)Oc2ccccc12"),
    ("Flavonoid / Isoflavonoid / Chalcone", "c1ccc(OC2CCCc3ccccc32)cc1"),
    ("Flavonoid / Isoflavonoid / Chalcone", "O=C(C=Cc1ccccc1)c1ccccc1"),
    ("Anthraquinone / Naphthoquinone", "O=C1c2ccccc2C(=O)c2ccccc12"),
    ("Anthraquinone / Naphthoquinone", "O=C1C=CC(=O)c2ccccc12"),
    ("Anthraquinone / Naphthoquinone", "O=C1C(=O)c2ccccc2c2ccccc12"),
    ("Coumarin / Chromone / Xanthone", "O=c1ccc2ccccc2o1"),
    ("Coumarin / Chromone / Xanthone", "O=c1ccoc2ccccc12"),
    ("Coumarin / Chromone / Xanthone", "O=c1c2ccccc2oc2ccccc12"),
    ("Steroid / Cardenolide / Withanolide", "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]2~[#6]~[#6]~[#6]2~[#6]1~[#6]~[#6]~[#6]2"),
    ("Triterpenoid (Pentacyclic / Saponin)", "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]2~[#6]~[#6]~[#6]2~[#6]1~[#6]~[#6]~[#6]1~[#6]2~[#6]~[#6]~[#6]~[#6]1"),
    ("Vinca / Indole Alkaloid", "c1ccc2[nH,nX3]ccc2c1"),
    ("Alkaloid (Non-Indole N-Heterocycle / Basic Amine)", "[#7;R]"),
    ("Sesquiterpene Lactone / Lactone Terpene", "O=C1OCC=C1"),
]

_COMPILED_CLASS_SMARTS: list[tuple[str, Chem.Mol]] = []
for _cname, _sma in _CLASS_SMARTS_DEFS:
    _m = Chem.MolFromSmarts(_sma)
    if _m is not None:
        _COMPILED_CLASS_SMARTS.append((_cname, _m))


def classify_phytochemical_class(
    smiles: str,
    name: str,
    ring_count: int,
    mw: float,
    murcko_scaffold: str,
) -> str:
    """Deterministic, mutually exclusive natural-product class assignment via RDKit SMARTS + structural rules."""
    low_name = (name or "").lower()
    mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if mol is None:
        return "Unparsed / Invalid Structure"

    # Specific priority checks matching clinically important Siddha scaffolds
    if "taxol" in low_name or "baccatin" in low_name or "taxifolin" not in low_name and (
        "taxan" in low_name or "taxin" in low_name or "taxoid" in low_name or "cephalomannine" in low_name
    ):
        return "Taxane / Taxoid Diterpenoid"
    if "curcumin" in low_name:
        return "Curcuminoid / Diarylheptanoid"

    # 6-8-6 or oxetane-fused taxane skeleton catch via SMARTS on molecules with MW >= 450 & ring_count >= 3 & 0 nitrogens or taxoid carbocycle
    for pat_label, pat_mol in _COMPILED_CLASS_SMARTS:
        if mol.HasSubstructMatch(pat_mol):
            if pat_label.startswith("Taxane"):
                return "Taxane / Taxoid Diterpenoid"
            if pat_label.startswith("Curcuminoid"):
                return "Curcuminoid / Diarylheptanoid"
            if pat_label.startswith("Flavonoid"):
                return "Flavonoid / Isoflavonoid / Chalcone"
            if pat_label.startswith("Anthraquinone"):
                return "Anthraquinone / Naphthoquinone"
            if pat_label.startswith("Coumarin"):
                return "Coumarin / Chromone / Xanthone"
            if pat_label.startswith("Triterpenoid"):
                return "Pentacyclic Triterpenoid / Saponin"
            if pat_label.startswith("Steroid"):
                return "Steroid / Withanolide / Cardenolide"
            if pat_label == "Vinca / Indole Alkaloid":
                return "Indole / Vinca Alkaloid"
            if pat_label.startswith("Alkaloid"):
                return "Alkaloid (Other N-Heterocycle)"

    # Remaining nitrogen-containing compounds (colchicinoids, amides like capsaicin/piperine-like non-ring N, amino acids)
    has_n = any(a.GetAtomicNum() == 7 for a in mol.GetAtoms())
    has_arom = any(a.GetIsAromatic() for a in mol.GetAtoms())
    n_c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)

    if has_n:
        return "Alkaloid / Amide (Acyclic N)"
    if ring_count == 0:
        if 8 <= n_c <= 12 and mw <= 220:
            return "Acyclic Monoterpenoid / Volatile"
        return "Aliphatic Lipid / Fatty Acid / Sugar"
    if has_arom:
        if n_c >= 18 and ring_count >= 2:
            return "Lignan / Polyphenol / Aromatic Diterpene"
        return "Simple Phenolic / Phenylpropanoid / Aryl"
    # Saturated / non-aromatic terpenoids by carbon skeleton size
    if n_c >= 27:
        return "Triterpenoid / Non-Pentacyclic Terpenoid"
    if 18 <= n_c <= 26:
        return "Diterpenoid (Non-Taxane)"
    if 13 <= n_c <= 17:
        return "Sesquiterpenoid / Sesquiterpene Lactone"
    if 9 <= n_c <= 12:
        return "Monoterpenoid (Cyclic)"
    return "Other Alicyclic / Miscellaneous"


def _eval_model_recall_block(
    df: pd.DataFrame,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute recall + 95% Wilson CI per model (at >= 0.50 AND model MCC threshold) split by AD."""
    model_cols = [
        ("ensemble", "PuttruGATv2_HGB_Ensemble", "ensemble_prob_active"),
        ("gnn", "PuttruGATv2", "gnn_prob_active"),
        ("rf", "RandomForest_ECFP4_2D", "rf_prob_active"),
        ("hgb", "HistGradientBoosting_ECFP4_2D", "hgb_prob_active"),
    ]
    out: dict[str, Any] = {}
    for ad_label, ad_mask in [
        ("all", pd.Series(True, index=df.index)),
        ("in_ad", df["in_applicability_domain"].astype(bool)),
        ("out_of_ad", ~df["in_applicability_domain"].astype(bool)),
    ]:
        sub = df[ad_mask]
        n_sub = int(len(sub))
        ad_entry: dict[str, Any] = {"n": n_sub, "models": {}}
        for short_m, full_m, col in model_cols:
            probs = sub[col].dropna()
            n_valid = int(len(probs))
            k_50 = int((probs >= 0.50).sum())
            r50, lo50, hi50 = wilson_ci(k_50, n_valid)
            cal_thr = float(thresholds.get(full_m, 0.50))
            k_cal = int((probs >= cal_thr).sum())
            rc, loc, hic = wilson_ci(k_cal, n_valid)
            ad_entry["models"][short_m] = {
                "model_name": full_m,
                "n": n_valid,
                "at_0_50": {
                    "threshold": 0.50,
                    "k_predicted_active": k_50,
                    "recall": r50,
                    "wilson_ci95_low": lo50,
                    "wilson_ci95_high": hi50,
                },
                "at_calibrated_mcc_thr": {
                    "threshold": cal_thr,
                    "k_predicted_active": k_cal,
                    "recall": rc,
                    "wilson_ci95_low": loc,
                    "wilson_ci95_high": hic,
                },
                "mean_prob": round(float(probs.mean()), 4) if n_valid else None,
                "median_prob": round(float(probs.median()), 4) if n_valid else None,
            }
        out[ad_label] = ad_entry
    return out


def _lookup_dpd_cancer_labels(target_iks: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Match target 14/27-char InChIKeys directly against raw DPD-Cancer train/val/test CSVs."""
    hits: dict[str, list[dict[str, Any]]] = {}
    nci_dir = RAW_DIR / "nci60"
    if not nci_dir.exists() or not target_iks:
        return hits
    for split in ("train", "val", "test"):
        csv_p = nci_dir / f"dpd_cancer_{split}.csv"
        if not csv_p.exists():
            continue
        df_s = pd.read_csv(csv_p)
        for row in df_s.itertuples(index=False):
            m = Chem.MolFromSmiles(str(row.smiles))
            if m is None:
                continue
            ik = Chem.MolToInchiKey(m)
            if ik in target_iks or ik[:14] in target_iks:
                rec = {"split": split, "activity": int(row.Activity), "inchikey": ik, "smiles": str(row.smiles)}
                hits.setdefault(ik, []).append(rec)
                hits.setdefault(ik[:14], []).append(rec)
    return hits


def _compute_potency_band_and_sweep(
    phy: pd.DataFrame,
    sid: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Compute Item 2:
      2.1 Ensemble (>=0.50) + individual model recall by disjoint measured NPACT potency band
      2.2 Threshold sweep 0.05..0.95 (0.05 step) + full PR curve & AP on NPACT-measured compounds
      2.3 Exact continuous and 0.05-grid thresholds achieving >=80% recall on <=1 uM actives
    """
    bands_def: list[tuple[str, float | None, float | None]] = [
        ("<= 0.1 uM", None, 0.1),
        ("0.1 - 1 uM", 0.1, 1.0),
        ("1 - 10 uM", 1.0, 10.0),
        ("10 - 100 uM", 10.0, 100.0),
        ("> 100 uM", 100.0, None),
    ]
    potency_bands_out: dict[str, Any] = {}
    for cohort_key, df_c in [("all_imppat_18314", phy), ("curated_siddha_11704", sid)]:
        np_sub = df_c[df_c["npact_id"].fillna("") != ""].copy()
        pot = np_sub["npact_best_potency_um"]
        rows_b: list[dict[str, Any]] = []
        for bname, lo_exc, hi_inc in bands_def:
            mask = pot.notna()
            if lo_exc is not None:
                mask = mask & (pot > lo_exc)
            if hi_inc is not None:
                mask = mask & (pot <= hi_inc)
            bsub = np_sub[mask]
            n_b = int(len(bsub))
            k_ens = int((bsub["ensemble_prob_active"] >= 0.50).sum())
            r_ens, lo_ens, hi_ens = wilson_ci(k_ens, n_b)
            rows_b.append(
                {
                    "potency_band": bname,
                    "n": n_b,
                    "k_ensemble_ge_050": k_ens,
                    "ensemble_recall": r_ens,
                    "wilson_ci95_low": lo_ens,
                    "wilson_ci95_high": hi_ens,
                    "gnn_recall_ge_050": wilson_ci(int((bsub["gnn_prob_active"] >= 0.50).sum()), n_b)[0],
                    "rf_recall_ge_050": wilson_ci(int((bsub["rf_prob_active"] >= 0.50).sum()), n_b)[0],
                    "hgb_recall_ge_050": wilson_ci(int((bsub["hgb_prob_active"] >= 0.50).sum()), n_b)[0],
                    "mean_ensemble_prob": round(float(bsub["ensemble_prob_active"].mean()), 4) if n_b else None,
                    "median_ensemble_prob": round(float(bsub["ensemble_prob_active"].median()), 4) if n_b else None,
                }
            )
        na_sub = np_sub[pot.isna()]
        n_na = int(len(na_sub))
        k_na = int((na_sub["ensemble_prob_active"] >= 0.50).sum())
        r_na, lo_na, hi_na = wilson_ci(k_na, n_na)
        rows_b.append(
            {
                "potency_band": "Unquantified / NaN IC50 (NPACT-matched)",
                "n": n_na,
                "k_ensemble_ge_050": k_na,
                "ensemble_recall": r_na,
                "wilson_ci95_low": lo_na,
                "wilson_ci95_high": hi_na,
                "gnn_recall_ge_050": wilson_ci(int((na_sub["gnn_prob_active"] >= 0.50).sum()), n_na)[0],
                "rf_recall_ge_050": wilson_ci(int((na_sub["rf_prob_active"] >= 0.50).sum()), n_na)[0],
                "hgb_recall_ge_050": wilson_ci(int((na_sub["hgb_prob_active"] >= 0.50).sum()), n_na)[0],
                "mean_ensemble_prob": round(float(na_sub["ensemble_prob_active"].mean()), 4) if n_na else None,
                "median_ensemble_prob": round(float(na_sub["ensemble_prob_active"].median()), 4) if n_na else None,
                "n_in_vivo_or_flag_active": int(na_sub["npact_active_10um"].astype(bool).sum()),
            }
        )
        potency_bands_out[cohort_key] = {
            "n_npact_matched": int(len(np_sub)),
            "n_numeric_potency": int(pot.notna().sum()),
            "bands": rows_b,
        }

    # 2.2 Threshold sweep (0.05..0.95 step 0.05) + full PR curves & AP on NPACT-measured subsets
    sweep_thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
    sweep_out: dict[str, Any] = {}
    thr80_out: dict[str, Any] = {"operating_threshold_unchanged": True, "operating_threshold_ensemble": 0.50, "cohorts": {}}

    eval_scopes = [
        ("all_imppat_numeric_potency_627", phy[phy["npact_best_potency_um"].notna()].copy(), "All IMPPAT compounds with quantitative NPACT IC50/potency (excludes 189 unquantified NPACT entries)"),
        ("all_imppat_npact_matched_816", phy[phy["npact_id"].fillna("") != ""].copy(), "All NPACT-matched IMPPAT compounds (treats 189 NaN-potency entries as negative against <=1 / <=10 uM numeric cutoffs)"),
        ("curated_siddha_numeric_potency_485", sid[sid["npact_best_potency_um"].notna()].copy(), "Curated Siddha compounds with quantitative NPACT potency"),
        ("curated_siddha_npact_matched_643", sid[sid["npact_id"].fillna("") != ""].copy(), "All NPACT-matched Curated Siddha compounds"),
    ]
    sid_probs_all = sid["ensemble_prob_active"].to_numpy(dtype=float)

    for scope_key, df_m, desc in eval_scopes:
        probs = df_m["ensemble_prob_active"].to_numpy(dtype=float)
        pot = df_m["npact_best_potency_um"]
        y1 = (pot.notna() & (pot <= 1.0)).astype(int).to_numpy()
        y10 = (pot.notna() & (pot <= 10.0)).astype(int).to_numpy()
        n1_pos, n10_pos = int(y1.sum()), int(y10.sum())

        ap1 = round(float(average_precision_score(y1, probs)), 4) if n1_pos > 0 else None
        ap10 = round(float(average_precision_score(y10, probs)), 4) if n10_pos > 0 else None
        p_c1, r_c1, t_c1 = precision_recall_curve(y1, probs)
        p_c10, r_c10, t_c10 = precision_recall_curve(y10, probs)

        sweep_rows: list[dict[str, Any]] = []
        for thr in sweep_thresholds:
            pred = probs >= thr
            n_pred = int(pred.sum())
            tp1 = int((pred & (y1 == 1)).sum())
            tp10 = int((pred & (y10 == 1)).sum())
            r1 = round(float(tp1 / n1_pos), 4) if n1_pos > 0 else None
            p1 = round(float(tp1 / n_pred), 4) if n_pred > 0 else None
            f1_1 = round(float(2 * p1 * r1 / (p1 + r1)), 4) if (p1 is not None and r1 is not None and (p1 + r1) > 0) else None
            r10 = round(float(tp10 / n10_pos), 4) if n10_pos > 0 else None
            p10 = round(float(tp10 / n_pred), 4) if n_pred > 0 else None
            f1_10 = round(float(2 * p10 * r10 / (p10 + r10)), 4) if (p10 is not None and r10 is not None and (p10 + r10) > 0) else None
            sid_pos_n = int((sid_probs_all >= thr).sum())
            sweep_rows.append(
                {
                    "threshold": thr,
                    "n_predicted_positive": n_pred,
                    "le_1um_tp": tp1,
                    "le_1um_recall": r1,
                    "le_1um_precision": p1,
                    "le_1um_f1": f1_1,
                    "le_10um_tp": tp10,
                    "le_10um_recall": r10,
                    "le_10um_precision": p10,
                    "le_10um_f1": f1_10,
                    "curated_siddha_flagged_count": sid_pos_n,
                    "curated_siddha_flagged_frac": round(float(sid_pos_n / max(1, len(sid_probs_all))), 4),
                }
            )

        sweep_out[scope_key] = {
            "description": desc,
            "n_measured": int(len(df_m)),
            "n_pos_le_1um": n1_pos,
            "base_rate_le_1um": round(float(n1_pos / max(1, len(df_m))), 4),
            "average_precision_le_1um": ap1,
            "n_pos_le_10um": n10_pos,
            "base_rate_le_10um": round(float(n10_pos / max(1, len(df_m))), 4),
            "average_precision_le_10um": ap10,
            "sweep_005_to_095": sweep_rows,
            "pr_curve_le_1um": {
                "precision": [round(float(x), 4) for x in p_c1.tolist()],
                "recall": [round(float(x), 4) for x in r_c1.tolist()],
                "thresholds": [round(float(x), 4) for x in t_c1.tolist()],
            },
            "pr_curve_le_10um": {
                "precision": [round(float(x), 4) for x in p_c10.tolist()],
                "recall": [round(float(x), 4) for x in r_c10.tolist()],
                "thresholds": [round(float(x), 4) for x in t_c10.tolist()],
            },
        }

        # 2.3 Exact continuous + 0.05-grid threshold achieving >=80% recall on <=1 uM actives
        pos_probs_sorted = np.sort(probs[y1 == 1])[::-1]
        k80 = int(math.ceil(0.80 * len(pos_probs_sorted)))
        thr_exact = float(pos_probs_sorted[k80 - 1])
        pred_e = probs >= thr_exact
        tp_e = int((pred_e & (y1 == 1)).sum())
        sid_e_n = int((sid_probs_all >= thr_exact).sum())
        grid_80 = [r for r in sweep_rows if r["le_1um_recall"] is not None and r["le_1um_recall"] >= 0.80]
        highest_grid_80 = grid_80[-1] if grid_80 else None
        thr80_out["cohorts"][scope_key] = {
            "n_pos_le_1um": n1_pos,
            "k_needed_for_80pct": k80,
            "exact_threshold_for_ge_80pct_recall": round(thr_exact, 4),
            "exact_recall_at_threshold": round(float(tp_e / n1_pos), 4),
            "exact_precision_at_threshold": round(float(tp_e / max(1, int(pred_e.sum()))), 4),
            "n_predicted_positive_at_exact_thr": int(pred_e.sum()),
            "curated_siddha_flagged_at_exact_thr": sid_e_n,
            "curated_siddha_flagged_frac_at_exact_thr": round(float(sid_e_n / max(1, len(sid_probs_all))), 4),
            "highest_005_grid_step_clearing_80pct": highest_grid_80,
        }

    return potency_bands_out, sweep_out, thr80_out


def run_predictor_sensitivity_audit(
    write_json: bool = True,
) -> dict[str, Any]:
    """Execute complete Part 1 predictor validity & known-active sensitivity audit."""
    phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet").copy()
    ppa = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet").copy()
    plants = pd.read_parquet(PROCESSED_DIR / "siddha_plants.parquet").copy()
    bench = json.loads((REPORTS_DIR / "nci60_benchmark_metrics.json").read_text(encoding="utf-8"))
    thresholds = {k: float(v.get("threshold", 0.50)) for k, v in bench.get("models_full_test", {}).items()}

    siddha_cids = set(ppa["IMPPAT_Phytochemical_identifier"].astype(str))
    sid = phy[phy["imppat_phy_id"].astype(str).isin(siddha_cids)].copy()

    # 1.1 Known-Active Recall with 95% Wilson CI across all IMPPAT vs curated Siddha
    recall_summary: dict[str, Any] = {}
    for cohort_key, df_c in [("all_imppat_18314", phy), ("curated_siddha_11704", sid)]:
        pot_col = df_c["npact_best_potency_um"]
        subsets = {
            "measured_le_1um": df_c[pot_col.notna() & (pot_col <= 1.0)],
            "measured_le_10um_potency": df_c[pot_col.notna() & (pot_col <= 10.0)],
            "npact_active_10um_pipeline_flag": df_c[df_c["npact_active_10um"].astype(bool)],
        }
        cohort_res: dict[str, Any] = {"n_cohort": int(len(df_c)), "criteria": {}}
        for crit_name, df_act in subsets.items():
            cohort_res["criteria"][crit_name] = _eval_model_recall_block(df_act, thresholds)
        # Note explicit count difference between potency <= 10 uM and pipeline active flag
        n_pot10 = int((pot_col.notna() & (pot_col <= 10.0)).sum())
        n_flag10 = int(df_c["npact_active_10um"].astype(bool).sum())
        cohort_res["note_10um_flag_vs_potency"] = (
            f"npact_active_10um flag includes {n_flag10 - n_pot10} in_vivo_active compounds whose in-vitro best_potency_um is >10 uM or NaN "
            f"(strict potency <= 10 uM: N={n_pot10}; pipeline active flag: N={n_flag10}; potency <= 1 uM: N={int((pot_col.notna() & (pot_col <= 1.0)).sum())})."
        )
        recall_summary[cohort_key] = cohort_res

    # 1.2 Paclitaxel & Curcumin (+ related Taxus / Curcuma & clinical controls)
    focus_names = [
        "Paclitaxel", "10-Deacetyltaxol", "10-Deacetylbaccatin III", "Baccatin III",
        "19-Hydroxybaccatin III", "1-Hydroxybaccatin I", "Baccatin IV", "2',7-Diacetyltaxol",
        "Curcumin", "Demethoxycurcumin", "Bisdemethoxycurcumin", "Cyclocurcumin",
        "Hexahydrocurcumin", "Vincristine", "Vinblastine", "Colchicine",
    ]
    focus_rows = phy[phy["chemical_name"].isin(focus_names)].copy()
    target_iks = set(focus_rows["inchikey"].dropna().astype(str)) | set(focus_rows["inchikey14"].dropna().astype(str))
    dpd_hits = _lookup_dpd_cancer_labels(target_iks)

    plant_name_map = dict(zip(plants["plant_id"].astype(str), plants["scientific_name"].astype(str)))
    cid_to_plants: dict[str, list[str]] = (
        ppa.groupby("IMPPAT_Phytochemical_identifier")["Plant_identifier"]
        .apply(lambda s: sorted({plant_name_map.get(str(p), str(p)) for p in s}))
        .to_dict()
    )

    pac_cur_records: list[dict[str, Any]] = []
    for r in focus_rows.itertuples(index=False):
        cid = str(r.imppat_phy_id)
        ik = str(r.inchikey or "")
        dpd_recs = dpd_hits.get(ik) or dpd_hits.get(str(r.inchikey14 or ""), [])
        tc_sim = float(r.max_tanimoto_ad) if pd.notna(r.max_tanimoto_ad) else None
        pac_cur_records.append(
            {
                "imppat_phy_id": cid,
                "chemical_name": str(r.chemical_name),
                "in_curated_siddha_11704": cid in siddha_cids,
                "siddha_plants_sample": cid_to_plants.get(cid, [])[:10],
                "n_siddha_plants": len(cid_to_plants.get(cid, [])),
                "in_applicability_domain": bool(r.in_applicability_domain),
                "max_tanimoto_ad": round(tc_sim, 4) if tc_sim is not None else None,
                "tanimoto_distance_to_nci60_train": round(1.0 - tc_sim, 4) if tc_sim is not None else None,
                "top5_tanimoto_ad": round(float(r.top5_tanimoto_ad), 4) if pd.notna(r.top5_tanimoto_ad) else None,
                "gnn_prob_active": round(float(r.gnn_prob_active), 4),
                "rf_prob_active": round(float(r.rf_prob_active), 4),
                "hgb_prob_active": round(float(r.hgb_prob_active), 4),
                "ensemble_prob_active": round(float(r.ensemble_prob_active), 4),
                "model_consensus_prob": round(float(r.model_consensus_prob), 4),
                "model_spread": round(float(r.model_spread), 4),
                "npact_id": str(r.npact_id or ""),
                "npact_best_potency_um": round(float(r.npact_best_potency_um), 4) if pd.notna(r.npact_best_potency_um) else None,
                "npact_active_10um": bool(r.npact_active_10um),
                "npact_potent_1um": bool(r.npact_potent_1um),
                "dpd_cancer_matches": dpd_recs[:3],
            }
        )

    # 1.3 Compound-Class Blind Spots across 11,704 Curated Siddha Compounds
    sid["compound_class"] = [
        classify_phytochemical_class(r.canonical_smiles, r.chemical_name, int(r.ring_count or 0), float(r.mw or 0.0), str(r.murcko_scaffold or ""))
        for r in sid.itertuples(index=False)
    ]

    # Global Siddha reference recall rates (ensemble >= 0.50)
    sid_np10_pot = sid[sid["npact_best_potency_um"].notna() & (sid["npact_best_potency_um"] <= 10.0)]
    sid_np1_pot = sid[sid["npact_best_potency_um"].notna() & (sid["npact_best_potency_um"] <= 1.0)]
    sid_np10_flag = sid[sid["npact_active_10um"].astype(bool)]
    global_rates = {
        "ensemble_50_on_measured_le_10um": round(float((sid_np10_pot["ensemble_prob_active"] >= 0.50).mean()), 4),
        "ensemble_50_on_measured_le_1um": round(float((sid_np1_pot["ensemble_prob_active"] >= 0.50).mean()), 4),
        "ensemble_50_on_npact_flag": round(float((sid_np10_flag["ensemble_prob_active"] >= 0.50).mean()), 4),
        "global_mean_ensemble_prob": round(float(sid["ensemble_prob_active"].mean()), 4),
    }

    class_rows: list[dict[str, Any]] = []
    for cls_name, grp in sid.groupby("compound_class"):
        np_meas = grp[grp["npact_id"].fillna("") != ""]
        g_np10 = grp[grp["npact_best_potency_um"].notna() & (grp["npact_best_potency_um"] <= 10.0)]
        g_np1 = grp[grp["npact_best_potency_um"].notna() & (grp["npact_best_potency_um"] <= 1.0)]
        g_flag = grp[grp["npact_active_10um"].astype(bool)]
        k10 = int((g_np10["ensemble_prob_active"] >= 0.50).sum())
        k1 = int((g_np1["ensemble_prob_active"] >= 0.50).sum())
        kf = int((g_flag["ensemble_prob_active"] >= 0.50).sum())
        r10, lo10, hi10 = wilson_ci(k10, int(len(g_np10)))
        r1, lo1, hi1 = wilson_ci(k1, int(len(g_np1)))
        rf_flag, lof, hif = wilson_ci(kf, int(len(g_flag)))
        in_ad_g = grp[grp["in_applicability_domain"].astype(bool)]
        class_rows.append(
            {
                "compound_class": str(cls_name),
                "n_compounds": int(len(grp)),
                "n_in_ad": int(len(in_ad_g)),
                "frac_in_ad": round(float(len(in_ad_g)) / max(1, len(grp)), 4),
                "mean_max_tanimoto": round(float(grp["max_tanimoto_ad"].mean()), 4),
                "mean_ensemble_prob": round(float(grp["ensemble_prob_active"].mean()), 4),
                "mean_gnn_prob": round(float(grp["gnn_prob_active"].mean()), 4),
                "mean_rf_prob": round(float(grp["rf_prob_active"].mean()), 4),
                "mean_hgb_prob": round(float(grp["hgb_prob_active"].mean()), 4),
                "frac_ensemble_ge_050": round(float((grp["ensemble_prob_active"] >= 0.50).mean()), 4),
                "n_npact_matched": int(len(np_meas)),
                "n_npact_le_10um_potency": int(len(g_np10)),
                "k_ens50_le_10um": k10,
                "recall_le_10um_potency": r10,
                "recall_le_10um_ci95": [lo10, hi10],
                "n_npact_le_1um": int(len(g_np1)),
                "k_ens50_le_1um": k1,
                "recall_le_1um": r1,
                "recall_le_1um_ci95": [lo1, hi1],
                "n_npact_flag": int(len(g_flag)),
                "k_ens50_flag": kf,
                "recall_flag": rf_flag,
                "below_global_le_10um_recall": bool(r10 is not None and r10 < global_rates["ensemble_50_on_measured_le_10um"]),
                "below_global_le_1um_recall": bool(r1 is not None and r1 < global_rates["ensemble_50_on_measured_le_1um"]),
                "below_global_flag_recall": bool(rf_flag is not None and rf_flag < global_rates["ensemble_50_on_npact_flag"]),
            }
        )
    class_rows.sort(key=lambda d: -d["n_compounds"])

    # Also top 20 Murcko scaffolds in Siddha
    sid["_scaf"] = sid["murcko_scaffold"].fillna("").replace("", "[ACYCLIC]")
    scaf_rows: list[dict[str, Any]] = []
    for sc, grp in sid.groupby("_scaf"):
        if len(grp) < 25:
            continue
        g_np10 = grp[grp["npact_best_potency_um"].notna() & (grp["npact_best_potency_um"] <= 10.0)]
        g_flag = grp[grp["npact_active_10um"].astype(bool)]
        r10, _, _ = wilson_ci(int((g_np10["ensemble_prob_active"] >= 0.50).sum()), int(len(g_np10)))
        rfl, _, _ = wilson_ci(int((g_flag["ensemble_prob_active"] >= 0.50).sum()), int(len(g_flag)))
        scaf_rows.append(
            {
                "murcko_scaffold": str(sc),
                "n_compounds": int(len(grp)),
                "mean_ensemble_prob": round(float(grp["ensemble_prob_active"].mean()), 4),
                "frac_ensemble_ge_050": round(float((grp["ensemble_prob_active"] >= 0.50).mean()), 4),
                "n_npact_le_10um": int(len(g_np10)),
                "recall_le_10um": r10,
                "n_npact_flag": int(len(g_flag)),
                "recall_flag": rfl,
                "below_global_le_10um_recall": bool(r10 is not None and r10 < global_rates["ensemble_50_on_measured_le_10um"]),
            }
        )
    scaf_rows.sort(key=lambda d: -d["n_compounds"])

    # Also NPACT official chemical classes among the 643 matched Siddha compounds
    npact_df = pd.read_parquet(PROCESSED_DIR / "npact_standardized.parquet")[["npact_id", "chemical_class"]].drop_duplicates("npact_id")
    sid_np_cls = sid[sid["npact_id"].fillna("") != ""].merge(npact_df, on="npact_id", how="left")
    npact_class_rows: list[dict[str, Any]] = []
    for ncls, grp in sid_np_cls.groupby("chemical_class"):
        g_np10 = grp[grp["npact_best_potency_um"].notna() & (grp["npact_best_potency_um"] <= 10.0)]
        g_np1 = grp[grp["npact_best_potency_um"].notna() & (grp["npact_best_potency_um"] <= 1.0)]
        r10, lo10, hi10 = wilson_ci(int((g_np10["ensemble_prob_active"] >= 0.50).sum()), int(len(g_np10)))
        r1, lo1, hi1 = wilson_ci(int((g_np1["ensemble_prob_active"] >= 0.50).sum()), int(len(g_np1)))
        npact_class_rows.append(
            {
                "npact_chemical_class": str(ncls),
                "n_matched": int(len(grp)),
                "mean_ensemble_prob": round(float(grp["ensemble_prob_active"].mean()), 4),
                "n_le_10um": int(len(g_np10)),
                "recall_le_10um": r10,
                "recall_le_10um_ci95": [lo10, hi10],
                "n_le_1um": int(len(g_np1)),
                "recall_le_1um": r1,
                "below_global_le_10um_recall": bool(r10 is not None and r10 < global_rates["ensemble_50_on_measured_le_10um"]),
            }
        )
    npact_class_rows.sort(key=lambda d: -d["n_matched"])

    # 1.4 AD vs Accuracy for Taxus wallichiana, Taxus baccata, Taxus union, Curcuma longa
    species_sets: dict[str, set[str]] = {}
    for sp in ("Taxus wallichiana", "Taxus baccata", "Curcuma longa"):
        m = plants["scientific_name"] == sp
        if m.any():
            pid = str(plants.loc[m, "plant_id"].iloc[0])
            species_sets[sp] = set(ppa.loc[ppa["Plant_identifier"] == pid, "IMPPAT_Phytochemical_identifier"].astype(str))
    species_sets["Taxus spp. (wallichiana U baccata)"] = species_sets.get("Taxus wallichiana", set()) | species_sets.get("Taxus baccata", set())

    ad_diagnostics: dict[str, Any] = {}
    for sp_label, cids_set in species_sets.items():
        sub_s = sid[sid["imppat_phy_id"].isin(cids_set)].copy()
        tcs = sub_s["max_tanimoto_ad"].to_numpy(dtype=float)
        bands: list[dict[str, Any]] = []
        for bname, lo_tc, hi_tc in [
            ("Out-of-AD (< 0.28)", 0.0, 0.28),
            ("AD Boundary (0.28 - 0.40)", 0.28, 0.40),
            ("High-Conf AD (0.40 - 0.70)", 0.40, 0.70),
            ("Close/Exact NCI-60 Match (>= 0.70)", 0.70, 1.01),
        ]:
            bsub = sub_s[(sub_s["max_tanimoto_ad"] >= lo_tc) & (sub_s["max_tanimoto_ad"] < hi_tc)]
            b_np10 = bsub[bsub["npact_best_potency_um"].notna() & (bsub["npact_best_potency_um"] <= 10.0)]
            r_b, _, _ = wilson_ci(int((b_np10["ensemble_prob_active"] >= 0.50).sum()), int(len(b_np10)))
            bands.append(
                {
                    "ad_band": bname,
                    "n_compounds": int(len(bsub)),
                    "n_pred_ge_050": int((bsub["ensemble_prob_active"] >= 0.50).sum()),
                    "mean_ensemble_prob": round(float(bsub["ensemble_prob_active"].mean()), 4) if len(bsub) else None,
                    "n_npact_le_10um": int(len(b_np10)),
                    "k_ens50_on_np10": int((b_np10["ensemble_prob_active"] >= 0.50).sum()),
                    "recall_on_np10": r_b,
                }
            )
        ad_diagnostics[sp_label] = {
            "n_compounds": int(len(sub_s)),
            "n_in_ad_ge_028": int((tcs >= 0.28).sum()),
            "pct_in_ad": round(100.0 * float((tcs >= 0.28).mean()), 2),
            "n_high_conf_ge_040": int((tcs >= 0.40).sum()),
            "pct_high_conf": round(100.0 * float((tcs >= 0.40).mean()), 2),
            "n_near_exact_ge_085": int((tcs >= 0.85).sum()),
            "tanimoto_similarity_stats": {
                "min": round(float(tcs.min()), 4),
                "q25": round(float(np.percentile(tcs, 25)), 4),
                "median": round(float(np.median(tcs)), 4),
                "mean": round(float(tcs.mean()), 4),
                "q75": round(float(np.percentile(tcs, 75)), 4),
                "max": round(float(tcs.max()), 4),
            },
            "tanimoto_distance_median": round(1.0 - float(np.median(tcs)), 4),
            "ad_band_breakdown": bands,
        }

    potency_bands_2_1, threshold_sweep_2_2, threshold_80pct_2_3 = _compute_potency_band_and_sweep(phy, sid)

    # Global In-AD vs Out-of-AD summary on calibrated accuracy vs NPACT known actives
    report = {
        "provenance": Provenance.COMPUTED.value,
        "summary_thresholds": thresholds,
        "known_active_recall_1_1": recall_summary,
        "paclitaxel_curcumin_1_2": pac_cur_records,
        "compound_class_blind_spots_1_3": {
            "global_siddha_rates": global_rates,
            "by_structural_class": class_rows,
            "classes_below_global_le_10um": [c["compound_class"] for c in class_rows if c["below_global_le_10um_recall"]],
            "classes_below_global_le_1um": [c["compound_class"] for c in class_rows if c["below_global_le_1um_recall"]],
            "by_top_murcko_scaffolds": scaf_rows[:20],
            "by_npact_chemical_class": npact_class_rows,
        },
        "taxus_curcuma_ad_vs_accuracy_1_4": ad_diagnostics,
        "recall_by_measured_potency_band_2_1": potency_bands_2_1,
        "threshold_sweep_npact_2_2": threshold_sweep_2_2,
        "threshold_80pct_recall_1um_2_3": threshold_80pct_2_3,
    }
    if write_json:
        out_path = REPORTS_DIR / "predictor_sensitivity_audit.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_predictor_sensitivity_audit(write_json=True)
    print(json.dumps(
        {
            "1_1_all_imppat": rep["known_active_recall_1_1"]["all_imppat_18314"]["criteria"],
            "1_1_siddha": rep["known_active_recall_1_1"]["curated_siddha_11704"]["criteria"],
            "1_2_pac_cur": [r for r in rep["paclitaxel_curcumin_1_2"] if r["chemical_name"] in {"Paclitaxel", "Curcumin", "Demethoxycurcumin", "Bisdemethoxycurcumin", "10-Deacetylbaccatin III", "Baccatin III"}],
            "1_3_classes": rep["compound_class_blind_spots_1_3"]["by_structural_class"],
            "1_3_npact_classes": rep["compound_class_blind_spots_1_3"]["by_npact_chemical_class"],
            "1_4_ad": rep["taxus_curcuma_ad_vs_accuracy_1_4"],
        },
        indent=2,
    ))
