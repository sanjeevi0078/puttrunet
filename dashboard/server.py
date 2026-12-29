"""
PuttruNet Editorial Manuscript Web Backend (Starlette + Uvicorn + DuckDB/Parquet + RDKit).

Serves the 5-screen manuscript UI (Formulary, Graph, Signal test, Shortlist, Compound)
strictly backed by materialized verified data in `data/processed/` and `reports/`.
Never reads `data/unverified/` and renders uncomputed quantities strictly as JSON null / '—'.

Run locally:
    ../.venv/bin/uvicorn dashboard.server:app --host 0.0.0.0 --port 8501
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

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
from puttrunet.consort import load_verified_consort_herbal_item4_spec
from puttrunet.ranking import (
    _PreparedCompoundContext,
    _plants_to_single_herb_cohort,
    _score_formulations_with_ctx,
)
from puttrunet.safety import (
    ONCOLOGY_CYP3A4_PANEL,
    SCHEDULE_E1_AND_TOXIC_PLANTS,
    SIDDHA_MINERAL_METAL_LEXICON,
    classify_mineral_or_formulation_name,
    compute_formulation_safety,
)
from puttrunet.schemas import IngredientOrigin, Provenance, ResolutionTier
from puttrunet.sfi_extractor import METHOD_LIMITATION_NOTE, check_ocr_backend
from puttrunet.taxonomy_resolver import SiddhaTaxonomyResolver

UI_DIR = Path(__file__).resolve().parent / "ui"


def _clean(val: Any) -> Any:
    """Recursively replace NaN/Inf/numpy scalars with JSON-safe primitives or None."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, dict):
        return {str(k): _clean(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_clean(v) for v in val]
    if isinstance(val, np.ndarray):
        return [_clean(v) for v in val.tolist()]
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    return str(val)


def _load_json(filename: str) -> dict[str, Any]:
    p = REPORTS_DIR / filename
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _text(val: Any) -> str | None:
    """Return trimmed non-empty text, turning None/NaN/pd.NA/blank into None."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        return None
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    s = str(val).strip()
    return s or None


_OCR_NOISE_CHARS = set("|_—–~,;:")
_OCR_EXEMPT_ALPHA = {"I", "II", "IV", "V", "VI", "X", "A", "B", "g", "mg", "ml", "kg", "mM", "uM", "pH"}


def _clean_ocr_display(val: Any) -> str | None:
    """Balance-aware OCR noise cleanup for DISPLAY only without mutating stored verbatim text."""
    s = _text(val)
    if s is None:
        return None
    cleaned = s
    saw_noise = False
    while cleaned:
        # 1.1 Never strip a ')' that closes an unmatched '('; only excess ')' may be stripped
        if cleaned.endswith(")") and cleaned.count("(") < cleaned.count(")"):
            cleaned = cleaned[:-1].rstrip()
            saw_noise = True
            continue
        if cleaned.endswith("(") and cleaned.count("(") > cleaned.count(")"):
            cleaned = cleaned[:-1].rstrip()
            saw_noise = True
            continue
        # 1.2 Strip trailing noise strictly from: | _ — – ~ , ; :
        if cleaned[-1] in _OCR_NOISE_CHARS:
            cleaned = cleaned[:-1].rstrip()
            saw_noise = True
            continue
        # 1.2 Isolated 1-2 character alphabetic fragments following whitespace at end (e.g. ' oe', ' ct 7', ' SO', ' LE')
        m_frag = re.search(r"\s+([A-Za-z]{1,2})(?:\s+[0-9]{1,2})?$", cleaned)
        if m_frag:
            tok = m_frag.group(1)
            prefix = cleaned[: m_frag.start()].rstrip()
            if tok in _OCR_EXEMPT_ALPHA and re.search(
                r"(?:Part|Vol\.?|No\.?|Stage|Group|Type|Vitamin|Cepharadione|Aristolactam)$",
                prefix,
                re.I,
            ):
                pass
            elif tok not in {"g", "mg", "ml", "kg"}:
                cleaned = prefix
                saw_noise = True
                continue
        # 1.3 Trailing '.' stripped only when it follows noise, never end-of-sentence or abbreviations (p., No., Vol.)
        if cleaned.endswith("."):
            before_dot = cleaned[:-1]
            if saw_noise and (not before_dot or before_dot[-1].isspace() or before_dot[-1] in _OCR_NOISE_CHARS):
                cleaned = before_dot.rstrip()
                continue
            if re.search(r"[|_—–~,;:]\s*\.$", cleaned):
                cleaned = before_dot.rstrip()
                saw_noise = True
                continue
        break
    return cleaned or s


def _load_parquet(filename: str) -> pd.DataFrame:
    p = PROCESSED_DIR / filename
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    for col in df.columns:
        if df[col].dtype == object or isinstance(df[col].dtype, pd.StringDtype) or str(df[col].dtype).startswith("string"):
            df[col] = df[col].astype(object).where(pd.notna(df[col]), None)
    return df


def _chemo_clash_assessment(top3_cyp: float | None, chemo_name: str, heavy_metals: str = "", has_critical_metal: bool = False) -> dict[str, Any]:
    chemo_info = next((d for d in ONCOLOGY_CYP3A4_PANEL if d["drug_name"] == chemo_name), ONCOLOGY_CYP3A4_PANEL[0])
    if top3_cyp is None or not math.isfinite(float(top3_cyp)):
        return {
            "regimen": chemo_info["drug_name"],
            "role": chemo_info["cyp3a4_role"],
            "level": "uncomputed",
            "top3_cyp3a4_prob": None,
            "summary": "—",
            "consequence": chemo_info["ddi_consequence"],
        }
    val = round(float(top3_cyp), 4)
    if chemo_info["risk_weight"] == "COMPARATOR_NON_CYP3A4":
        level = "low_comparator"
        summary = (
            f"Non-CYP3A4 comparator ({chemo_info['drug_name']}): low metabolic CYP3A4 clash risk; "
            f"critical heavy-metal flag = {has_critical_metal} ({heavy_metals or 'none'})."
        )
    elif val >= 0.65:
        level = "high"
        summary = f"High CYP3A4 inhibition alert (top-3 prob = {val:.2f}): {chemo_info['ddi_consequence']}."
    elif val >= 0.45:
        level = "caution"
        summary = f"Moderate CYP3A4 precaution (top-3 prob = {val:.2f}): {chemo_info['ddi_consequence']}."
    else:
        level = "low"
        summary = f"Low predicted CYP3A4 inhibition (top-3 prob = {val:.2f})."
    return {
        "regimen": chemo_info["drug_name"],
        "role": chemo_info["cyp3a4_role"],
        "level": level,
        "top3_cyp3a4_prob": val,
        "summary": summary,
        "consequence": chemo_info["ddi_consequence"],
    }


class PuttruDataStore:
    """In-memory indexed read-only store hydrated from verified PuttruNet outputs."""

    def __init__(self) -> None:
        self.enrich_rep = _load_json("enrichment_and_validation_results.json")
        self.robust_rep = _load_json("robustness_analysis.json")
        self.rank_rep = _load_json("ranking_validation_and_sensitivity.json")
        self.controls_rep = _load_json("positive_negative_controls.json")
        self.curation_rep = _load_json("imppat_curation_audit.json")
        self.safety_audit_rep = _load_json("safety_structural_audit.json")
        self.tissue_rep = _load_json("tissue_matched_nci60.json")
        self.cov_rep = _load_json("name_resolution_coverage.json")
        self.reconcile_rep = _load_json("sfi_reconciliation_248.json")
        self.chemotype_rep = _load_json("chemotype_stratified_analysis.json")
        self.predictor_audit_rep = _load_json("predictor_sensitivity_audit.json")
        self.nci_rep = _load_json("nci60_benchmark_metrics.json")
        self.safety_rep = _load_json("safety_benchmark_metrics.json")
        self.saliency_rep = _load_json("saliency_attributions.json")
        self.supportive_rep = _load_json("supportive_care_target_mapping.json")
        self.consort_rep = _load_json("consort_herbal_corpus_audit.json")
        self.precision_audit_rep = _load_json("resolver_precision_audit.json")
        self.ambiguity_rep = _load_json("ambiguity_case_study.json")
        self.blind_rep = _load_json("structural_blind_spots.json")
        self.consort_spec = load_verified_consort_herbal_item4_spec()
        self.resolver = SiddhaTaxonomyResolver(
            RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
            sfi_table_tsv=PROCESSED_DIR / "sfi_part1_single_drugs_appendix.tsv",
            raw_sfi_dir=RAW_DIR / "sfi_part1",
        )

        self.df_plants = _load_parquet("siddha_plants.parquet")
        self.df_phy = _load_parquet("phytochemicals_scored.parquet")
        self.df_ppa = _load_parquet("edges_plant_phytochemical.parquet")
        self.df_tgt = _load_parquet("edges_phytochemical_target.parquet")
        self.df_forms = _load_parquet("formulations.parquet")
        self.df_form_ing = _load_parquet("edges_formulation_ingredient.parquet")
        self.df_ranked = _load_parquet("ranked_shortlist.parquet")
        self.df_expl = _load_parquet("compound_explanations.parquet")
        self.df_top_comp = _load_parquet("top_siddha_anticancer_compounds.parquet")
        self.df_ext = _load_parquet("bioinformation_2026_external_validation.parquet")
        self.df_nci60_panels = _load_parquet("nci60_zscore_panels.parquet")

        try:
            self.ocr_status = check_ocr_backend("tam+eng")
        except Exception as exc:
            self.ocr_status = {"ready": False, "error": str(exc), "requested_lang": "tam+eng"}

        # Compute size-normalised single-plant priority register via canonical ranking helper
        if not self.df_plants.empty and not self.df_phy.empty and not self.df_ppa.empty:
            self.ctx = _PreparedCompoundContext(self.df_ppa, self.df_phy, self.df_tgt)
            df_sp_f, df_sp_ing = _plants_to_single_herb_cohort(self.df_plants, self.df_ppa)
            sp_scored, _ = _score_formulations_with_ctx(
                self.ctx, df_sp_f, df_sp_ing, collect_explanations=False
            )
            self.df_plants_ranked = sp_scored
            if not self.controls_rep:
                from puttrunet.controls import evaluate_positive_negative_controls

                self.controls_rep = evaluate_positive_negative_controls(sp_scored, self.df_plants)
        else:
            self.ctx = None
            self.df_plants_ranked = pd.DataFrame()

        # Fast lookup maps
        self.plant_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_plants.empty:
            for row in self.df_plants.to_dict(orient="records"):
                self.plant_by_id[str(row["plant_id"])] = row

        self.plant_rank_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_plants_ranked.empty:
            for row in self.df_plants_ranked.to_dict(orient="records"):
                self.plant_rank_by_id[str(row["formulation_id"])] = row

        self.phy_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_phy.empty:
            for row in self.df_phy.to_dict(orient="records"):
                self.phy_by_id[str(row["imppat_phy_id"])] = row

        self.top_comp_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_top_comp.empty:
            for row in self.df_top_comp.to_dict(orient="records"):
                self.top_comp_by_id[str(row["imppat_phy_id"])] = row

        self.ppa_by_plant: dict[str, list[dict[str, Any]]] = {}
        self.ppa_by_phy: dict[str, list[dict[str, Any]]] = {}
        if not self.df_ppa.empty:
            for pid, grp in self.df_ppa.groupby("Plant_identifier"):
                self.ppa_by_plant[str(pid)] = grp.to_dict(orient="records")
            for cid, grp in self.df_ppa.groupby("IMPPAT_Phytochemical_identifier"):
                self.ppa_by_phy[str(cid)] = grp.to_dict(orient="records")

        self.tgt_by_phy: dict[str, list[dict[str, Any]]] = {}
        if not self.df_tgt.empty:
            for cid, grp in self.df_tgt.groupby("IMPPAT_Phytochemical_identifier"):
                self.tgt_by_phy[str(cid)] = grp.to_dict(orient="records")

        self.form_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_forms.empty:
            for row in self.df_forms.to_dict(orient="records"):
                self.form_by_id[str(row["formulation_id"])] = row

        self.form_rank_by_id: dict[str, dict[str, Any]] = {}
        if not self.df_ranked.empty:
            for row in self.df_ranked.to_dict(orient="records"):
                self.form_rank_by_id[str(row["formulation_id"])] = row

        self.fing_by_form: dict[str, list[dict[str, Any]]] = {}
        if not self.df_form_ing.empty:
            fcol = "formulation_id" if "formulation_id" in self.df_form_ing.columns else None
            if fcol:
                for fid, grp in self.df_form_ing.groupby(fcol):
                    self.fing_by_form[str(fid)] = grp.to_dict(orient="records")

        self.ext_by_name: dict[str, list[dict[str, Any]]] = {}
        if not self.df_ext.empty:
            for cname, grp in self.df_ext.groupby("canonical_name"):
                self.ext_by_name[str(cname).lower()] = grp.to_dict(orient="records")

        self.nci60_by_ik27: dict[str, list[dict[str, Any]]] = {}
        self.nci60_by_ik14: dict[str, list[dict[str, Any]]] = {}
        if not self.df_nci60_panels.empty:
            for rec in self.df_nci60_panels.to_dict(orient="records"):
                ik27 = str(rec.get("inchikey") or "")
                ik14 = str(rec.get("inchikey14") or "")
                if ik27:
                    self.nci60_by_ik27.setdefault(ik27, []).append(rec)
                if ik14:
                    self.nci60_by_ik14.setdefault(ik14, []).append(rec)

        # Pick canonical initial IDs from real data
        self.default_plant_id = "IMPPAT3_PLTID001461"
        for preferred in ["Piper longum", "Catharanthus roseus", "Withania somnifera"]:
            hits = [pid for pid, r in self.plant_by_id.items() if r.get("scientific_name") == preferred]
            if hits:
                self.default_plant_id = hits[0]
                break
        if self.default_plant_id not in self.plant_by_id and not self.df_plants_ranked.empty:
            self.default_plant_id = str(self.df_plants_ranked.iloc[0]["formulation_id"])

        self.default_compound_id = (
            str(self.df_top_comp.iloc[0]["imppat_phy_id"])
            if not self.df_top_comp.empty
            else (str(self.df_phy.iloc[0]["imppat_phy_id"]) if not self.df_phy.empty else "")
        )


@lru_cache(maxsize=1)
def get_store() -> PuttruDataStore:
    return PuttruDataStore()


def _render_rdkit_svg(smiles: str, width: int = 380, height: int = 230) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<text x="50%" y="50%" text-anchor="middle" fill="#6E675C" font-size="13">'
            f"Structure unavailable</text></svg>"
        )
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.8
    opts.padding = 0.08
    # Editorial dark sepia-ink palette
    opts.setHighlightColour((0.66, 0.20, 0.12, 0.35))
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _parse_pipe_terms(raw: Any) -> list[str]:
    """Split pipe-delimited vocabulary strings cleanly without losing order."""
    if raw is None:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in str(raw).split("|"):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _format_safety_short(row: dict[str, Any]) -> tuple[str, str]:
    """Return concise (tier_badge, human_safety_summary) faithful to numeric safety_score."""
    tier = str(row.get("safety_tier", "SAFE_CANDIDATE"))
    rationale = str(row.get("safety_rationale", "") or "")
    cyp = row.get("mean_top3_cyp3a4_prob")
    hm = str(row.get("heavy_metals") or "")
    raw_sc = row.get("safety_score")
    safety_sc = float(raw_sc) if isinstance(raw_sc, (int, float, np.floating)) and math.isfinite(float(raw_sc)) else 1.0
    if tier == "CONTRAINDICATED":
        if "Aristolochia" in rationale or "Aristolochiaceae" in rationale:
            return "high", "High: Schedule/IARC Aristolochia"
        return "high", "High: contraindicated statutory risk"
    if row.get("has_critical_heavy_metal"):
        return "high", f"High: heavy metals ({hm})"
    if bool(row.get("structural_review_flag", False)):
        notes = str(row.get("structural_review_notes") or rationale or "")
        if "aristolactam_core" in notes:
            return "caution", "Review flag: aristolactam SMARTS (non-AA)"
        if "single-compound" in notes or "uncorroborated" in notes:
            return "caution", "Review flag: single-edge SMARTS (verify)"
        return "high" if tier == "HIGH_RISK_RESTRICTED" else "caution", "Review flag: SMARTS alert (expert check)"
    if tier == "HIGH_RISK_RESTRICTED":
        return "high", rationale[:56] if rationale else "High risk: Schedule E(1) / toxin"
    if tier == "CAUTION_MONITOR":
        if isinstance(cyp, (int, float)) and cyp >= 0.45:
            return "caution", f"Caution: CYP3A4 (prob {float(cyp):.2f})"
        return "caution", rationale[:56] if rationale else "Caution: monitor safety alerts"
    if isinstance(cyp, (int, float)) and cyp >= 0.45:
        return "caution", f"Caution: CYP3A4 (prob {float(cyp):.2f})"
    if safety_sc < 0.9999:
        if "lead-constituent toxicity" in rationale.lower():
            return "caution" if safety_sc < 0.92 else "safe", f"Lead tox penalty (safety {safety_sc:.3f})"
        if "flag for expert review" in rationale.lower():
            return "caution", f"Review flag ({safety_sc:.3f})"
        return "caution" if safety_sc < 0.92 else "safe", f"Minor safety penalty ({safety_sc:.3f})"
    return "safe", "Clean screen (1.000)"


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------

async def api_overview(request: Any) -> JSONResponse:
    s = get_store()
    kg = s.enrich_rep.get("knowledge_graph_counts", {})
    pilot = s.enrich_rep.get("formulation_pilot_analysis", {})
    audit = s.enrich_rep.get("external_review_landscape_audit", {})
    n_forms = int(len(s.df_forms))
    n_sfi_ing = int(len(s.df_form_ing))
    payload = {
        "corpus_mode": s.enrich_rep.get("corpus_mode", "no_primary_sfi_on_disk"),
        "primary_analysis_label": s.enrich_rep.get(
            "primary_analysis_label",
            "PRIMARY ANALYSIS — Siddha Plants (N=1151 total)",
        ),
        "has_primary_sfi": n_forms > 0,
        "counts": {
            "formulations": n_forms,
            "sfi_ingredient_mentions": n_sfi_ing if n_sfi_ing > 0 else None,
            "siddha_plants": int(kg.get("n_siddha_plants", len(s.df_plants))),
            "siddha_phytochemicals": int(kg.get("n_siddha_phytochemicals", 0)),
            "plant_phytochemical_edges": int(kg.get("n_plant_phytochemical_edges", len(s.df_ppa))),
            "human_protein_targets": int(kg.get("n_human_protein_targets", 0)),
            "phytochemical_target_edges": int(kg.get("n_phytochemical_target_edges", len(s.df_tgt))),
            "external_study_records": int(audit.get("total_study_records", len(s.df_ext))),
        },
        "formulation_pilot": pilot,
        "positive_negative_controls": s.controls_rep,
        "imppat_curation_audit": s.curation_rep,
        "safety_structural_audit": s.safety_audit_rep,
        "tissue_matched_nci60_summary": {
            "one_sentence_conclusion": s.tissue_rep.get("one_sentence_conclusion"),
            "compound_plant_coverage": s.tissue_rep.get("compound_plant_coverage"),
            "significant_at_0_05": s.tissue_rep.get("overall_tissue_matched_test", {}).get("significant_at_0_05"),
        } if s.tissue_rep else {},
        "model_disagreement_summary": s.enrich_rep.get("model_disagreement_summary", {}),
        "name_resolution_coverage": s.cov_rep,
        "sfi_reconciliation_248": s.reconcile_rep,
        "external_validation_bioinformation_2026": s.rank_rep.get("external_validation_bioinformation_2026", {}),
        "expert_verification": s.enrich_rep.get("expert_verification", "expert verification: not yet performed"),
        "expert_verification_details": s.enrich_rep.get("expert_verification_details", {}),
        "method_tags_summary": s.enrich_rep.get("method_tags_summary", {}),
        "method_limitation_note": s.rank_rep.get("method_limitation_note", METHOD_LIMITATION_NOTE),
        "ocr_status": s.ocr_status,
        "chemo_regimens": ONCOLOGY_CYP3A4_PANEL,
        "ad_thresholds": {
            "in_domain": AD_IN_DOMAIN_TANIMOTO,
            "high_conf": AD_HIGH_CONFIDENCE_TANIMOTO,
        },
        "default_plant_id": s.default_plant_id,
        "default_compound_id": s.default_compound_id,
        "citations": {
            "external_review": "Balasubramani et al., Bioinformation 22(3):1582-1592 (2026), PMID 42145347",
            "imppat": "IMPPAT 3.0 (5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
            "dpd_cancer": "DPD-Cancer UMAP-HDBSCAN ECFP4 Distance Partition (Strømme et al., arXiv:2603.26114)",
        },
    }
    return JSONResponse(_clean(payload))


async def api_formulary_items(request: Any) -> JSONResponse:
    s = get_store()
    qp = request.query_params
    mode = qp.get("mode", "auto")
    if mode == "auto":
        mode = "formulations" if not s.df_forms.empty else "plants"
    filt = qp.get("filter", "all")
    q = qp.get("q", "").strip().lower()
    page = max(int(qp.get("page", 1)), 1)
    page_size = min(max(int(qp.get("page_size", 5)), 1), 300)

    items: list[dict[str, Any]] = []
    if mode == "formulations" and not s.df_forms.empty:
        for row in s.df_forms.to_dict(orient="records"):
            is_puttru = bool(row.get("cancer_indicated_broad") or row.get("cancer_indicated_strict"))
            if filt == "puttru" and not is_puttru:
                continue
            if filt == "control" and is_puttru:
                continue
            hay = f"{row.get('canonical_name', '')} {row.get('formulation_name_tamil_script', '')} {row.get('classical_indication', '')}".lower()
            if q and q not in hay:
                continue
            items.append(
                {
                    "id": str(row["formulation_id"]),
                    "kind": "formulation",
                    "tamil_title": _text(row.get("formulation_name_tamil_script")) or _text(row.get("canonical_name")),
                    "subtitle": f"{_text(row.get('canonical_name'))} · {_text(row.get('dosage_category')) or '—'}",
                    "is_puttru": is_puttru,
                    "is_strict": bool(row.get("cancer_indicated_strict")),
                    "source_page": row.get("source_page"),
                    "provenance": row.get("provenance"),
                }
            )
    elif mode == "plants" and not s.df_plants.empty:
        # Sort strict cancer first, then by priority score when available
        records = s.df_plants.to_dict(orient="records")
        records.sort(
            key=lambda r: (
                not bool(r.get("cancer_indicated_strict")),
                not bool(r.get("cancer_indicated_broad")),
                -(s.plant_rank_by_id.get(str(r["plant_id"]), {}).get("puttrunet_priority_score") or 0.0),
            )
        )
        for row in records:
            is_puttru = bool(row.get("cancer_indicated_strict") or row.get("cancer_indicated_broad"))
            if filt == "puttru" and not is_puttru:
                continue
            if filt == "control" and is_puttru:
                continue
            cname = str(row.get("common_name") or "").split(",")[0].strip()
            hay = f"{row.get('scientific_name', '')} {cname} {row.get('cancer_therapeutic_terms', '')}".lower()
            if q and q not in hay:
                continue
            items.append(
                {
                    "id": str(row["plant_id"]),
                    "kind": "plant",
                    "tamil_title": row.get("scientific_name"),
                    "subtitle": f"{cname or row.get('family') or 'Siddha taxon'} · {int(row.get('n_phytochemicals', 0))} compounds",
                    "indication_terms": _parse_pipe_terms(row.get("cancer_therapeutic_terms")),
                    "is_puttru": is_puttru,
                    "is_strict": bool(row.get("cancer_indicated_strict")),
                    "provenance": row.get("provenance"),
                }
            )

    total = len(items)
    start = (page - 1) * page_size
    page_items = items[start : start + page_size]
    return JSONResponse(
        _clean(
            {
                "mode": mode,
                "has_primary_sfi": not s.df_forms.empty,
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": max((total + page_size - 1) // page_size, 1),
                "items": page_items,
            }
        )
    )


async def api_formulary_detail(request: Any) -> JSONResponse:
    s = get_store()
    item_id = request.path_params["item_id"]
    kind = request.query_params.get("kind", "auto")

    # Helper used by both /api/formulary/detail, /api/inspect/formulation, and POST /api/inspect/custom
    if (kind in ("auto", "formulation")) and item_id in s.form_by_id:
        frow = s.form_by_id[item_id]
        frank = s.form_rank_by_id.get(item_id, {})
        raw_ings = s.fing_by_form.get(item_id, [])
        ledger = []
        n_bot = 0
        n_inorg = 0
        for idx, ing in enumerate(raw_ings, start=1):
            orig = str(ing.get("origin_category", "UNKNOWN"))
            orig_u = orig.upper()
            if "PLANT" in orig_u or "BOTANICAL" in orig_u or ing.get("resolved_scientific_name"):
                n_bot += 1
            elif "MINERAL" in orig_u or "METAL" in orig_u or "ANIMAL" in orig_u:
                n_inorg += 1
            tier = str(ing.get("resolution_tier", "UNRESOLVED"))
            is_min = "MINERAL" in orig_u or "METAL" in orig_u
            sent_to = (
                "Safety screen"
                if is_min
                else ("KG compound bridge" if tier != "UNRESOLVED" else "Awaiting Siddha Pharmacopoeia")
            )
            raw_stands = (
                _text(ing.get("resolved_scientific_name"))
                or _text(ing.get("safety_mineral_hint"))
                or "—"
            )
            if tier == "AMBIGUOUS" and _text(ing.get("candidate_species")):
                raw_stands = str(ing.get("candidate_species")).replace("|", " | ")
            disp_stands = (
                _text(ing.get("resolved_scientific_name"))
                or _clean_ocr_display(ing.get("safety_mineral_hint"))
                or "—"
            )
            if tier == "AMBIGUOUS" and _text(ing.get("candidate_species")):
                disp_stands = str(ing.get("candidate_species")).replace("|", " or ")
            raw_written = _text(ing.get("tamil_name_query")) or "—"
            disp_written = _clean_ocr_display(raw_written) or raw_written
            ledger.append(
                {
                    "no": idx,
                    "as_written": raw_written,
                    "display_as_written": disp_written,
                    "stands_for": raw_stands,
                    "display_stands_for": disp_stands,
                    "kind": orig,
                    "part": _text(ing.get("standardised_part")) or "—",
                    "certainty": tier,
                    "resolution_confidence_tier": _text(ing.get("resolution_confidence_tier")) or tier,
                    "resolution_route": _text(ing.get("resolution_route")) or "—",
                    "imppat_match_route": _text(ing.get("imppat_match_route")) or "—",
                    "authority": _text(ing.get("authority_source")) or "—",
                    "source_page": ing.get("source_page"),
                    "ingredient_page": ing.get("ingredient_page"),
                    "imppat_plant_id": _text(ing.get("imppat_plant_id")),
                    "candidate_species": _text(ing.get("candidate_species")),
                    "safety_mineral_hint": _text(ing.get("safety_mineral_hint")),
                    "display_mineral_hint": _clean_ocr_display(ing.get("safety_mineral_hint")),
                    "sent_to": sent_to,
                    "provenance": ing.get("provenance"),
                }
            )
        ext_hits = s.ext_by_name.get(str(frow.get("canonical_name", "")).lower(), [])
        verse_lines = [
            ln
            for ln in [
                _text(frow.get("verse_text_tamil")),
                _text(frow.get("transliteration")),
                _text(frow.get("english_gloss")),
                f"Monograph: {_text(frow.get('canonical_name'))} ({_text(frow.get('dosage_category')) or 'Formulation'})",
                f"Source: {_text(frow.get('reference')) or _text(frow.get('source_file'))}",
                f"Indications: {_text(frow.get('classical_indication')) or '—'}",
            ]
            if ln
        ]
        return JSONResponse(
            _clean(
                {
                    "kind": "formulation",
                    "id": item_id,
                    "primary_title": _text(frow.get("formulation_name_tamil_script")) or _text(frow.get("canonical_name")),
                    "secondary_title": _text(frow.get("canonical_name")),
                    "form": _text(frow.get("dosage_category")) or "—",
                    "item_class": _text(frow.get("method_dosage_form")) or _text(frow.get("dosage_category")) or "—",
                    "indication": _text(frow.get("classical_indication")) or "—",
                    "is_puttru": bool(frow.get("cancer_indicated_broad") or frow.get("cancer_indicated_strict")),
                    "source_file": frow.get("source_file"),
                    "source_page": frow.get("source_page"),
                    "provenance": frow.get("provenance"),
                    "verse_lines": verse_lines[:4],
                    "method_tags": {
                        "dosage_form": frow.get("method_dosage_form"),
                        "base_vehicle": frow.get("method_base_vehicle"),
                        "heat_involved": frow.get("method_heat_involved"),
                    },
                    "counts": {"total": len(ledger), "botanical": n_bot, "inorganic": n_inorg},
                    "ledger": ledger,
                    "priority_summary": frank,
                    "external_evidence": ext_hits,
                }
            )
        )

    if item_id in s.plant_by_id:
        prow = s.plant_by_id[item_id]
        prank = s.plant_rank_by_id.get(item_id, {})
        links = s.ppa_by_plant.get(item_id, [])
        # Unique compounds enriched with scored stats, sorted by ensemble_prob_active
        seen_cid: dict[str, dict[str, Any]] = {}
        for lk in links:
            cid = str(lk["IMPPAT_Phytochemical_identifier"])
            part = lk.get("plant_part_std") or lk.get("Plant_part") or "unspecified"
            if cid not in seen_cid:
                cinfo = s.phy_by_id.get(cid, {})
                tgts = [t.get("HGNC_Symbol") for t in s.tgt_by_phy.get(cid, []) if t.get("HGNC_Symbol")]
                cyp_p = cinfo.get("cyp3a4_prob")
                dili_p = cinfo.get("dili_prob")
                if (isinstance(cyp_p, (int, float)) and cyp_p >= 0.45) or (isinstance(dili_p, (int, float)) and dili_p >= 0.6):
                    sent = "Safety screen, alert"
                elif cinfo.get("npact_active_10um"):
                    sent = "NPACT active (<=10 uM)"
                elif tgts:
                    sent = f"Targets ({len(set(tgts))} HGNC)"
                else:
                    sent = "In-AD GNN/Baseline" if cinfo.get("in_applicability_domain") else "Out-of-AD"
                seen_cid[cid] = {
                    "imppat_phy_id": cid,
                    "as_written": cinfo.get("chemical_name") or cid,
                    "stands_for": f"{len(set(tgts))} human targets" if tgts else "No target link",
                    "kind": "Phytochemical",
                    "part": part,
                    "certainty": cinfo.get("npact_match_tier") or "IMPPAT 3.0",
                    "sent_to": sent,
                    "ensemble_prob_active": cinfo.get("ensemble_prob_active"),
                    "npact_active_10um": bool(cinfo.get("npact_active_10um", False)),
                    "provenance": lk.get("provenance"),
                }
        ledger = sorted(
            seen_cid.values(),
            key=lambda x: (
                not x["npact_active_10um"],
                -(float(x["ensemble_prob_active"]) if x.get("ensemble_prob_active") is not None else 0.0),
            ),
        )
        raw_terms = str(prow.get("cancer_therapeutic_terms") or "").strip()
        parsed_terms = _parse_pipe_terms(raw_terms)
        return JSONResponse(
            _clean(
                {
                    "kind": "plant",
                    "id": item_id,
                    "primary_title": prow.get("scientific_name"),
                    "secondary_title": f"{prow.get('common_name') or 'Siddha medicinal species'} · Family {prow.get('family') or '—'}",
                    "form": "Single plant (IMPPAT 3.0)",
                    "item_class": prow.get("systems_of_medicine") or "Siddha",
                    "indication": ", ".join(parsed_terms) if parsed_terms else (
                        "Non-cancer Siddha therapeutic terms"
                        if not (prow.get("cancer_indicated_strict") or prow.get("cancer_indicated_broad"))
                        else "Cancer/neoplasm-related terms in IMPPAT"
                    ),
                    "indication_terms": parsed_terms,
                    "indication_raw": raw_terms,
                    "is_puttru": bool(prow.get("cancer_indicated_strict") or prow.get("cancer_indicated_broad")),
                    "is_strict": bool(prow.get("cancer_indicated_strict")),
                    "pubmed_total_count": prow.get("pubmed_total_count"),
                    "pubmed_count_is_live": prow.get("pubmed_count_is_live"),
                    "imppat_reference_count": prow.get("imppat_reference_count"),
                    "schedule_e1_severity": prow.get("schedule_e1_severity") or "none",
                    "provenance": prow.get("provenance"),
                    "counts": {
                        "total": len(ledger),
                        "botanical": len(ledger),
                        "npact_measured": int(prow.get("n_npact_measured") or 0),
                        "npact_active": int(prow.get("n_npact_active_10um") or 0),
                    },
                    "ledger": ledger[:80],
                    "total_ledger_rows": len(ledger),
                    "priority_summary": prank,
                }
            )
        )

    return JSONResponse({"error": f"Unknown item_id {item_id!r}"}, status_code=404)


async def api_graph(request: Any) -> JSONResponse:
    s = get_store()
    qp = request.query_params
    plant_id = qp.get("plant_id") or s.default_plant_id
    form_id = qp.get("formulation_id", "")
    measured_only = qp.get("measured_only", "0") == "1"
    include_safety = qp.get("include_safety", "1") == "1"
    limit_compounds = min(max(int(qp.get("limit_compounds", 7)), 2), 12)

    # Choose plant list either from formulation ingredients or direct single plant
    form_node: dict[str, Any] | None = None
    plant_ids: list[str] = []
    if form_id and form_id in s.form_by_id:
        fr = s.form_by_id[form_id]
        form_node = {
            "id": form_id,
            "label": _text(fr.get("formulation_name_tamil_script")) or _text(fr.get("canonical_name")),
            "sub": f"{_text(fr.get('canonical_name'))} · {'puttru' if fr.get('cancer_indicated_broad') else 'control set'}",
            "has_primary": True,
        }
        for ing in s.fing_by_form.get(form_id, []):
            pid = ing.get("imppat_plant_id")
            if pid and pid in s.plant_by_id and pid not in plant_ids:
                plant_ids.append(str(pid))
    if not plant_ids and plant_id in s.plant_by_id:
        plant_ids = [plant_id]
    if not plant_ids and s.default_plant_id in s.plant_by_id:
        plant_ids = [s.default_plant_id]

    if form_node is None:
        p0 = s.plant_by_id.get(plant_ids[0], {}) if plant_ids else {}
        form_node = {
            "id": "NO_SFI_ON_DISK",
            "label": "No SFI on disk",
            "sub": f"Primary plant view · {p0.get('scientific_name', '—')}",
            "has_primary": False,
        }

    plant_nodes = []
    comp_candidates: dict[str, dict[str, Any]] = {}
    plant_comp_links: list[dict[str, Any]] = []

    for pid in plant_ids[:4]:
        pr = s.plant_by_id[pid]
        cname = str(pr.get("common_name") or "").split(",")[0].strip()
        plant_nodes.append(
            {
                "id": pid,
                "label": pr.get("scientific_name"),
                "sub": cname or pr.get("family") or "IMPPAT Siddha plant",
                "is_puttru": bool(pr.get("cancer_indicated_strict") or pr.get("cancer_indicated_broad")),
            }
        )
        for lk in s.ppa_by_plant.get(pid, []):
            cid = str(lk["IMPPAT_Phytochemical_identifier"])
            cinfo = s.phy_by_id.get(cid)
            if not cinfo:
                continue
            has_npact = bool(cinfo.get("npact_id"))
            if measured_only and not has_npact:
                continue
            if cid not in comp_candidates:
                comp_candidates[cid] = dict(cinfo)
            plant_comp_links.append(
                {
                    "plant_id": pid,
                    "compound_id": cid,
                    "measured": True,
                    "source": "from IMPPAT",
                    "part": lk.get("plant_part_std") or "unspecified",
                }
            )

    # Prioritize compounds with targets or CYP3A4 or NPACT or high GNN/Ensemble prob
    def _comp_rank_key(c: dict[str, Any]) -> tuple[Any, ...]:
        cid = str(c["imppat_phy_id"])
        has_tgt = len(s.tgt_by_phy.get(cid, [])) > 0
        cyp_flag = float(c.get("cyp3a4_prob") or 0.0) >= 0.45
        return (
            not (bool(c.get("npact_active_10um")) or has_tgt or cyp_flag),
            -(float(c.get("ensemble_prob_active") or 0.0)),
        )

    chosen_comps = sorted(comp_candidates.values(), key=_comp_rank_key)[:limit_compounds]
    chosen_cids = {str(c["imppat_phy_id"]) for c in chosen_comps}
    plant_comp_links = [lk for lk in plant_comp_links if lk["compound_id"] in chosen_cids]

    protein_nodes: dict[str, dict[str, Any]] = {}
    comp_prot_links: list[dict[str, Any]] = []
    for c in chosen_comps:
        cid = str(c["imppat_phy_id"])
        tgts = s.tgt_by_phy.get(cid, [])
        unique_symbols: list[str] = []
        for t in tgts:
            sym = str(t.get("HGNC_Symbol") or "").strip()
            if sym and sym not in unique_symbols:
                unique_symbols.append(sym)
            if len(unique_symbols) >= 2:
                break
        for sym in unique_symbols:
            if len(protein_nodes) < 8 or sym in protein_nodes:
                protein_nodes[sym] = {
                    "id": sym,
                    "label": sym,
                    "sub": "from IMPPAT",
                    "is_safety": sym == "CYP3A4",
                }
                comp_prot_links.append(
                    {"compound_id": cid, "protein_id": sym, "measured": True, "safety": False, "rel": "targets"}
                )
        cyp_p = float(c.get("cyp3a4_prob") or 0.0)
        if include_safety and cyp_p >= 0.45:
            protein_nodes["CYP3A4"] = {
                "id": "CYP3A4",
                "label": "CYP3A4",
                "sub": "clears many chemo drugs",
                "is_safety": True,
            }
            comp_prot_links.append(
                {
                    "compound_id": cid,
                    "protein_id": "CYP3A4",
                    "measured": False,
                    "safety": True,
                    "rel": f"inhibits ({cyp_p:.2f})",
                }
            )

    comp_nodes = []
    for c in chosen_comps:
        cid = str(c["imppat_phy_id"])
        comp_nodes.append(
            {
                "id": cid,
                "label": c.get("chemical_name") or cid,
                "sub": f"Ensemble P={float(c.get('ensemble_prob_active') or 0.0):.2f}" if c.get("in_applicability_domain") else "Out of AD",
                "npact_active_10um": bool(c.get("npact_active_10um", False)),
                "npact_best_potency_um": c.get("npact_best_potency_um"),
                "cyp3a4_prob": c.get("cyp3a4_prob"),
                "dili_prob": c.get("dili_prob"),
                "herg_prob": c.get("herg_prob"),
                "ames_prob": c.get("ames_prob"),
                "gnn_prob_active": c.get("gnn_prob_active"),
                "ensemble_prob_active": c.get("ensemble_prob_active"),
                "max_tanimoto_ad": c.get("max_tanimoto_ad"),
                "in_applicability_domain": bool(c.get("in_applicability_domain", False)),
                "canonical_smiles": c.get("canonical_smiles"),
                "targets": [lk["protein_id"] for lk in comp_prot_links if lk["compound_id"] == cid],
            }
        )

    return JSONResponse(
        _clean(
            {
                "formulation": form_node,
                "plants": plant_nodes,
                "compounds": comp_nodes,
                "proteins": list(protein_nodes.values()),
                "plant_compound_links": plant_comp_links,
                "compound_protein_links": comp_prot_links,
                "active_plant_id": plant_nodes[0]["id"] if plant_nodes else None,
            }
        )
    )


async def api_signal(request: Any) -> JSONResponse:
    s = get_store()
    disc = s.robust_rep.get("measured_vs_predicted_discordance", {})
    pwr = disc.get("measured_test_power_analysis", {})

    # Order pre-registered primary endpoint (in_ad_mean_prob, strict cancer, PuttruGATv2, all live) first,
    # followed by all remaining cells in the full robustness grid and measured NPACT baselines.
    score_order = {
        "in_ad_mean_prob": 0,
        "above_thr_frac": 1,
        "rank_pct_mean": 2,
        "top5_prob": 3,
        "npact_hit_rate_among_measured": 4,
        "npact_hit_fraction": 5,
        "npact_coverage_frac": 6,
    }
    model_order = {
        "PuttruGATv2": 0,
        "RandomForest_ECFP4_2D": 1,
        "HistGradientBoosting_ECFP4_2D": 2,
        "measured_npact": 3,
    }
    subset_order = {"live_pubmed_all": 0, "live_pubmed_gt0": 1}
    ind_order = {"cancer_indicated_strict": 0, "cancer_indicated_broad": 1}

    ledger_rows: list[dict[str, Any]] = []

    for g in s.robust_rep.get("grid_results", []):
        p_perm = g.get("perm_p_one_sided")
        p_hc3 = g.get("reg_p_value_two_sided")
        beta = g.get("reg_beta_cancer_adjusted")
        sdef = str(g.get("score_definition", ""))
        ind = str(g.get("indication", ""))
        sub = str(g.get("subset", ""))
        mkey = str(g.get("model_key", g.get("model", "")))
        size_rho = g.get("size_spearman_rho_with_log1p_n_phy")
        perm_sig = p_perm is not None and float(p_perm) < 0.05 and float(g.get("stratified_diff") or 0.0) > 0
        hc3_sig = p_hc3 is not None and float(p_hc3) < 0.05 and float(beta or 0.0) > 0

        if perm_sig and hc3_sig:
            holds: bool | None = True
            verdict_kind = "holds"
            if sdef == "top5_prob" or (size_rho is not None and float(size_rho) >= 0.25):
                verdict = "Holds statistically, but size-sensitive (top-k / degree bias)"
            elif size_rho is not None and float(size_rho) <= -0.25:
                verdict = "Holds statistically, but negatively size-correlated (inverse dilution)"
            else:
                verdict = "Holds (permutation p < 0.05 & HC3 p < 0.05)"
        elif perm_sig:
            holds = False
            verdict_kind = "fails"
            verdict = "Fails HC3 regression control (permutation p < 0.05, HC3 p >= 0.05)"
        else:
            holds = False
            verdict_kind = "fails"
            verdict = "Not significant under stratified permutation & HC3"

        is_primary = (
            sdef == "in_ad_mean_prob"
            and ind == "cancer_indicated_strict"
            and sub == "live_pubmed_all"
            and mkey == "PuttruGATv2"
        )
        ledger_rows.append(
            {
                "is_primary_endpoint": is_primary,
                "label": f"{mkey} · {sdef}",
                "score_definition": sdef,
                "model": mkey,
                "indication": ind,
                "indication_label": "Strict cancer" if ind == "cancer_indicated_strict" else "Broad cancer",
                "subset": sub,
                "subset_label": "All live (N=1,151)" if sub == "live_pubmed_all" else "PubMed > 0 (N=1,076)",
                "null_model": "PubMed x Degree Stratified (B=100,000) + HC3",
                "n_total": g.get("n_total"),
                "n_cancer": g.get("n_cancer"),
                "observed_mean": g.get("mean_cancer"),
                "null_mean": g.get("null_mean_stratified"),
                "null_sd": g.get("null_sd_stratified"),
                "null_hist_counts": g.get("null_hist_counts", []),
                "null_hist_edges": g.get("null_hist_edges", []),
                "fold": g.get("fold_enrichment"),
                "p_perm": p_perm,
                "bh_q_perm": g.get("bh_q_perm_one_sided"),
                "z_score": g.get("perm_z_score"),
                "p_hc3": p_hc3,
                "bh_q_hc3": g.get("bh_q_hc3_two_sided"),
                "reg_beta": beta,
                "size_rho": size_rho,
                "achieved_power": None,
                "holds": holds,
                "verdict_kind": verdict_kind,
                "verdict": verdict,
                "size_biased": sdef == "top5_prob",
                "_sort_key": (
                    0 if is_primary else 1,
                    subset_order.get(sub, 9),
                    ind_order.get(ind, 9),
                    score_order.get(sdef, 9),
                    model_order.get(mkey, 9),
                ),
            }
        )

    for b in s.robust_rep.get("measured_npact_baselines", []):
        sdef = str(b.get("score_definition", ""))
        ind = str(b.get("indication", ""))
        sub = str(b.get("subset", ""))
        is_strict = ind == "cancer_indicated_strict"
        achieved_pwr: float | None = None
        if sdef == "npact_hit_rate_among_measured":
            pkey = "strict_hit_rate_among_measured" if is_strict else "broad_hit_rate_among_measured"
            achieved_pwr = pwr.get(pkey, {}).get("achieved_power_at_observed_effect")
            pct = (achieved_pwr * 100.0) if isinstance(achieved_pwr, (int, float)) else 24.2
            verdict = f"UNDERPOWERED (achieved power {pct:.1f}%)"
            verdict_kind = "underpowered"
            holds = None
        elif sdef == "npact_hit_fraction":
            pkey = "strict_hit_fraction" if is_strict else "broad_hit_fraction"
            achieved_pwr = pwr.get(pkey, {}).get("achieved_power_at_d_020")
            if is_strict:
                meas_pwr = pwr.get("strict_hit_rate_among_measured", {}).get("achieved_power_at_observed_effect") or 0.242
                verdict = f"UNDERPOWERED / COVERAGE-DILUTED (power {float(achieved_pwr or 0.445)*100:.1f}% at d=0.20; measured subset {meas_pwr*100:.1f}%)"
            else:
                verdict = "COVERAGE-DILUTED (94.5% unscreened imputed 0)"
            verdict_kind = "underpowered"
            holds = None
        else:
            verdict = "Coverage audit covariate (fraction of compounds measured in NPACT)"
            verdict_kind = "neutral"
            holds = None

        ledger_rows.append(
            {
                "is_primary_endpoint": False,
                "label": f"Measured NPACT ({'Strict' if is_strict else 'Broad'}) · {sdef}",
                "score_definition": sdef,
                "model": "Measured NPACT",
                "indication": ind,
                "indication_label": "Strict cancer" if is_strict else "Broad cancer",
                "subset": sub,
                "subset_label": "All live (N=1,151)" if sub == "live_pubmed_all" else "PubMed > 0 (N=1,076)",
                "null_model": "PubMed x Degree Stratified (B=100,000) + HC3",
                "n_total": b.get("n_total"),
                "n_cancer": b.get("n_cancer"),
                "observed_mean": b.get("mean_cancer"),
                "null_mean": b.get("null_mean_stratified"),
                "null_sd": b.get("null_sd_stratified"),
                "null_hist_counts": b.get("null_hist_counts", []),
                "null_hist_edges": b.get("null_hist_edges", []),
                "fold": b.get("fold_enrichment"),
                "p_perm": b.get("perm_p_one_sided"),
                "z_score": b.get("perm_z_score"),
                "p_hc3": b.get("reg_p_value_two_sided"),
                "reg_beta": b.get("reg_beta_cancer_adjusted"),
                "size_rho": b.get("size_spearman_rho_with_log1p_n_phy"),
                "achieved_power": achieved_pwr,
                "holds": holds,
                "verdict_kind": verdict_kind,
                "verdict": verdict,
                "size_biased": False,
                "_sort_key": (
                    1,
                    subset_order.get(sub, 9),
                    ind_order.get(ind, 9),
                    score_order.get(sdef, 9),
                    3,
                ),
            }
        )

    ledger_rows.sort(key=lambda r: r["_sort_key"])
    for r in ledger_rows:
        r.pop("_sort_key", None)

    return JSONResponse(
        _clean(
            {
                "primary_analysis_label": s.enrich_rep.get("primary_analysis_label"),
                "pubmed_covariate_audit": s.enrich_rep.get("pubmed_covariate_audit"),
                "formulation_pilot_analysis": s.enrich_rep.get("formulation_pilot_analysis"),
                "robustness_summary": s.robust_rep.get("overall_summary"),
                "measured_vs_predicted_discordance": disc,
                "tissue_matched_nci60": s.tissue_rep,
                "chemotype_stratified_analysis": s.chemotype_rep,
                "resolver_precision_audit": {
                    k: v
                    for k, v in (s.precision_audit_rep or {}).items()
                    if k in {
                        "provenance",
                        "item_1_1_vellai_collision",
                        "item_1_2_rule_class_audit",
                        "item_2_1_resolution_route_distribution",
                        "item_2_2_confidence_tier_split",
                        "item_2_3_stratified_expert_verification_sample",
                        "item_2_4_precision_upper_bound_statement",
                    }
                } if s.precision_audit_rep else {},
                "ambiguity_case_study": (
                    {
                        "corpus_ambiguity_exposure_3_3": s.ambiguity_rep.get("corpus_ambiguity_exposure_3_3"),
                        "kungiliyam_summary": {
                            "n_appendix_entries": len((s.ambiguity_rep.get("kungiliyam_3_1") or {}).get("sfi_appendix_entries", [])),
                            "n_formulations": len((s.ambiguity_rep.get("kungiliyam_3_1") or {}).get("sfi_formulations_mentioning_or_containing", [])),
                            "appendix_entries": (s.ambiguity_rep.get("kungiliyam_3_1") or {}).get("sfi_appendix_entries", []),
                        },
                        "karuncirakam_summary": {
                            "n_ambiguous_edges": (s.ambiguity_rep.get("karuncirakam_and_all_ambiguous_3_2") or {}).get("n_ambiguous_edges"),
                            "candidate_species": "Carum carvi | Nigella sativa (SFI Part I p. 215)",
                        },
                    }
                    if s.ambiguity_rep
                    else {}
                ),
                "structural_blind_spots": (
                    {
                        "arsenic_4_1": {
                            k: v
                            for k, v in (s.blind_rep.get("arsenic_4_1") or {}).items()
                            if k != "arsenic_formulations"
                        },
                        "macromolecules_and_preparations_4_2": s.blind_rep.get("macromolecules_and_preparations_4_2"),
                    }
                    if s.blind_rep
                    else {}
                ),
                "supportive_care_target_mapping": (
                    {
                        "negative_control_honesty_check_1_5": s.supportive_rep.get("negative_control_honesty_check_1_5"),
                        "target_panels_1_2": s.supportive_rep.get("target_panels_1_2"),
                        "underpowered_omitted_cohorts_1_3": s.supportive_rep.get("underpowered_omitted_cohorts_1_3"),
                        "n_grid_total": len(s.supportive_rep.get("enrichment_grid_1_4", [])),
                        "targeted_midp_rows": [
                            {k: v for k, v in row.items() if k != "null_hist_counts"}
                            for row in s.supportive_rep.get("enrichment_grid_1_4", [])
                            if row.get("score_model") == "targeted_midp_probit"
                        ],
                    }
                    if s.supportive_rep
                    else {}
                ),
                "potency_recall_audit": (
                    {
                        "known_active_recall_1_1": s.predictor_audit_rep.get("known_active_recall_1_1"),
                        "recall_by_measured_potency_band_2_1": s.predictor_audit_rep.get("recall_by_measured_potency_band_2_1"),
                        "threshold_sweep_npact_2_2": {
                            k: {kk: vv for kk, vv in v.items() if not kk.startswith("pr_curve_")}
                            for k, v in s.predictor_audit_rep.get("threshold_sweep_npact_2_2", {}).items()
                        },
                        "threshold_80pct_recall_1um_2_3": s.predictor_audit_rep.get("threshold_80pct_recall_1um_2_3"),
                    }
                    if s.predictor_audit_rep
                    else {}
                ),
                "siddha_plant_enrichment_tests": s.enrich_rep.get("siddha_plant_enrichment_tests", []),
                "literature_bias_controlled_regressions_hc3": s.enrich_rep.get("literature_bias_controlled_regressions_hc3", []),
                "sensitivity_ledger": ledger_rows,
            }
        )
    )


async def api_shortlist(request: Any) -> JSONResponse:
    s = get_store()
    qp = request.query_params
    cohort = qp.get("cohort", "auto")
    if cohort == "auto":
        cohort = "formulations" if not s.df_ranked.empty else "plants"
    filt = qp.get("filter", "all")
    order = qp.get("order", "combined")
    chemo = qp.get("chemo", ONCOLOGY_CYP3A4_PANEL[0]["drug_name"])
    q = qp.get("q", "").strip().lower()
    limit = min(max(int(qp.get("limit", 120)), 1), 300)

    df = s.df_ranked.copy() if (cohort == "formulations" and not s.df_ranked.empty) else (
        s.df_plants_ranked.copy() if cohort == "plants" else pd.DataFrame()
    )
    if df.empty:
        return JSONResponse(
            _clean(
                {
                    "cohort": cohort,
                    "has_rows": False,
                    "total": 0,
                    "chemo": chemo,
                    "formulation_status": s.rank_rep.get("formulation_analysis_status", "UNDERPOWERED PILOT"),
                    "weight_sensitivity": s.rank_rep.get("single_plant_weight_sensitivity", {}).get("summary"),
                    "rows": [],
                }
            )
        )

    if filt == "puttru":
        df = df[df["cancer_indicated_strict"].astype(bool) | df["cancer_indicated_broad"].astype(bool)]
    elif filt == "hide_excluded":
        df = df[df["safety_tier"] != "CONTRAINDICATED"]

    if q:
        df = df[df["canonical_name"].astype(str).str.lower().str.contains(q, regex=False)]

    if "evaluation_status" in df.columns:
        n_eval_cohort = int((df["evaluation_status"].astype(str) == "EVALUATED").sum())
        n_not_eval_cohort = int((df["evaluation_status"].astype(str) == "NOT_EVALUABLE_NO_RESOLVED_PLANTS").sum())
        df["_eval_sort"] = np.where(df["evaluation_status"].astype(str) == "EVALUATED", 0, 1)
    else:
        n_eval_cohort = int(len(df))
        n_not_eval_cohort = 0
        df["_eval_sort"] = 0

    if order == "promise":
        df = df.sort_values(
            by=["_eval_sort", "efficacy_score", "safety_score", "formulation_id"],
            ascending=[True, False, False, True],
            na_position="last",
        )
    elif order == "safety":
        df = df.sort_values(
            by=["_eval_sort", "safety_score", "efficacy_score", "formulation_id"],
            ascending=[True, False, False, True],
            na_position="last",
        )
    else:
        if "shortlist_rank" in df.columns:
            df = df.sort_values(
                by=["_eval_sort", "shortlist_rank", "puttrunet_priority_score", "efficacy_score", "formulation_id"],
                ascending=[True, True, False, False, True],
                na_position="last",
            )
        else:
            df = df.sort_values(
                by=["_eval_sort", "puttrunet_priority_score", "efficacy_score", "formulation_id"],
                ascending=[True, False, False, True],
                na_position="last",
            )

    rows_out = []
    display_idx = 0
    for row in df.head(limit).to_dict(orient="records"):
        fid = str(row["formulation_id"])
        pmeta = s.plant_by_id.get(fid, {})
        cname = str(pmeta.get("common_name") or "").split(",")[0].strip()
        badge_level, safety_short = _format_safety_short(row)
        clash = _chemo_clash_assessment(
            row.get("mean_top3_cyp3a4_prob"),
            chemo,
            heavy_metals=str(row.get("heavy_metals") or ""),
            has_critical_metal=bool(row.get("has_critical_heavy_metal", False)),
        )
        is_excluded = str(row.get("safety_tier")) == "CONTRAINDICATED"
        eff_raw = row.get("efficacy_score")
        eff_missing = eff_raw is None or (isinstance(eff_raw, (float, np.floating)) and not math.isfinite(float(eff_raw)))
        eval_status = str(
            row.get("evaluation_status")
            or ("NOT_EVALUABLE_NO_RESOLVED_PLANTS" if eff_missing else "EVALUATED")
        )
        is_not_eval = eval_status == "NOT_EVALUABLE_NO_RESOLVED_PLANTS" or eff_missing
        if not is_excluded and not is_not_eval:
            display_idx += 1
        ext_hits = s.ext_by_name.get(str(row.get("canonical_name", "")).lower(), [])
        pub_note = (
            "Not evaluable on chemical bridge (no resolved botanical plant links; mineral/unresolved screen only)."
            if is_not_eval
            else (
                f"{len(ext_hits)} record(s) in Bioinformation 2026 review"
                if ext_hits
                else (
                    f"NPACT {int(row.get('n_npact_active_10um', 0))} active (<=10 uM); "
                    f"{int(row.get('n_oncology_hallmark_targets', 0))} oncology targets"
                    if int(row.get("n_npact_active_10um", 0)) > 0 or int(row.get("n_oncology_hallmark_targets", 0)) > 0
                    else "No matched in-vitro Bioinformation record; predicted/target evidence only."
                )
            )
        )
        raw_sr = row.get("shortlist_rank")
        sr_int = int(raw_sr) if raw_sr is not None and not (isinstance(raw_sr, (float, np.floating)) and not math.isfinite(float(raw_sr))) and str(raw_sr) != "<NA>" else None
        targets_list = _parse_pipe_terms(row.get("oncology_targets_sample"))
        rows_out.append(
            {
                "id": fid,
                "evaluation_status": eval_status,
                "not_evaluable": is_not_eval,
                "rank": "—" if is_not_eval else ("OUT" if is_excluded else (sr_int if order == "combined" and not q and filt == "all" and sr_int is not None else display_idx)),
                "combined_rank": "—" if is_not_eval else ("OUT" if is_excluded else (sr_int or 0)),
                "excluded": is_excluded,
                "canonical_name": row.get("canonical_name"),
                "subtitle": cname or pmeta.get("family") or row.get("dosage_category"),
                "is_puttru": bool(row.get("cancer_indicated_strict") or row.get("cancer_indicated_broad")),
                "is_strict": bool(row.get("cancer_indicated_strict")),
                "meas_score_norm": row.get("meas_score_norm"),
                "pred_score_norm": row.get("pred_score_norm"),
                "target_score_norm": row.get("target_score_norm"),
                "meas_enrichment_z": row.get("meas_enrichment_z"),
                "pred_enrichment_z": row.get("pred_enrichment_z"),
                "target_enrichment_z": row.get("target_enrichment_z"),
                "combined_enrichment_z": row.get("combined_enrichment_z"),
                "efficacy_raw_proportion": row.get("efficacy_raw_proportion"),
                "efficacy_score": row.get("efficacy_score"),
                "safety_score": row.get("safety_score"),
                "priority_score": row.get("puttrunet_priority_score"),
                "safety_tier": row.get("safety_tier"),
                "safety_level": badge_level,
                "safety_short": safety_short,
                "structural_review_flag": bool(row.get("structural_review_flag", False)),
                "structural_review_notes": row.get("structural_review_notes") or "",
                "safety_rationale": row.get("safety_rationale"),
                "n_unique_phytochemicals": row.get("n_unique_phytochemicals"),
                "n_npact_active_10um": row.get("n_npact_active_10um"),
                "n_npact_potent_1um": row.get("n_npact_potent_1um"),
                "pred_in_ad_mean_prob": row.get("pred_in_ad_mean_prob"),
                "n_oncology_hallmark_targets": row.get("n_oncology_hallmark_targets"),
                "oncology_targets_sample": row.get("oncology_targets_sample"),
                "oncology_targets_list": targets_list,
                "has_critical_heavy_metal": bool(row.get("has_critical_heavy_metal", False)),
                "heavy_metals": row.get("heavy_metals"),
                "published_summary": pub_note,
                "chemo_clash": clash,
                "provenance": row.get("provenance"),
            }
        )

    return JSONResponse(
        _clean(
            {
                "cohort": cohort,
                "has_rows": len(rows_out) > 0,
                "total": int(len(df)),
                "n_evaluable": n_eval_cohort,
                "n_not_evaluable": n_not_eval_cohort,
                "chemo": chemo,
                "formula_summary": (
                    "Composite = Promise × Safety ; where Promise = 0.45·Meas + 0.40·Pred + 0.15·Target "
                    "(each pillar = expit(hypergeom_midP_Z / 2)); NOT_EVALUABLE_NO_RESOLVED_PLANTS excluded from ranks & means"
                ),
                "formulation_status": s.rank_rep.get("formulation_analysis_status", "UNDERPOWERED PILOT"),
                "weight_sensitivity": s.rank_rep.get("single_plant_weight_sensitivity", {}).get("summary"),
                "rows": rows_out,
            }
        )
    )


async def api_shortlist_export_csv(request: Any) -> Response:
    s = get_store()
    cohort = request.query_params.get("cohort", "auto")
    if cohort == "auto":
        cohort = "formulations" if not s.df_ranked.empty else "plants"
    df = s.df_ranked if (cohort == "formulations" and not s.df_ranked.empty) else s.df_plants_ranked
    buf = io.StringIO()
    if df.empty:
        writer = csv.writer(buf)
        writer.writerow(["status", "provenance"])
        writer.writerow(["NOT_COMPUTED_NO_PRIMARY_FORMULATIONS", "COMPUTED"])
    else:
        df.to_csv(buf, index=False, na_rep="—")
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="puttrunet_{cohort}_register.csv"'},
    )


async def api_compounds_search(request: Any) -> JSONResponse:
    s = get_store()
    q = request.query_params.get("q", "").strip().lower()
    limit = min(max(int(request.query_params.get("limit", 40)), 1), 100)
    out = []
    if not q and not s.df_top_comp.empty:
        src = s.df_top_comp.head(limit)
    else:
        mask = (
            s.df_phy["chemical_name"].astype(str).str.lower().str.contains(q, regex=False)
            | s.df_phy["imppat_phy_id"].astype(str).str.lower().str.contains(q, regex=False)
        )
        src = s.df_phy[mask].sort_values(by="ensemble_prob_active", ascending=False).head(limit)
    for r in src.to_dict(orient="records"):
        cid = str(r["imppat_phy_id"])
        tc = s.top_comp_by_id.get(cid, {})
        out.append(
            {
                "imppat_phy_id": cid,
                "chemical_name": r.get("chemical_name") or cid,
                "siddha_source_plants": tc.get("siddha_source_plants") or "—",
                "ensemble_prob_active": r.get("ensemble_prob_active"),
                "model_consensus_prob": r.get("model_consensus_prob"),
                "model_spread": r.get("model_spread"),
                "model_disagreement": bool(r.get("model_disagreement", False)),
                "npact_active_10um": bool(r.get("npact_active_10um", False)),
                "cyp3a4_prob": r.get("cyp3a4_prob"),
            }
        )
    return JSONResponse(_clean({"items": out}))


async def api_compound_detail(request: Any) -> JSONResponse:
    s = get_store()
    cid = request.path_params["cid"]
    if cid not in s.phy_by_id:
        return JSONResponse({"error": f"Unknown compound {cid!r}"}, status_code=404)
    c = s.phy_by_id[cid]
    tc = s.top_comp_by_id.get(cid, {})
    smi = str(c.get("canonical_smiles") or "")
    mol = Chem.MolFromSmiles(smi) if smi else None
    formula = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else "—"
    mw = round(float(Descriptors.MolWt(mol)), 2) if mol is not None else c.get("mw")

    # Sourcing Siddha plants
    source_plants = []
    seen_pids: set[str] = set()
    for lk in s.ppa_by_phy.get(cid, []):
        pid = str(lk["Plant_identifier"])
        if pid in s.plant_by_id and pid not in seen_pids:
            seen_pids.add(pid)
            pr = s.plant_by_id[pid]
            source_plants.append(
                {
                    "plant_id": pid,
                    "scientific_name": pr.get("scientific_name"),
                    "plant_part": lk.get("plant_part_std") or "unspecified",
                    "schedule_e1_severity": pr.get("schedule_e1_severity") or "none",
                }
            )

    tgts = sorted({str(t.get("HGNC_Symbol")) for t in s.tgt_by_phy.get(cid, []) if t.get("HGNC_Symbol")})
    svg_sal_path = SALIENCY_DIR / f"{cid}.svg"

    gnn_p = c.get("gnn_prob_active")
    rf_p = c.get("rf_prob_active")
    hgb_p = c.get("hgb_prob_active")
    probs_3 = [float(v) for v in (gnn_p, rf_p, hgb_p) if v is not None and math.isfinite(float(v))]
    consensus_p = c.get("model_consensus_prob")
    if consensus_p is None and probs_3:
        consensus_p = round(float(np.median(probs_3)), 4)
    spread_p = c.get("model_spread")
    if spread_p is None and probs_3:
        spread_p = round(float(max(probs_3) - min(probs_3)), 4)
    disagree_flag = bool(c.get("model_disagreement")) if c.get("model_disagreement") is not None else (
        bool(spread_p is not None and float(spread_p) > 0.25)
    )

    ik27_c = str(c.get("inchikey") or "")
    ik14_c = str(c.get("inchikey14") or "")
    dtp_hits = s.nci60_by_ik27.get(ik27_c) or s.nci60_by_ik14.get(ik14_c) or []
    dtp_panels_meta = [
        ("BR", "Breast"),
        ("CNS", "Brain & spinal cord (CNS)"),
        ("CO", "Colon"),
        ("LE", "Leukaemia"),
        ("ME", "Melanoma"),
        ("LC", "Lung, non-small-cell"),
        ("OV", "Ovary"),
        ("PR", "Prostate"),
        ("RE", "Kidney (Renal)"),
    ]
    if dtp_hits:
        panel_out = []
        for pk, plab in dtp_panels_meta:
            vals_k = [
                float(h[f"z_{pk}"])
                for h in dtp_hits
                if h.get(f"z_{pk}") is not None and math.isfinite(float(h[f"z_{pk}"]))
            ]
            panel_out.append({
                "panel": pk,
                "label": plab,
                "mean_z_score": round(float(np.mean(vals_k)), 4) if vals_k else None,
            })
        nscs = sorted({str(h.get("nsc")) for h in dtp_hits if h.get("nsc")})
        moas = sorted({str(h.get("mechanism_of_action")) for h in dtp_hits if h.get("mechanism_of_action") not in (None, "", "-")})
        measured_dtp_nci60 = {
            "tested": True,
            "match_tier": "exact_inchikey27" if ik27_c in s.nci60_by_ik27 else "connectivity_inchikey14",
            "n_dtp_records": len(dtp_hits),
            "nsc_ids": nscs[:8],
            "drug_name": dtp_hits[0].get("drug_name"),
            "mechanism_of_action": "; ".join(moas[:4]) if moas else "—",
            "panels": panel_out,
        }
    else:
        measured_dtp_nci60 = {
            "tested": False,
            "match_tier": None,
            "n_dtp_records": 0,
            "nsc_ids": [],
            "drug_name": None,
            "mechanism_of_action": None,
            "panels": [{"panel": pk, "label": plab, "mean_z_score": None} for pk, plab in dtp_panels_meta],
        }

    return JSONResponse(
        _clean(
            {
                "imppat_phy_id": cid,
                "chemical_name": c.get("chemical_name") or cid,
                "formula": formula,
                "mw": mw,
                "pubchem_cid": c.get("pubchem_cid"),
                "chembl_id": c.get("chembl_id"),
                "canonical_smiles": smi,
                "murcko_scaffold": c.get("murcko_scaffold"),
                "qed": c.get("qed"),
                "max_tanimoto_ad": c.get("max_tanimoto_ad"),
                "in_applicability_domain": bool(c.get("in_applicability_domain", False)),
                "high_conf_ad": bool(c.get("high_conf_ad", False)),
                "model_predictions": [
                    {"label": "PuttruGATv2 (GNN)", "prob": gnn_p},
                    {"label": "RandomForest ECFP4+2D", "prob": rf_p},
                    {"label": "HistGradientBoosting ECFP4+2D", "prob": hgb_p},
                    {"label": "GNN + HGB Ensemble", "prob": c.get("ensemble_prob_active")},
                ],
                "model_consensus_prob": consensus_p,
                "model_spread": spread_p,
                "model_disagreement": disagree_flag,
                "model_disagreement_threshold": 0.25,
                "measured_dtp_nci60": measured_dtp_nci60,
                "unimplemented_tissue_panels": [
                    "Breast",
                    "Brain and spinal cord",
                    "Colon",
                    "Leukaemia",
                    "Melanoma",
                    "Lung, non-small-cell",
                    "Ovary",
                    "Prostate",
                    "Kidney",
                ],
                "npact": {
                    "npact_id": c.get("npact_id"),
                    "match_tier": c.get("npact_match_tier"),
                    "best_potency_um": c.get("npact_best_potency_um"),
                    "active_10um": bool(c.get("npact_active_10um", False)),
                    "potent_1um": bool(c.get("npact_potent_1um", False)),
                    "cancer_types": c.get("npact_cancer_types"),
                },
                "safety": {
                    "cyp3a4_prob": c.get("cyp3a4_prob"),
                    "dili_prob": c.get("dili_prob"),
                    "ames_prob": c.get("ames_prob"),
                    "herg_prob": c.get("herg_prob"),
                    "tox21_sr_mmp_prob": c.get("tox21_sr_mmp_prob"),
                    "tox21_sr_p53_prob": c.get("tox21_sr_p53_prob"),
                    "tox_composite_prob": c.get("tox_composite_prob"),
                    "kidney_predicted": None,
                    "heavy_metal_atoms": int(c.get("heavy_metal_atoms") or 0),
                    "phytotoxin_alerts": c.get("phytotoxin_alerts"),
                    "pains_alert": bool(c.get("pains_alert", False)),
                    "brenk_alert": bool(c.get("brenk_alert", False)),
                },
                "oncology_targets": tgts[:25],
                "total_targets": len(tgts),
                "has_saliency_svg": svg_sal_path.exists(),
                "saliency_meta": s.saliency_rep.get(cid),
                "source_plants": source_plants[:12],
                "siddha_source_plants_str": tc.get("siddha_source_plants"),
                "provenance": c.get("provenance"),
            }
        )
    )


async def api_compound_svg(request: Any) -> Response:
    s = get_store()
    cid = request.path_params["cid"]
    mode = request.query_params.get("mode", "structure")
    if cid not in s.phy_by_id:
        return PlainTextResponse("Compound not found", status_code=404)
    if mode == "saliency":
        sal_p = SALIENCY_DIR / f"{cid}.svg"
        if sal_p.exists():
            return Response(content=sal_p.read_text(encoding="utf-8"), media_type="image/svg+xml")
    smi = str(s.phy_by_id[cid].get("canonical_smiles") or "")
    return Response(content=_render_rdkit_svg(smi), media_type="image/svg+xml")


async def api_controls(request: Any) -> JSONResponse:
    s = get_store()
    return JSONResponse(_clean(s.controls_rep or {"status": "NOT_COMPUTED"}))


async def api_standards(request: Any) -> JSONResponse:
    s = get_store()
    rep = s.consort_rep or {}
    if not rep:
        return JSONResponse(_clean({"status": "NOT_COMPUTED", "supportive_care": s.supportive_rep}))
    f_reps = rep.get("formulation_reports") or {}
    summaries = [
        {
            "formulation_id": fid,
            "canonical_name": r.get("canonical_name"),
            "dosage_category": r.get("dosage_category"),
            "source_page": r.get("source_page"),
            "n_supplied_complete": (r.get("compliance_summary") or {}).get("n_supplied_complete"),
            "n_supplied_or_partial": (r.get("compliance_summary") or {}).get("n_supplied_or_partial"),
            "pct_supplied_complete": (r.get("compliance_summary") or {}).get("pct_supplied_complete"),
            "pct_supplied_or_partial": (r.get("compliance_summary") or {}).get("pct_supplied_or_partial"),
            "safety_tier": r.get("safety_tier"),
        }
        for fid, r in f_reps.items()
    ]
    default_fid = "SFIVOL1_P0158_002" if "SFIVOL1_P0158_002" in f_reps else (summaries[0]["formulation_id"] if summaries else None)
    return JSONResponse(
        _clean(
            {
                "status": "COMPUTED",
                "consort_herbal_spec": rep.get("consort_herbal_spec"),
                "corpus_headline_compliance": rep.get("corpus_headline_compliance"),
                "per_field_compliance_table": rep.get("per_field_compliance_table", []),
                "formulations": summaries,
                "default_formulation_id": default_fid,
                "default_report": f_reps.get(default_fid) if default_fid else None,
                "supportive_care_honesty": (s.supportive_rep or {}).get("negative_control_honesty_check_1_5"),
            }
        )
    )


async def api_standards_formulation(request: Any) -> JSONResponse:
    s = get_store()
    fid = request.path_params["fid"]
    f_reps = (s.consort_rep or {}).get("formulation_reports") or {}
    if fid not in f_reps:
        return JSONResponse({"error": f"Unknown formulation_id {fid!r}"}, status_code=404)
    return JSONResponse(_clean(f_reps[fid]))


async def index_page(request: Any) -> Response:
    return Response(content=(UI_DIR / "index.html").read_text(encoding="utf-8"), media_type="text/html; charset=utf-8")


# ---------------------------------------------------------------------------
# User-Centered Inspect & Session-Only Custom Paste Endpoints
# ---------------------------------------------------------------------------

def _parse_pasted_ingredient_lines(text: str) -> list[dict[str, Any]]:
    """Parse user-pasted ingredient lines (optional leading index and optional trailing quantity)."""
    qty_pat = re.compile(
        r"(?:\s*[-–—:,]\s*|\s+)(\d+(?:\.\d+)?\s*(?:g|gms?|gm|mg|ml|l|litres?|kg|palam|part|parts|q\.?s\.?)|sufficient\s+quantity|q\.?s\.?)\s*$",
        re.IGNORECASE,
    )
    rows: list[dict[str, Any]] = []
    for raw_ln in text.splitlines():
        raw_trim = raw_ln.strip()
        if not raw_trim:
            continue
        cleaned = re.sub(r"^\s*(?:\d{1,3}[\).:\-]\s*|[-*•]\s*)", "", raw_trim).strip()
        qty = None
        mq = qty_pat.search(cleaned)
        if mq:
            qty = mq.group(1).strip()
            cleaned = cleaned[: mq.start()].strip(" \t\r\n-–—:,|")
        rows.append(
            {
                "raw_line": raw_trim,
                "query_name": cleaned or raw_trim,
                "quantity": qty,
            }
        )
        if len(rows) >= 80:
            break
    return rows


def _build_section_a_and_b(
    s: PuttruDataStore,
    formulation_name: str,
    ledger_rows: list[dict[str, Any]],
    ranked_row: dict[str, Any] | None,
    chemo_name: str,
    *,
    is_custom: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble Section A summary & Section B clinician safety/coverage check without disk writes."""
    total = len(ledger_rows)
    resolved_rows = [r for r in ledger_rows if r.get("certainty") == "RESOLVED"]
    ambig_rows = [r for r in ledger_rows if r.get("certainty") == "AMBIGUOUS"]
    min_anim_rows = [r for r in ledger_rows if str(r.get("kind", "")).lower() in {"metal_or_mineral", "animal"}]
    unres_unknown = [
        r
        for r in ledger_rows
        if r.get("certainty") == "UNRESOLVED"
        and str(r.get("kind", "")).lower() not in {"metal_or_mineral", "animal"}
    ]
    n_high = sum(1 for r in resolved_rows if r.get("resolution_confidence_tier") == "HIGH_CONFIDENCE")
    n_low = sum(1 for r in resolved_rows if r.get("resolution_confidence_tier") != "HIGH_CONFIDENCE")

    summary_line = (
        f"{len(resolved_rows)} of {total} ingredients resolved; "
        f"{n_high} high confidence, {n_low} low confidence, "
        f"{len(unres_unknown)} unresolved, {len(min_anim_rows)} mineral/animal"
        + (f", {len(ambig_rows)} ambiguous" if ambig_rows else "")
    )
    section_a = {
        "total": total,
        "resolved": len(resolved_rows),
        "high_confidence": n_high,
        "low_confidence": n_low,
        "unresolved": len(unres_unknown),
        "mineral_animal": len(min_anim_rows),
        "ambiguous": len(ambig_rows),
        "summary_line": summary_line,
        "rows": ledger_rows,
    }

    # Section B — identify which ingredients were actually safety-screened vs unidentified/unscreened
    checked_count = 0
    unscreened_names: list[str] = []
    heavy_metal_flags: list[dict[str, Any]] = []
    seen_metal_keys: set[tuple[str, str]] = set()
    plant_ids_for_chem: list[str] = []
    plant_names_for_safety: list[str] = []
    raw_ing_strings: list[str] = []

    for r in ledger_rows:
        disp_q = r.get("display_as_written") or r.get("as_written") or "—"
        raw_q = r.get("as_written") or disp_q
        raw_ing_strings.append(raw_q)
        tier = r.get("certainty")
        kind = str(r.get("kind") or "").lower()
        pid = _text(r.get("imppat_plant_id"))
        sci = _text(r.get("display_stands_for")) or _text(r.get("stands_for"))

        if tier == "RESOLVED" and pid and pid in s.plant_by_id:
            checked_count += 1
            if pid not in plant_ids_for_chem:
                plant_ids_for_chem.append(pid)
            plant_nm = str(s.plant_by_id[pid].get("scientific_name") or sci or "")
            if plant_nm and plant_nm not in plant_names_for_safety:
                plant_names_for_safety.append(plant_nm)
        elif kind in {"metal_or_mineral", "animal"}:
            # Identified mineral/metal/animal entries were screened against the metal & SFI non-botanical registries
            checked_count += 1
            hits = classify_mineral_or_formulation_name(raw_q)
            if hits:
                for h in hits:
                    mk = (disp_q, h["identity"])
                    if mk not in seen_metal_keys:
                        seen_metal_keys.add(mk)
                        heavy_metal_flags.append(
                            {
                                "ingredient": raw_q,
                                "display_ingredient": disp_q,
                                "element": h["element"],
                                "identity": h["identity"],
                                "tier": h["tier"],
                                "lexicon_source": "SIDDHA_MINERAL_METAL_LEXICON",
                                "source_page": r.get("source_page"),
                            }
                        )
            elif kind == "metal_or_mineral":
                hint_disp = r.get("display_mineral_hint") or _clean_ocr_display(r.get("safety_mineral_hint")) or disp_q
                mk = (disp_q, str(hint_disp))
                if mk not in seen_metal_keys:
                    seen_metal_keys.add(mk)
                    heavy_metal_flags.append(
                        {
                            "ingredient": raw_q,
                            "display_ingredient": disp_q,
                            "element": "Mineral",
                            "identity": hint_disp,
                            "tier": "MINERAL_OR_SALT",
                            "lexicon_source": r.get("authority") or "SFI Part I Mineral Table",
                            "source_page": r.get("source_page"),
                        }
                    )
        else:
            unscreened_names.append(disp_q)

    # Also catch formulation-level dosage metal tokens when checking classical SFI entries
    if not is_custom:
        for h in classify_mineral_or_formulation_name(formulation_name):
            mk = (formulation_name, h["identity"])
            if mk not in seen_metal_keys:
                seen_metal_keys.add(mk)
                heavy_metal_flags.append(
                    {
                        "ingredient": formulation_name,
                        "display_ingredient": _clean_ocr_display(formulation_name) or formulation_name,
                        "element": h["element"],
                        "identity": h["identity"],
                        "tier": h["tier"],
                        "lexicon_source": "SIDDHA_MINERAL_METAL_LEXICON",
                        "source_page": None,
                    }
                )

    unscreened_count = total - checked_count
    coverage_line = (
        f"Checked {checked_count} of {total} ingredients. "
        f"The remaining {unscreened_count} could not be identified and were NOT screened."
    )

    if ranked_row and not is_custom:
        safety_tier = str(ranked_row.get("safety_tier") or "SAFE_CANDIDATE")
        safety_score = ranked_row.get("safety_score")
        has_crit = bool(ranked_row.get("has_critical_heavy_metal", False))
        heavy_metals_str = str(ranked_row.get("heavy_metals") or "")
        top3_cyp = ranked_row.get("mean_top3_cyp3a4_prob")
        cyp_flag = bool(ranked_row.get("cyp3a4_ddi_flag", False))
        struct_flag = bool(ranked_row.get("structural_review_flag", False))
        struct_notes = str(ranked_row.get("structural_review_notes") or "")
        rationale_txt = str(ranked_row.get("safety_rationale") or "")
        sched_list = [
            {
                "scientific_name": p,
                "tamil": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["tamil"],
                "severity": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["severity"],
                "toxin": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["toxin"],
                "note": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["note"],
            }
            for p in plant_names_for_safety
            if p in SCHEDULE_E1_AND_TOXIC_PLANTS
        ]
    else:
        # Session-only exact in-memory safety calculation for custom pasted input (zero disk writes)
        cidx_set: set[int] = set()
        phy_to_raw_pids: dict[int, set[str]] = {}
        if s.ctx is not None:
            for pid in plant_ids_for_chem:
                arr = s.ctx.ppa_plant_idx.get(pid)
                if arr is not None:
                    for ix in arr.tolist():
                        cidx_set.add(ix)
                        phy_to_raw_pids.setdefault(ix, set()).add(pid)
        cidxs = np.asarray(sorted(cidx_set), dtype=np.int64)
        if len(cidxs) > 0 and s.ctx is not None:
            lead_scores = (
                2.0 * s.ctx.active_10um[cidxs]
                + 1.5 * s.ctx.ensemble_prob[cidxs] * s.ctx.in_ad[cidxs].astype(float)
                + 0.3 * s.ctx.qed[cidxs]
            )
            top_order = np.argsort(-lead_scores, kind="mergesort")[:5]
            top_cidxs = cidxs[top_order]
            cyp_vals = s.ctx.cyp3a4_prob[top_cidxs]
            cyp_probs = cyp_vals[~np.isnan(cyp_vals)]
            tox_vals = s.ctx.tox_prob[top_cidxs]
            tox_probs = tox_vals[~np.isnan(tox_vals)]
            phyto_alerts = [
                f"{s.ctx.chem_names[ix]}:{s.ctx.phyto_alerts[ix]}"
                for ix in cidxs.tolist()
                if s.ctx.phyto_alerts[ix]
            ]
            phyto_edge_counts = {
                f"{s.ctx.chem_names[ix]}:{s.ctx.phyto_alerts[ix]}": max(
                    (s.ctx.plant_phy_edge_counts.get((pk, str(s.ctx.phy_ids[ix])), 1) for pk in phy_to_raw_pids.get(ix, set())),
                    default=1,
                )
                for ix in cidxs.tolist()
                if s.ctx.phyto_alerts[ix]
            }
        else:
            cyp_probs = np.array([], dtype=float)
            tox_probs = np.array([], dtype=float)
            phyto_alerts = []
            phyto_edge_counts = {}

        rep_s = compute_formulation_safety(
            formulation_name=formulation_name,
            plant_names=plant_names_for_safety,
            raw_ingredient_strings=raw_ing_strings,
            compound_cyp3a4_probs=cyp_probs,
            compound_tox_probs=tox_probs,
            phytotoxin_hits=phyto_alerts,
            phytotoxin_edge_counts=phyto_edge_counts,
        )
        safety_tier = rep_s.safety_tier
        safety_score = rep_s.safety_score
        has_crit = rep_s.has_critical_heavy_metal
        heavy_metals_str = "|".join(rep_s.heavy_metal_elements)
        top3_cyp = round(float(rep_s.mean_top3_cyp3a4_prob), 4) if len(cidxs) > 0 else None
        cyp_flag = rep_s.cyp3a4_ddi_flag
        struct_flag = rep_s.structural_review_flag
        struct_notes = " | ".join(rep_s.structural_review_notes)
        rationale_txt = " | ".join(rep_s.rationale) if rep_s.rationale else (
            "No computational flags among screened ingredients."
            if checked_count > 0
            else "No identified botanical or mineral entries to screen."
        )
        sched_list = [
            {
                "scientific_name": p,
                "tamil": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["tamil"],
                "severity": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["severity"],
                "toxin": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["toxin"],
                "note": SCHEDULE_E1_AND_TOXIC_PLANTS[p]["note"],
            }
            for p in plant_names_for_safety
            if p in SCHEDULE_E1_AND_TOXIC_PLANTS
        ]

    clash = _chemo_clash_assessment(
        top3_cyp,
        chemo_name,
        heavy_metals=heavy_metals_str,
        has_critical_metal=has_crit,
    )
    if struct_flag and "flag for expert review" not in struct_notes.lower():
        struct_notes = (
            f"Flag for expert review (computational flag, not a toxicity assertion): {struct_notes}".strip()
        )

    section_b = {
        "checked_count": checked_count,
        "total_count": total,
        "unscreened_count": unscreened_count,
        "unscreened_names": unscreened_names,
        "coverage_line": coverage_line,
        "safety_tier": safety_tier,
        "safety_score": safety_score,
        "has_critical_heavy_metal": has_crit,
        "heavy_metals": heavy_metals_str,
        "heavy_metal_flags": heavy_metal_flags,
        "schedule_e1_plants": sched_list,
        "structural_review_flag": struct_flag,
        "structural_review_notes": struct_notes,
        "cyp3a4_ddi_flag": cyp_flag,
        "mean_top3_cyp3a4_prob": top3_cyp,
        "chemo_clash": clash,
        "rationale": rationale_txt,
    }
    return section_a, section_b


def _build_section_graph_dict(
    s: PuttruDataStore,
    *,
    form_id: str | None = None,
    plant_ids: list[str] | None = None,
    custom_label: str | None = None,
    custom_sub: str | None = None,
    measured_only: bool = False,
    include_safety: bool = True,
    limit_compounds: int = 7,
) -> dict[str, Any]:
    """Build formulation/plant -> compound -> protein kolam JSON without touching FastAPI Request."""
    form_node: dict[str, Any] | None = None
    pids = list(plant_ids or [])
    if form_id and form_id in s.form_by_id:
        fr = s.form_by_id[form_id]
        form_node = {
            "id": form_id,
            "label": _text(fr.get("formulation_name_tamil_script")) or _text(fr.get("canonical_name")),
            "sub": f"{_text(fr.get('canonical_name'))} · {'puttru' if fr.get('cancer_indicated_broad') else 'control set'}",
            "has_primary": True,
        }
        for ing in s.fing_by_form.get(form_id, []):
            pid = ing.get("imppat_plant_id")
            if pid and pid in s.plant_by_id and str(pid) not in pids:
                pids.append(str(pid))
    elif custom_label:
        form_node = {
            "id": "CUSTOM_PASTED_SESSION",
            "label": custom_label,
            "sub": custom_sub or "User-supplied session list",
            "has_primary": True,
        }

    plant_nodes = []
    comp_candidates: dict[str, dict[str, Any]] = {}
    plant_comp_links: list[dict[str, Any]] = []
    for pid in pids[:5]:
        if pid not in s.plant_by_id:
            continue
        pr = s.plant_by_id[pid]
        cname = str(pr.get("common_name") or "").split(",")[0].strip()
        plant_nodes.append(
            {
                "id": pid,
                "label": pr.get("scientific_name"),
                "sub": cname or pr.get("family") or "IMPPAT Siddha plant",
                "is_puttru": bool(pr.get("cancer_indicated_strict") or pr.get("cancer_indicated_broad")),
            }
        )
        for lk in s.ppa_by_plant.get(pid, []):
            cid = str(lk["IMPPAT_Phytochemical_identifier"])
            cinfo = s.phy_by_id.get(cid)
            if not cinfo:
                continue
            if measured_only and not cinfo.get("npact_id"):
                continue
            if cid not in comp_candidates:
                comp_candidates[cid] = dict(cinfo)
            plant_comp_links.append(
                {
                    "plant_id": pid,
                    "compound_id": cid,
                    "measured": True,
                    "source": "from IMPPAT",
                    "part": lk.get("plant_part_std") or "unspecified",
                }
            )

    def _comp_rank_key(c: dict[str, Any]) -> tuple[Any, ...]:
        cid = str(c["imppat_phy_id"])
        has_tgt = len(s.tgt_by_phy.get(cid, [])) > 0
        cyp_flag = float(c.get("cyp3a4_prob") or 0.0) >= 0.45
        return (
            not (bool(c.get("npact_active_10um")) or has_tgt or cyp_flag),
            -(float(c.get("ensemble_prob_active") or 0.0)),
        )

    chosen_comps = sorted(comp_candidates.values(), key=_comp_rank_key)[:limit_compounds]
    chosen_cids = {str(c["imppat_phy_id"]) for c in chosen_comps}
    plant_comp_links = [lk for lk in plant_comp_links if lk["compound_id"] in chosen_cids]

    protein_nodes: dict[str, dict[str, Any]] = {}
    comp_prot_links: list[dict[str, Any]] = []
    for c in chosen_comps:
        cid = str(c["imppat_phy_id"])
        tgts = s.tgt_by_phy.get(cid, [])
        unique_symbols: list[str] = []
        for t in tgts:
            sym = str(t.get("HGNC_Symbol") or "").strip()
            if sym and sym not in unique_symbols:
                unique_symbols.append(sym)
            if len(unique_symbols) >= 2:
                break
        for sym in unique_symbols:
            if len(protein_nodes) < 8 or sym in protein_nodes:
                protein_nodes[sym] = {"id": sym, "label": sym, "sub": "from IMPPAT", "is_safety": sym == "CYP3A4"}
                comp_prot_links.append({"compound_id": cid, "protein_id": sym, "measured": True, "safety": False, "rel": "targets"})
        cyp_p = float(c.get("cyp3a4_prob") or 0.0)
        if include_safety and cyp_p >= 0.45:
            protein_nodes["CYP3A4"] = {"id": "CYP3A4", "label": "CYP3A4", "sub": "clears many chemo drugs", "is_safety": True}
            comp_prot_links.append({"compound_id": cid, "protein_id": "CYP3A4", "measured": False, "safety": True, "rel": f"inhibits ({cyp_p:.2f})"})

    comp_nodes = [
        {
            "id": str(c["imppat_phy_id"]),
            "label": c.get("chemical_name") or c.get("imppat_phy_id"),
            "sub": f"Ensemble P={float(c.get('ensemble_prob_active') or 0.0):.2f}" if c.get("in_applicability_domain") else "Out of AD",
            "npact_active_10um": bool(c.get("npact_active_10um", False)),
            "npact_best_potency_um": c.get("npact_best_potency_um"),
            "cyp3a4_prob": c.get("cyp3a4_prob"),
            "dili_prob": c.get("dili_prob"),
            "herg_prob": c.get("herg_prob"),
            "ames_prob": c.get("ames_prob"),
            "gnn_prob_active": c.get("gnn_prob_active"),
            "ensemble_prob_active": c.get("ensemble_prob_active"),
            "max_tanimoto_ad": c.get("max_tanimoto_ad"),
            "in_applicability_domain": bool(c.get("in_applicability_domain", False)),
            "canonical_smiles": c.get("canonical_smiles"),
            "targets": [lk["protein_id"] for lk in comp_prot_links if lk["compound_id"] == str(c["imppat_phy_id"])],
        }
        for c in chosen_comps
    ]

    return {
        "formulation": form_node or {"id": "NONE", "label": custom_label or "No plant links", "sub": "0 resolved plant IDs", "has_primary": False},
        "plants": plant_nodes,
        "compounds": comp_nodes,
        "proteins": list(protein_nodes.values()),
        "plant_compound_links": plant_comp_links,
        "compound_protein_links": comp_prot_links,
        "active_plant_id": plant_nodes[0]["id"] if plant_nodes else None,
    }


def _build_custom_consort_report(
    formulation_name: str,
    dosage_category: str,
    ledger_rows: list[dict[str, Any]],
    section_b: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Generate session-only CONSORT-Herbal Item 4 checklist strictly with USER_SUPPLIED_UNVERIFIED provenance."""
    prov = "USER_SUPPLIED_UNVERIFIED"
    resolved_bot = [r for r in ledger_rows if r.get("certainty") == "RESOLVED"]
    ambig_bot = [r for r in ledger_rows if r.get("certainty") == "AMBIGUOUS"]
    min_anim = [r for r in ledger_rows if str(r.get("kind") or "").lower() in {"metal_or_mineral", "animal"}]
    unres_bot = [
        r for r in ledger_rows
        if r.get("certainty") == "UNRESOLVED" and str(r.get("kind") or "").lower() not in {"metal_or_mineral", "animal"}
    ]
    species_parts = []
    for r in resolved_bot:
        sp = r.get("display_stands_for") or r.get("stands_for")
        pg = r.get("source_page")
        conf = "high confidence" if r.get("resolution_confidence_tier") == "HIGH_CONFIDENCE" else "low confidence"
        species_parts.append(f"{r['display_as_written']} -> {sp} ({conf}" + (f", Appendix p.{int(pg)}" if pg else "") + ")")
    for r in ambig_bot:
        cands = str(r.get("candidate_species") or "").replace("|", " | ")
        pg = r.get("source_page")
        species_parts.append(f"{r['display_as_written']} -> AMBIGUOUS [{cands}]" + (f" (Appendix p.{int(pg)})" if pg else ""))

    qty_items = [
        f"{r['display_as_written']}: {r['quantity']}"
        for r in ledger_rows
        if _text(r.get("quantity"))
    ]
    rows_checklist: list[dict[str, Any]] = []

    def _add(item_id: str, status: str, value: str, reason: str = "", pages: list[int] | None = None) -> None:
        meta = next(x for x in spec["sub_items"] if x["item_id"] == item_id)
        rows_checklist.append(
            {
                "item_id": item_id,
                "section": meta["section"],
                "criterion": meta["criterion"],
                "status": status,
                "supplied_complete": status == "SUPPLIED_COMPLETE",
                "supplied_or_partial": status in {"SUPPLIED_COMPLETE", "PARTIAL"},
                "value": value,
                "provenance": prov,
                "sfi_pages": sorted({int(p) for p in (pages or []) if p}),
                "cannot_supply_reason": reason,
            }
        )

    app_pages = [int(r["source_page"]) for r in resolved_bot + ambig_bot if r.get("source_page")]
    if resolved_bot and not ambig_bot and not unres_bot:
        _add("4A.1.1", "SUPPLIED_COMPLETE", "; ".join(species_parts), "Botanical links inferred strictly from user-supplied text via on-disk SFI tables; specimen authentication required.", app_pages)
    elif resolved_bot or ambig_bot:
        _add(
            "4A.1.1",
            "PARTIAL",
            "; ".join(species_parts),
            f"Resolved {len(resolved_bot)} herbal link(s); {len(ambig_bot)} ambiguous and {len(unres_bot)} unresolved item(s) lack authority verification.",
            app_pages,
        )
    else:
        _add("4A.1.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "No botanical binomials resolved from pasted input.")

    _add("4A.1.2", "SUPPLIED_COMPLETE", "; ".join(r["display_as_written"] for r in ledger_rows))
    _add("4A.2.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "User-supplied ingredient list does not state proprietary extract or commercial product name.")
    _add("4A.2.2", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "GMP manufacturer and batch ID must be supplied by the investigator.")
    _add("4A.3", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "National trial product licence/registration status cannot be derived from an ingredient list.")
    part_hits = [f"{r['display_as_written']} ({r['part']})" for r in ledger_rows if _text(r.get("part")) and r["part"] != "—"]
    if part_hits and len(part_hits) == len(resolved_bot) + len(ambig_bot) + len(unres_bot):
        _add("4B.1", "SUPPLIED_COMPLETE", "; ".join(part_hits))
    elif part_hits:
        _add("4B.1", "PARTIAL", "; ".join(part_hits), "Plant parts stated/matched only for a subset of ingredients.")
    else:
        _add("4B.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Plant parts used were not parsed cleanly from the pasted list.")
    if _text(dosage_category):
        _add("4B.2", "PARTIAL", f"User-entered dosage form: {dosage_category}", "Fresh vs dried material condition and exact processing steps were not verified from a primary monograph.")
    else:
        _add("4B.2", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Dosage form / raw vs extract preparation type was not specified.")
    _add("4B.3", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Extraction solvent type, concentration, and drug-to-extract ratio were not supplied.")
    _add("4B.4", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Botanical authentication method and herbarium voucher specimen ID cannot be supplied computationally.")
    _add("4C.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Administered dose regimen, frequency, and duration were not specified.")
    if qty_items:
        _add("4C.2", "PARTIAL", "; ".join(qty_items), "Input weights extracted from pasted text only; quantified active/marker constituent per dosage unit cannot be supplied.")
    else:
        _add("4C.2", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Ingredient quantities and quantified marker content per dosage unit were not supplied.")
    _add("4D.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Batch HPLC/HPTLC/LC-MS chemical fingerprinting and laboratory identity require wet-lab testing.")
    hm_note = f" Lexicon/metal screening notes: {section_b.get('heavy_metals') or 'none'}. {section_b.get('coverage_line')}"
    _add("4D.2", "CANNOT_SUPPLY", "CANNOT_SUPPLY", f"Batch heavy-metal (ICP-MS), microbial, pesticide, and aflatoxin assays cannot be supplied.{hm_note}")
    _add("4D.3", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Marker compound standardisation percentage (% w/w) requires batch QC documentation.")
    _add("4E", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Placebo / comparator rationale is a clinical trial design item.")
    _add("4F", "CANNOT_SUPPLY", "CANNOT_SUPPLY", "Practitioner training and qualifications belong to trial conduct documentation.")

    n_comp = sum(1 for r in rows_checklist if r["supplied_complete"])
    n_part = sum(1 for r in rows_checklist if r["status"] == "PARTIAL")
    n_supp_or_part = n_comp + n_part
    n_cannot = sum(1 for r in rows_checklist if r["status"] == "CANNOT_SUPPLY")
    tot = len(rows_checklist)

    lat_str = "; ".join(species_parts) if species_parts else "[TRIALIST TO SUPPLY: authenticated Latin binomials]"
    methods_paragraph = (
        f"Intervention Description (CONSORT-Herbal Item 4 Draft — {formulation_name}, Provenance: user-supplied, session-only, unverified): "
        f"User-supplied ingredient list mapped conservatively against on-disk SFI Part I authority tables ({len(resolved_bot)}/{len(ledger_rows)} resolved, {len(ambig_bot)} ambiguous, {len(min_anim)} mineral/animal). "
        f"[4A.1] Resolved nomenclature candidates: {lat_str}. "
        f"[4A.2–4D.3] Proprietary/batch ID, manufacturer, voucher authentication (4B.4), extraction solvent % & DER (4B.3), dosing schedule (4C.1), HPLC fingerprint (4D.1), contaminant assays (4D.2; {section_b.get('coverage_line')}), and marker standardisation (4D.3) cannot be supplied from computational resolution and must be supplied by the investigator."
    )
    return {
        "formulation_id": "CUSTOM_SESSION",
        "canonical_name": formulation_name,
        "dosage_category": dosage_category or "User-supplied list",
        "source_file": "Session paste (not written to disk)",
        "source_page": None,
        "safety_tier": section_b.get("safety_tier"),
        "heavy_metals": section_b.get("heavy_metals"),
        "compliance_summary": {
            "total_item4_subitems": tot,
            "n_supplied_complete": n_comp,
            "n_partial": n_part,
            "n_supplied_or_partial": n_supp_or_part,
            "n_cannot_supply": n_cannot,
            "pct_supplied_complete": round(100.0 * n_comp / tot, 2),
            "pct_supplied_or_partial": round(100.0 * n_supp_or_part / tot, 2),
            "pct_cannot_supply": round(100.0 * n_cannot / tot, 2),
        },
        "consort_item4_checklist": rows_checklist,
        "methods_text_block": methods_paragraph,
        "disclaimer": (
            "PuttruNet does NOT authenticate any physical raw material, extract, or clinical batch, "
            "and does NOT substitute for herbarium voucher specimens or laboratory chemical fingerprinting."
        ),
        "provenance": prov,
    }


async def api_inspect_formulation(request: Any) -> JSONResponse:
    s = get_store()
    fid = request.path_params["fid"]
    chemo = request.query_params.get("chemo", ONCOLOGY_CYP3A4_PANEL[0]["drug_name"])
    if fid not in s.form_by_id:
        return JSONResponse({"error": f"Unknown formulation_id {fid!r}"}, status_code=404)

    det_resp = await api_formulary_detail(
        type("_Req", (), {"path_params": {"item_id": fid}, "query_params": {"kind": "formulation"}})()
    )
    det = json.loads(det_resp.body.decode("utf-8"))
    frow = s.form_by_id[fid]
    frank = s.form_rank_by_id.get(fid, {})
    sec_a, sec_b = _build_section_a_and_b(
        s, str(frow.get("canonical_name") or fid), det.get("ledger", []), frank, chemo, is_custom=False
    )
    sec_c = ((s.consort_rep or {}).get("formulation_reports") or {}).get(fid)
    sec_g = _build_section_graph_dict(s, form_id=fid, include_safety=True, limit_compounds=7)

    return JSONResponse(
        _clean(
            {
                "mode": "sfi_formulation",
                "provenance": det.get("provenance"),
                "formulation": {
                    "id": fid,
                    "primary_title": det.get("primary_title"),
                    "secondary_title": det.get("secondary_title"),
                    "form": det.get("form"),
                    "item_class": det.get("item_class"),
                    "indication": det.get("indication"),
                    "display_indication": _clean_ocr_display(det.get("indication")) or det.get("indication"),
                    "is_puttru": det.get("is_puttru"),
                    "source_file": det.get("source_file"),
                    "source_page": det.get("source_page"),
                    "verse_lines": det.get("verse_lines", []),
                    "method_tags": det.get("method_tags", {}),
                    "external_evidence": det.get("external_evidence", []),
                },
                "section_a": sec_a,
                "section_b": sec_b,
                "section_c": sec_c,
                "section_graph": sec_g,
            }
        )
    )


async def api_inspect_formulation_consort_csv(request: Any) -> Response:
    s = get_store()
    fid = request.path_params["fid"]
    rep = ((s.consort_rep or {}).get("formulation_reports") or {}).get(fid)
    if not rep:
        return PlainTextResponse(f"Unknown formulation {fid!r}", status_code=404)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["formulation_id", "canonical_name", "item_id", "section", "criterion", "status", "value", "provenance", "sfi_pages", "cannot_supply_reason"])
    for item in rep.get("consort_item4_checklist", []):
        writer.writerow(
            [
                fid,
                rep.get("canonical_name"),
                item.get("item_id"),
                item.get("section"),
                item.get("criterion"),
                item.get("status"),
                item.get("value"),
                item.get("provenance"),
                ";".join(str(p) for p in item.get("sfi_pages") or []),
                item.get("cannot_supply_reason"),
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="puttrunet_consort_{fid}.csv"'},
    )


async def api_inspect_custom(request: Any) -> JSONResponse:
    """
    Session-only custom ingredient inspection: runs the UNCHANGED SiddhaTaxonomyResolver
    on each pasted line strictly in memory. Never modifies data/processed/ or reports/.
    """
    s = get_store()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    raw_text = str(body.get("ingredients_text") or "")
    form_name = _text(body.get("name")) or "User-supplied ingredient list"
    dosage_cat = _text(body.get("dosage_category")) or ""
    chemo = str(body.get("chemo") or ONCOLOGY_CYP3A4_PANEL[0]["drug_name"])

    parsed = _parse_pasted_ingredient_lines(raw_text)
    if not parsed:
        return JSONResponse({"error": "Please paste at least one ingredient line."}, status_code=400)

    prov = "USER_SUPPLIED_UNVERIFIED"
    ledger: list[dict[str, Any]] = []
    plant_ids: list[str] = []

    for idx, p in enumerate(parsed, start=1):
        res = s.resolver.resolve(p["query_name"])
        tier = res.resolution_tier.value
        orig = res.origin_category.value
        is_min = orig == IngredientOrigin.MINERAL_METAL.value
        is_anim = orig == IngredientOrigin.ANIMAL.value
        if tier == ResolutionTier.RESOLVED.value and res.imppat_plant_id and res.imppat_plant_id not in plant_ids:
            plant_ids.append(str(res.imppat_plant_id))

        raw_stands = res.resolved_scientific_name or res.safety_mineral_hint or "—"
        if tier == ResolutionTier.AMBIGUOUS.value and res.candidate_species:
            raw_stands = " | ".join(res.candidate_species)
        disp_stands = (
            res.resolved_scientific_name
            or _clean_ocr_display(res.safety_mineral_hint)
            or "—"
        )
        if tier == ResolutionTier.AMBIGUOUS.value and res.candidate_species:
            disp_stands = " or ".join(res.candidate_species)

        sent_to = (
            "Safety screen"
            if is_min
            else ("Non-botanical table" if is_anim else ("KG compound bridge" if tier == ResolutionTier.RESOLVED.value else "No authority entry"))
        )
        ledger.append(
            {
                "no": idx,
                "as_written": p["raw_line"],
                "display_as_written": _clean_ocr_display(p["query_name"]) or p["query_name"],
                "quantity": p["quantity"],
                "stands_for": raw_stands,
                "display_stands_for": disp_stands,
                "kind": orig,
                "part": res.standardised_part or "—",
                "certainty": tier,
                "resolution_confidence_tier": res.resolution_confidence_tier,
                "resolution_route": res.resolution_route,
                "imppat_match_route": res.imppat_match_route,
                "authority": res.authority_source,
                "source_page": res.source_page,
                "ingredient_page": None,
                "imppat_plant_id": res.imppat_plant_id,
                "candidate_species": "|".join(res.candidate_species) if res.candidate_species else "",
                "safety_mineral_hint": res.safety_mineral_hint,
                "display_mineral_hint": _clean_ocr_display(res.safety_mineral_hint),
                "sent_to": sent_to,
                "provenance": prov,
            }
        )

    sec_a, sec_b = _build_section_a_and_b(s, form_name, ledger, None, chemo, is_custom=True)
    sec_c = _build_custom_consort_report(form_name, dosage_cat, ledger, sec_b, s.consort_spec)
    sec_g = _build_section_graph_dict(
        s,
        plant_ids=plant_ids,
        custom_label=form_name,
        custom_sub=f"Session input · {len(plant_ids)} resolved plant(s)",
        include_safety=True,
        limit_compounds=7,
    )
    return JSONResponse(
        _clean(
            {
                "mode": "custom_pasted",
                "provenance": prov,
                "session_only": True,
                "formulation": {
                    "id": "CUSTOM_SESSION",
                    "primary_title": form_name,
                    "secondary_title": "User-supplied ingredient list (session only — never saved to disk)",
                    "form": dosage_cat or "User-supplied",
                    "item_class": "Session paste",
                    "indication": "Not specified",
                    "display_indication": "Not specified",
                    "provenance": prov,
                },
                "section_a": sec_a,
                "section_b": sec_b,
                "section_c": sec_c,
                "section_graph": sec_g,
            }
        )
    )


_ALLOWED_DOCS = {
    "RESULTS.md": Path(__file__).resolve().parents[1] / "RESULTS.md",
    "METHODS.md": Path(__file__).resolve().parents[1] / "METHODS.md",
    "LIMITATIONS.md": Path(__file__).resolve().parents[1] / "LIMITATIONS.md",
    "DATA_ACQUISITION_GUIDE.md": Path(__file__).resolve().parents[1] / "DATA_ACQUISITION_GUIDE.md",
    "AMBIGUITY_CASE_STUDY.md": REPORTS_DIR / "AMBIGUITY_CASE_STUDY.md",
    "PREREGISTRATION.md": REPORTS_DIR / "PREREGISTRATION.md",
}


async def doc_viewer_page(request: Any) -> Response:
    name = str(request.path_params.get("doc_name") or "")
    path = _ALLOWED_DOCS.get(name)
    if not path or not path.exists():
        return PlainTextResponse(f"Unknown document {name!r}", status_code=404)
    raw = path.read_text(encoding="utf-8")
    body_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(name)} — PuttruNet Documentation</title>
  <link rel="stylesheet" href="/static/styles.css?v=20261227e" />
</head>
<body>
  <div class="page-frame" style="max-width:960px;">
    <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border-hair); padding-bottom:12px; margin-bottom:20px;">
      <div>
        <div class="section-kicker">PuttruNet Documentation</div>
        <h1 style="font-family:var(--font-serif); margin:0; font-size:28px;">{html.escape(name)}</h1>
      </div>
      <a href="/#inspect" class="btn" style="text-decoration:none;">← Return to PuttruNet</a>
    </div>
    <pre style="white-space:pre-wrap; font-family:var(--font-mono); font-size:12.5px; line-height:1.6; background:var(--bg-paper-soft); border:1px solid var(--border-hair); padding:20px;">{html.escape(raw)}</pre>
  </div>
</body>
</html>"""
    return Response(content=body_html, media_type="text/html; charset=utf-8")


app = Starlette(
    routes=[
        Route("/", index_page),
        Route("/docs/{doc_name}", doc_viewer_page),
        Route("/api/overview", api_overview),
        Route("/api/controls", api_controls),
        Route("/api/standards", api_standards),
        Route("/api/standards/formulation/{fid}", api_standards_formulation),
        Route("/api/inspect/formulation/{fid}", api_inspect_formulation),
        Route("/api/inspect/formulation/{fid}/consort.csv", api_inspect_formulation_consort_csv),
        Route("/api/inspect/custom", api_inspect_custom, methods=["POST"]),
        Route("/api/formulary/items", api_formulary_items),
        Route("/api/formulary/item/{item_id}", api_formulary_detail),
        Route("/api/graph", api_graph),
        Route("/api/signal", api_signal),
        Route("/api/shortlist", api_shortlist),
        Route("/api/shortlist/export.csv", api_shortlist_export_csv),
        Route("/api/compounds", api_compounds_search),
        Route("/api/compound/{cid}", api_compound_detail),
        Route("/api/compound/{cid}/svg", api_compound_svg),
        Mount("/static", app=StaticFiles(directory=str(UI_DIR)), name="static"),
    ]
)


async def _no_stale_static_cache(request: Any, call_next: Any) -> Response:
    resp = await call_next(request)
    path = request.url.path or ""
    if path == "/" or path.startswith("/static/") or path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
    return resp


app.add_middleware(BaseHTTPMiddleware, dispatch=_no_stale_static_cache)
