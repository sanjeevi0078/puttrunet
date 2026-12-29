"""Parts 3 & 4 (Golden Path Reframe): Ambiguity Case Study & Structural Blind Spot Audits."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from puttrunet.config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.schemas import Provenance


def run_part3_and_part4_audits(write_outputs: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute verified Part 3 (Kungiliyam, Karuncirakam, and corpus ambiguity exposure) and
    Part 4 (Arsenic formulations exclusion and Macromolecules/Preparations structural gap).
    """
    df_f = pd.read_parquet(PROCESSED_DIR / "formulations.parquet")
    df_e = pd.read_parquet(PROCESSED_DIR / "edges_formulation_ingredient.parquet")
    df_r = pd.read_parquet(PROCESSED_DIR / "ranked_shortlist.parquet")
    df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")
    ppa = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    sd = pd.read_csv(PROCESSED_DIR / "sfi_part1_single_drugs_appendix.tsv", sep="\t", dtype=str).fillna("")
    chem_raw = pd.read_csv(
        RAW_DIR / "imppat3" / "Chemical_Information_IMPPAT_Phytochemicals.tsv",
        sep="\t",
        dtype=str,
        low_memory=False,
    ).fillna("")

    form_name_map = dict(zip(df_f["formulation_id"].astype(str), df_f["canonical_name"].astype(str)))
    form_page_map = dict(zip(df_f["formulation_id"].astype(str), df_f["source_page"].astype(int)))
    form_dosage_map = dict(zip(df_f["formulation_id"].astype(str), df_f["dosage_category"].astype(str)))
    form_ind_map = dict(zip(df_f["formulation_id"].astype(str), df_f["classical_indication"].fillna("").astype(str)))

    # -------------------- PART 3: AMBIGUITY & NOMENCLATURE AUDIT --------------------
    # 3.1 Kungiliyam
    kung_sd = sd[
        sd["tamil_name"].str.contains("kunkil|kungil|kukkil", case=False, regex=True)
        | sd["tamil_aliases"].str.contains("kunkil|kungil|kukkil", case=False, regex=True)
        | sd["scientific_name"].str.contains("Shorea|Pistacia", case=False, regex=True)
    ].to_dict(orient="records")

    kung_form_mask = df_f["canonical_name"].str.contains("KUNKILIY|KUNGILIY|GUNGILIY", case=False, regex=True) | df_f[
        "classical_indication"
    ].fillna("").str.contains("kunkiliy|kungiliy|gungiliy", case=False, regex=True)
    kung_ing_mask = df_e["tamil_name_query"].fillna("").str.contains(
        r"(?:kunkil|kungil|kukkil|kuakil|kufkil|kuikil|venkunk|venkuik)", case=False, regex=True
    )
    kung_form_ids = sorted(
        set(df_f.loc[kung_form_mask, "formulation_id"].astype(str))
        | set(df_e.loc[kung_ing_mask, "formulation_id"].astype(str))
    )
    kung_edges = []
    for row in df_e[kung_ing_mask].to_dict(orient="records"):
        fid = str(row["formulation_id"])
        q = str(row["tamil_name_query"])
        sci = str(row["resolved_scientific_name"]) if pd.notna(row["resolved_scientific_name"]) else None
        sp = int(row["source_page"]) if pd.notna(row["source_page"]) else None
        is_collision = sci == "Cucumis sativus" and not re.search(r"vellari|vellati", q, re.I)
        kung_edges.append(
            {
                "formulation_id": fid,
                "canonical_name": form_name_map.get(fid, ""),
                "formulation_page": form_page_map.get(fid),
                "dosage_category": form_dosage_map.get(fid, ""),
                "tamil_name_query": q,
                "ingredient_page": int(row["ingredient_page"]),
                "resolution_tier": str(row["resolution_tier"]),
                "resolved_scientific_name": sci,
                "authority_source": str(row["authority_source"]),
                "authority_source_page": sp,
                "resolver_collision_flag": is_collision,
                "collision_mechanism": (
                    "First-token color prefix 'Vellai' matched 'Vellati' (Cucumis sativus, p.222) before head noun 'kunkiliyam'"
                    if is_collision
                    else ""
                ),
            }
        )

    # All 17 Cucumis sativus Vellai-prefix collisions across corpus (transparency note)
    vellai_collisions = []
    for row in df_e[df_e["resolved_scientific_name"] == "Cucumis sativus"].to_dict(orient="records"):
        q = str(row["tamil_name_query"] or "")
        if not re.search(r"vellari|vellati", q, re.I):
            fid = str(row["formulation_id"])
            vellai_collisions.append(
                {
                    "formulation_id": fid,
                    "canonical_name": form_name_map.get(fid, ""),
                    "tamil_name_query": q,
                    "ingredient_page": int(row["ingredient_page"]),
                    "false_resolved_species": "Cucumis sativus",
                    "appendix_page": int(row["source_page"]) if pd.notna(row["source_page"]) else None,
                }
            )

    # 3.2 Karuncirakam & all other AMBIGUOUS entries
    amb_sd = sd[sd["scientific_name"].str.contains("|", regex=False)].to_dict(orient="records")
    amb_rows_out = []
    for row in df_e[df_e["resolution_tier"] == "AMBIGUOUS"].to_dict(orient="records"):
        fid = str(row["formulation_id"])
        amb_rows_out.append(
            {
                "formulation_id": fid,
                "canonical_name": form_name_map.get(fid, ""),
                "dosage_category": form_dosage_map.get(fid, ""),
                "tamil_name_query": str(row["tamil_name_query"]),
                "ingredient_page": int(row["ingredient_page"]),
                "resolution_tier": str(row["resolution_tier"]),
                "primary_mapped_species": str(row["resolved_scientific_name"]),
                "candidate_species": str(row["candidate_species"]).split("|"),
                "authority_page": int(row["source_page"]) if pd.notna(row["source_page"]) else None,
            }
        )
    karu_ocr_misses = []
    for row in df_e[
        (df_e["resolution_tier"] == "UNRESOLVED")
        & df_e["tamil_name_query"].fillna("").str.contains(r"karu[ifmn]*[ce][it]r", case=False, regex=True)
    ].to_dict(orient="records"):
        q = str(row["tamil_name_query"])
        if re.search(r"c[it]rak", q, re.I):
            fid = str(row["formulation_id"])
            karu_ocr_misses.append(
                {
                    "formulation_id": fid,
                    "canonical_name": form_name_map.get(fid, ""),
                    "tamil_name_query": q,
                    "ingredient_page": int(row["ingredient_page"]),
                    "resolution_tier": str(row["resolution_tier"]),
                }
            )

    # 3.3 Corpus-wide exposure
    n_forms_total = int(len(df_f))
    n_mentions_total = int(len(df_e))
    f_amb = {str(x) for x in df_e.loc[df_e["resolution_tier"] == "AMBIGUOUS", "formulation_id"]}
    f_unres_all = {str(x) for x in df_e.loc[df_e["resolution_tier"] == "UNRESOLVED", "formulation_id"]}
    f_unres_bot = {
        str(x)
        for x in df_e.loc[
            (df_e["resolution_tier"] == "UNRESOLVED") & (~df_e["origin_category"].isin(["metal_or_mineral", "animal"])),
            "formulation_id",
        ]
    }
    f_exp_all = f_amb | f_unres_all
    f_exp_bot = f_amb | f_unres_bot

    n_min_m = int((df_e["origin_category"] == "metal_or_mineral").sum())
    n_ani_m = int((df_e["origin_category"] == "animal").sum())
    n_bot_elig_m = max(1, n_mentions_total - n_min_m - n_ani_m)
    m_amb = int((df_e["resolution_tier"] == "AMBIGUOUS").sum())
    m_unres_all = int((df_e["resolution_tier"] == "UNRESOLVED").sum())
    m_unres_bot = int(
        ((df_e["resolution_tier"] == "UNRESOLVED") & (~df_e["origin_category"].isin(["metal_or_mineral", "animal"]))).sum()
    )
    m_exp_all = m_amb + m_unres_all
    m_exp_bot = m_amb + m_unres_bot

    part3 = {
        "provenance": Provenance.COMPUTED.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kungiliyam_3_1": {
            "sfi_appendix_entries": kung_sd,
            "sfi_formulations_mentioning_or_containing": [
                {
                    "formulation_id": fid,
                    "canonical_name": form_name_map.get(fid, ""),
                    "source_page": form_page_map.get(fid),
                    "dosage_category": form_dosage_map.get(fid, ""),
                    "indications_verbatim": form_ind_map.get(fid, ""),
                }
                for fid in kung_form_ids
            ],
            "extracted_ingredient_edges": kung_edges,
            "spelling_variants_extracted": sorted({e["tamil_name_query"] for e in kung_edges}),
            "printed_botanical_names_in_sfi_appendix": sorted({str(x["scientific_name"]) for x in kung_sd}),
            "vellai_prefix_cucumis_collisions_corpus_wide": vellai_collisions,
        },
        "karuncirakam_and_all_ambiguous_3_2": {
            "appendix_multi_species_entries": amb_sd,
            "all_ambiguous_ingredient_edges": amb_rows_out,
            "n_ambiguous_edges": len(amb_rows_out),
            "n_distinct_ambiguous_names_in_appendix": len(amb_sd),
            "karuncirakam_ocr_variant_unresolved_edges": karu_ocr_misses,
        },
        "corpus_ambiguity_exposure_3_3": {
            "n_formulations_total": n_forms_total,
            "n_mentions_total": n_mentions_total,
            "n_formulations_with_at_least_one_ambiguous": len(f_amb),
            "pct_formulations_with_ambiguous": round(100.0 * len(f_amb) / n_forms_total, 2),
            "n_formulations_with_at_least_one_unresolved_all_origins": len(f_unres_all),
            "n_formulations_with_at_least_one_ambiguous_or_unresolved_all": len(f_exp_all),
            "pct_formulations_exposed_all_origins": round(100.0 * len(f_exp_all) / n_forms_total, 2),
            "n_formulations_with_ambiguous_or_botanical_unresolved": len(f_exp_bot),
            "pct_formulations_exposed_botanical_only": round(100.0 * len(f_exp_bot) / n_forms_total, 2),
            "mentions_ambiguous": m_amb,
            "mentions_unresolved_all_origins": m_unres_all,
            "mentions_ambiguous_or_unresolved_all": m_exp_all,
            "pct_mentions_exposed_all_origins": round(100.0 * m_exp_all / n_mentions_total, 2),
            "mentions_unresolved_botanical_only": m_unres_bot,
            "mentions_ambiguous_or_unresolved_botanical_only": m_exp_bot,
            "pct_mentions_exposed_botanical_only_over_2197": round(100.0 * m_exp_bot / n_mentions_total, 2),
            "botanical_eligible_mentions_denominator": n_bot_elig_m,
            "pct_mentions_exposed_botanical_only_over_bot_eligible": round(100.0 * m_exp_bot / n_bot_elig_m, 2),
        },
    }

    # -------------------- PART 4: STRUCTURAL BLIND SPOTS --------------------
    # 4.1 Arsenic
    as_mask = df_r["heavy_metals"].fillna("").str.contains(r"\bAs\b", regex=True)
    as_df = df_r[as_mask].copy()
    arsenic_rows = []
    for row in as_df.to_dict(orient="records"):
        fid = str(row["formulation_id"])
        sr = row.get("shortlist_rank")
        eff = row.get("efficacy_score")
        prio = row.get("puttrunet_priority_score")
        arsenic_rows.append(
            {
                "formulation_id": fid,
                "canonical_name": str(row["canonical_name"]),
                "source_page": form_page_map.get(fid),
                "dosage_category": str(row["dosage_category"]),
                "evaluation_status": str(row["evaluation_status"]),
                "heavy_metals": str(row["heavy_metals"]),
                "has_critical_heavy_metal": bool(row["has_critical_heavy_metal"]),
                "safety_score": float(row["safety_score"]),
                "safety_tier": str(row["safety_tier"]),
                "efficacy_score": round(float(eff), 4) if eff is not None and pd.notna(eff) else None,
                "puttrunet_priority_score": round(float(prio), 4) if prio is not None and pd.notna(prio) else None,
                "shortlist_rank": int(sr) if sr is not None and pd.notna(sr) else None,
            }
        )

    # 4.2 Macromolecules & Preparation-Stage Gap
    raw_unparsable = 0
    raw_mws: list[float] = []
    for smi in chem_raw["Canonical_SMILES"]:
        s = str(smi).strip()
        if not s:
            raw_unparsable += 1
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            raw_unparsable += 1
            continue
        raw_mws.append(float(Descriptors.MolWt(m)))

    sid_ids = {str(x) for x in ppa["IMPPAT_Phytochemical_identifier"].astype(str)}
    df_sid = df_phy[df_phy["imppat_phy_id"].astype(str).isin(sid_ids)].copy()
    df_sid["mw"] = [float(Descriptors.MolWt(Chem.MolFromSmiles(str(s)))) for s in df_sid["canonical_smiles"]]

    is_min_anim = df_e["origin_category"].isin(["metal_or_mineral", "animal"])
    is_strict_prep = df_e["tamil_name_query"].fillna("").str.contains(
        r"(?:caru|ciru|cru|kutinir|enney|ennai|ennay|tailam|parpam|centuram|centoram|kattu|kalanku|patankam|karuppu|campal|tinir|tiravakam|ilakam|kulampu)\b",
        case=False,
        regex=True,
    )
    is_prep_or_vehicle = is_min_anim | df_e["tamil_name_query"].fillna("").str.contains(
        r"(?:caru|ciru|cru|kutinir|enney|ennai|ennay|tailam|parpam|centuram|centoram|kattu|kalanku|patankam|karuppu|campal|iraca|tinir|tiravakam|ilakam|venney|kulampu|ney|pal|mor|ten|vellam|carkkarai)\b",
        case=False,
        regex=True,
    )

    part4 = {
        "provenance": Provenance.COMPUTED.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "arsenic_4_1": {
            "n_arsenic_formulations_total": len(arsenic_rows),
            "n_evaluated": sum(1 for r in arsenic_rows if r["evaluation_status"] == "EVALUATED"),
            "n_not_evaluable_no_resolved_plants": sum(
                1 for r in arsenic_rows if r["evaluation_status"] == "NOT_EVALUABLE_NO_RESOLVED_PLANTS"
            ),
            "n_classed_critical_heavy_metal": sum(1 for r in arsenic_rows if r["has_critical_heavy_metal"]),
            "n_safety_tier_high_risk_restricted": sum(
                1 for r in arsenic_rows if r["safety_tier"] == "HIGH_RISK_RESTRICTED"
            ),
            "highest_priority_score_among_arsenic": max(
                (r["puttrunet_priority_score"] for r in arsenic_rows if r["puttrunet_priority_score"] is not None),
                default=None,
            ),
            "highest_rank_among_arsenic": min(
                (r["shortlist_rank"] for r in arsenic_rows if r["shortlist_rank"] is not None),
                default=None,
            ),
            "n_with_zero_priority_score": sum(
                1 for r in arsenic_rows if r["puttrunet_priority_score"] == 0.0
            ),
            "arsenic_formulations": arsenic_rows,
        },
        "macromolecules_and_preparations_4_2": {
            "imppat_raw_chemicals": int(len(chem_raw)),
            "imppat_unparsable_or_missing_smiles": raw_unparsable,
            "imppat_raw_mw_gt_500_da": int(sum(m > 500.0 for m in raw_mws)),
            "imppat_raw_mw_gt_900_da": int(sum(m > 900.0 for m in raw_mws)),
            "imppat_raw_mw_gt_1000_da": int(sum(m > 1000.0 for m in raw_mws)),
            "imppat_raw_mw_gt_1500_da": int(sum(m > 1500.0 for m in raw_mws)),
            "imppat_raw_max_mw_da": round(float(max(raw_mws)), 2),
            "curated_siddha_chemicals": int(len(df_sid)),
            "siddha_mw_gt_500_da": int((df_sid["mw"] > 500.0).sum()),
            "siddha_mw_gt_900_da": int((df_sid["mw"] > 900.0).sum()),
            "siddha_mw_gt_1000_da": int((df_sid["mw"] > 1000.0).sum()),
            "siddha_mw_gt_1500_da": int((df_sid["mw"] > 1500.0).sum()),
            "siddha_mw_max_da": round(float(df_sid["mw"].max()), 2),
            "siddha_max_mw_compound": df_sid.loc[df_sid["mw"].idxmax(), "chemical_name"],
            "siddha_mw_gt_500_in_ad_frac": round(float(df_sid.loc[df_sid["mw"] > 500.0, "in_applicability_domain"].mean()), 4),
            "siddha_mw_gt_900_in_ad_frac": round(float(df_sid.loc[df_sid["mw"] > 900.0, "in_applicability_domain"].mean()), 4),
            "sfi_formulations_total": n_forms_total,
            "sfi_formulations_with_base_vehicle_extraction": int(df_f["method_base_vehicle"].notna().sum()),
            "sfi_formulations_with_calcined_inorganic_forms": int(
                df_f["dosage_category"].isin(["Parpam", "Centuram", "Cunnam", "Patankam", "Karuppu", "Kalanku"]).sum()
            ),
            "sfi_ingredients_strict_processed_extract_calcined_oil": int(is_strict_prep.sum()),
            "sfi_ingredients_strict_prep_pct": round(100.0 * float(is_strict_prep.sum()) / n_mentions_total, 2),
            "sfi_ingredients_non_crude_prep_vehicle_or_mineral_animal": int(is_prep_or_vehicle.sum()),
            "sfi_ingredients_non_crude_pct": round(100.0 * float(is_prep_or_vehicle.sum()) / n_mentions_total, 2),
        },
    }

    if write_outputs:
        (REPORTS_DIR / "ambiguity_case_study.json").write_text(json.dumps(part3, indent=2), encoding="utf-8")
        (REPORTS_DIR / "structural_blind_spots.json").write_text(json.dumps(part4, indent=2), encoding="utf-8")
    return part3, part4
