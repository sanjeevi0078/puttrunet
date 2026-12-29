"""
PuttruNet Knowledge Graph Construction & Dual-Backend Export Engine
(DuckDB + Parquet + NetworkX + Deterministic Neo4j CSV/Cypher Bundle).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from puttrunet.chem import standardize_smiles
from puttrunet.config import (
    DUCKDB_PATH,
    NEO4J_DIR,
    NPACT_ACTIVE_CUTOFF_UM,
    NPACT_POTENT_CUTOFF_UM,
    PROCESSED_DIR,
    RAW_DIR,
)
from puttrunet.safety import SCHEDULE_E1_AND_TOXIC_PLANTS, detect_phytotoxin_alerts
from puttrunet.schemas import Provenance
from puttrunet.taxonomy_resolver import SiddhaTaxonomyResolver, standardise_plant_part

CULTURE_ARTIFACT_PLANT_PARTS: frozenset[str] = frozenset({"plant cells/culture"})


def filter_imppat_culture_artifacts(
    ppa_df: pd.DataFrame,
    siddha_plant_ids: set[str] | None = None,
    phy_name_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude tissue-culture / cell-suspension feeding artifacts (`Plant_part == 'plant cells/culture'`).

    Heterologous or precursor-fed cell-suspension assays in IMPPAT 3.0 introduce cross-species
    contaminants (e.g., Tripterygium diterpenes Triptolide/Triptonide and halogenated akuammicines
    filed under Catharanthus roseus). Removing them prevents culture artifacts from distorting
    whole-plant composition profiles while logging full edge and plant impact.
    """
    raw_parts = ppa_df["Plant_part"].astype(str).str.strip().str.lower()
    is_culture = raw_parts.isin(CULTURE_ARTIFACT_PLANT_PARTS)
    clean_df = ppa_df[~is_culture].copy()

    raw_total = int(len(ppa_df))
    rem_total = int(is_culture.sum())
    audit: dict[str, Any] = {
        "provenance": Provenance.COMPUTED.value,
        "excluded_plant_parts": sorted(CULTURE_ARTIFACT_PLANT_PARTS),
        "full_imppat": {
            "raw_edges": raw_total,
            "culture_edges_removed": rem_total,
            "clean_edges": int(len(clean_df)),
            "culture_edge_fraction": round(rem_total / max(1, raw_total), 6),
        },
    }

    if siddha_plant_ids is not None:
        in_sid = ppa_df["Plant_identifier"].isin(siddha_plant_ids)
        sid_raw = ppa_df[in_sid]
        sid_cul = ppa_df[in_sid & is_culture]
        sid_clean = ppa_df[in_sid & (~is_culture)]

        clean_pairs = set(zip(sid_clean["Plant_identifier"], sid_clean["IMPPAT_Phytochemical_identifier"]))
        excl_rows = [
            r
            for r in sid_cul.itertuples(index=False)
            if (r.Plant_identifier, r.IMPPAT_Phytochemical_identifier) not in clean_pairs
        ]
        sid_cul_excl = pd.DataFrame(excl_rows) if excl_rows else sid_cul.iloc[:0]
        cids_before = set(sid_raw["IMPPAT_Phytochemical_identifier"])
        cids_after = set(sid_clean["IMPPAT_Phytochemical_identifier"])
        pids_before = set(sid_raw["Plant_identifier"])
        pids_after = set(sid_clean["Plant_identifier"])

        top_affected = []
        if not sid_cul_excl.empty:
            for plant_nm, cnt in sid_cul_excl["Indian_Medicinal_plant"].value_counts().head(15).items():
                top_affected.append({"plant": str(plant_nm), "culture_only_compounds_removed": int(cnt)})

        cath_sample: list[dict[str, str]] = []
        if not sid_cul_excl.empty:
            cath_df = sid_cul_excl[sid_cul_excl["Indian_Medicinal_plant"] == "Catharanthus roseus"]
            for r in cath_df.head(20).itertuples(index=False):
                cid = str(r.IMPPAT_Phytochemical_identifier)
                cath_sample.append(
                    {
                        "imppat_phy_id": cid,
                        "chemical_name": (phy_name_map or {}).get(cid, cid),
                        "plant_part": str(r.Plant_part),
                        "reference_identifier": str(getattr(r, "Reference_identifier", "")),
                    }
                )

        audit["siddha_subset"] = {
            "raw_edges": int(len(sid_raw)),
            "culture_edges_removed": int(len(sid_cul)),
            "clean_edges": int(len(sid_clean)),
            "plants_with_culture_edges": int(sid_cul["Plant_identifier"].nunique()),
            "exclusive_plant_phy_pairs_removed": int(len(sid_cul_excl)),
            "unique_compounds_before": int(len(cids_before)),
            "unique_compounds_after": int(len(cids_after)),
            "culture_only_compounds_removed": int(len(cids_before - cids_after)),
            "plants_with_chemistry_before": int(len(pids_before)),
            "plants_with_chemistry_after": int(len(pids_after)),
            "plants_losing_all_chemistry": int(len(pids_before - pids_after)),
            "top_affected_plants": top_affected,
            "catharanthus_roseus_culture_only_sample": cath_sample,
        }

    return clean_df, audit

# Strict organ-specific & clinical neoplasm terms in IMPPAT 3.0 Therapeutic_use
ORGAN_NEOPLASM_PATTERNS: tuple[str, ...] = (
    "breast neoplasms",
    "stomach neoplasms",
    "abdominal neoplasms",
    "uterine neoplasms",
    "uterine cervical neoplasms",
    "mouth neoplasms",
    "colonic neoplasms",
    "skin neoplasms",
    "lung neoplasms",
    "nasopharyngeal neoplasms",
    "prostate cancer",
    "liver neoplasms",
    "ovarian neoplasms",
    "testicular neoplasms",
    "brain neoplasms",
    "esophageal neoplasms",
    "urinary bladder neoplasms",
    "gastrointestinal neoplasms",
    "duodenal neoplasms",
    "splenic neoplasms",
    "lip neoplasms",
    "nose neoplasms",
    "neoplasms, glandular and epithelial",
    "adenocarcinoma",
    "osteosarcoma",
    "sarcoma",
    "leukemia",
    "lymphoma",
    "melanoma",
    "wilms tumor",
)


def parse_npact_potency_to_um(raw_val: str, mol_wt: float | None) -> tuple[float | None, bool]:
    """
    Parse raw NPACT inhibitory string (e.g., '4.5 µg/ml', '4 µM', '>40 µM', '120 nM')
    into (micromolar_value, is_uncensored_or_less_equal).

    Right-censored strings ('>10 µM', '>=50 µg/ml') return is_uncensored=False so they
    are NEVER misclassified as active hits.
    """
    if not raw_val or not isinstance(raw_val, str):
        return None, False
    s = raw_val.strip()
    if not s or s == "-" or s.lower() in {"na", "n.a.", "nd", "inactive"}:
        return None, False
    # Exclude IC90-only annotations if explicitly marked IC90
    if "ic90" in s.lower():
        return None, False

    s_norm = s.replace("µ", "u").replace("μ", "u").replace(",", "")
    is_right_censored = bool(re.match(r"^\s*>", s_norm))

    m = re.search(
        r"([<>~=\s]*)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(pm|nm|um|mm|m|pg/ml|ng/ml|ug/ml|mg/ml)\b",
        s_norm,
        re.IGNORECASE,
    )
    if not m:
        return None, False

    val = float(m.group(2))
    unit = m.group(3).lower()
    if val <= 0:
        return None, False

    if unit == "pm":
        um = val * 1e-6
    elif unit == "nm":
        um = val * 1e-3
    elif unit == "um":
        um = val
    elif unit == "mm":
        um = val * 1e3
    elif unit == "m":
        um = val * 1e6
    elif unit in {"pg/ml", "ng/ml", "ug/ml", "mg/ml"}:
        if not mol_wt or mol_wt <= 10.0:
            return None, False
        # 1 ug/mL = 1 mg/L; uM = (ug/mL * 1000) / MW
        if unit == "pg/ml":
            ug_ml = val * 1e-6
        elif unit == "ng/ml":
            ug_ml = val * 1e-3
        elif unit == "ug/ml":
            ug_ml = val
        else:  # mg/ml
            ug_ml = val * 1e3
        um = (ug_ml * 1000.0) / mol_wt
    else:
        return None, False

    return round(float(um), 6), (not is_right_censored)


def build_canonical_phytochemical_table() -> pd.DataFrame:
    """Standardize all 18,314 IMPPAT 3.0 phytochemicals via RDKit and compute structural/toxin flags."""
    out_parquet = PROCESSED_DIR / "phytochemicals_canonical.parquet"
    if out_parquet.exists():
        cached = pd.read_parquet(out_parquet)
        if "provenance" not in cached.columns:
            cached["provenance"] = Provenance.PUBLIC_DATABASE.value
        cached["phytotoxin_alerts"] = cached["canonical_smiles"].fillna("").map(
            lambda s: "|".join(detect_phytotoxin_alerts(str(s)))
        )
        cached.to_parquet(out_parquet, index=False)
        return cached

    chem_tsv = RAW_DIR / "imppat3" / "Chemical_Information_IMPPAT_Phytochemicals.tsv"
    df_raw = pd.read_csv(chem_tsv, sep="\t", dtype=str).fillna("")

    records: list[dict[str, Any]] = []
    for row in df_raw.itertuples(index=False):
        phy_id = getattr(row, "IMPPAT_Phytochemical_identifier")
        smi = getattr(row, "Canonical_SMILES")
        raw_ik = getattr(row, "InChIKey")
        std = standardize_smiles(smi, strip_salts=True)
        phyto_tox = detect_phytotoxin_alerts(std.canonical_smiles if std else smi)

        if std is not None:
            records.append(
                {
                    "imppat_phy_id": phy_id,
                    "chemical_name": row[2],  # Phytochemical name_standardised
                    "pubchem_cid": getattr(row, "Pubchem_CID"),
                    "chembl_id": getattr(row, "ChEMBL"),
                    "canonical_smiles": std.canonical_smiles,
                    "inchikey": std.inchikey,
                    "inchikey14": std.inchikey14,
                    "murcko_scaffold": std.murcko_scaffold,
                    "mw": std.mw,
                    "logp": std.logp,
                    "tpsa": std.tpsa,
                    "hbd": std.hbd,
                    "hba": std.hba,
                    "rot_bonds": std.rot_bonds,
                    "ring_count": std.ring_count,
                    "fsp3": std.fsp3,
                    "qed": std.qed,
                    "lipinski_violations": std.lipinski_violations,
                    "veber_pass": std.veber_pass,
                    "pains_alert": std.pains_alert,
                    "brenk_alert": std.brenk_alert,
                    "phytotoxin_alerts": "|".join(phyto_tox),
                    "heavy_metal_atoms": std.heavy_metal_atoms,
                    "rdkit_valid": True,
                }
            )
        else:
            records.append(
                {
                    "imppat_phy_id": phy_id,
                    "chemical_name": row[2],
                    "pubchem_cid": getattr(row, "Pubchem_CID"),
                    "chembl_id": getattr(row, "ChEMBL"),
                    "canonical_smiles": smi,
                    "inchikey": raw_ik,
                    "inchikey14": raw_ik[:14] if len(raw_ik) >= 14 else "",
                    "murcko_scaffold": "",
                    "mw": np.nan,
                    "logp": np.nan,
                    "tpsa": np.nan,
                    "hbd": 0,
                    "hba": 0,
                    "rot_bonds": 0,
                    "ring_count": 0,
                    "fsp3": 0.0,
                    "qed": 0.0,
                    "lipinski_violations": 0,
                    "veber_pass": False,
                    "pains_alert": "",
                    "brenk_alert": "",
                    "phytotoxin_alerts": "",
                    "heavy_metal_atoms": "",
                    "rdkit_valid": False,
                }
            )

    df_out = pd.DataFrame(records)
    df_out["provenance"] = Provenance.PUBLIC_DATABASE.value
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_parquet, index=False)
    return df_out


def build_npact_measured_activity_table(df_phy: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize NPACT compounds & cell-line potencies to micromolar (uM) and link
    to IMPPAT 3.0 phytochemicals via exact InChIKey (27-char) or connectivity InChIKey14.
    """
    out_parquet = PROCESSED_DIR / "npact_standardized.parquet"
    comp_tsv = RAW_DIR / "npact" / "npact_compounds.tsv"
    act_tsv = RAW_DIR / "npact" / "npact_activities.tsv"

    df_c = pd.read_csv(comp_tsv, sep="\t", dtype=str).fillna("")
    df_a = pd.read_csv(act_tsv, sep="\t", dtype=str).fillna("")

    mw_map: dict[str, float] = {}
    ik_map: dict[str, str] = {}
    ik14_map: dict[str, str] = {}

    for row in df_c.itertuples(index=False):
        nid = row.npact_id
        std = standardize_smiles(row.smiles, strip_salts=True)
        if std is not None:
            mw_map[nid] = std.mw
            ik_map[nid] = std.inchikey
            ik14_map[nid] = std.inchikey14
        elif row.inchikey and len(row.inchikey) >= 14:
            ik_map[nid] = row.inchikey
            ik14_map[nid] = row.inchikey[:14]

    # Aggregate best uncensored molar potency per NPACT compound
    potencies_by_id: dict[str, list[float]] = {}
    cancers_by_id: dict[str, set[str]] = {}
    cells_10um_by_id: dict[str, set[str]] = {}
    cells_1um_by_id: dict[str, set[str]] = {}

    for row in df_a.itertuples(index=False):
        nid = row.npact_id
        mw = mw_map.get(nid)
        row_ums: list[float] = []
        for raw_field in (row.ic50_raw, row.gi50_raw, row.ec50_raw, row.ed50_raw):
            um, uncensored = parse_npact_potency_to_um(raw_field, mw)
            if uncensored and um is not None:
                row_ums.append(um)
        if row_ums:
            best_row_um = min(row_ums)
            potencies_by_id.setdefault(nid, []).append(best_row_um)
            if best_row_um <= NPACT_ACTIVE_CUTOFF_UM:
                if row.cancer_type and row.cancer_type != "-":
                    cancers_by_id.setdefault(nid, set()).add(row.cancer_type)
                if row.cell_line and row.cell_line != "-":
                    cells_10um_by_id.setdefault(nid, set()).add(row.cell_line)
            if best_row_um <= NPACT_POTENT_CUTOFF_UM and row.cell_line and row.cell_line != "-":
                cells_1um_by_id.setdefault(nid, set()).add(row.cell_line)

    rows_out: list[dict[str, Any]] = []
    for row in df_c.itertuples(index=False):
        nid = row.npact_id
        pots = potencies_by_id.get(nid, [])
        best_um = float(min(pots)) if pots else np.nan
        med_um = float(np.median(pots)) if pots else np.nan
        in_vivo = row.in_vivo_activity.strip().lower() == "yes"
        active_10um = bool((not np.isnan(best_um) and best_um <= NPACT_ACTIVE_CUTOFF_UM) or in_vivo)
        potent_1um = bool(not np.isnan(best_um) and best_um <= NPACT_POTENT_CUTOFF_UM)

        rows_out.append(
            {
                "npact_id": nid,
                "compound_name": row.compound_name,
                "pubchem_cid": row.pubchem_cid,
                "chemical_class": row.chemical_class,
                "inchikey": ik_map.get(nid, ""),
                "inchikey14": ik14_map.get(nid, ""),
                "in_vivo_active": in_vivo,
                "best_potency_um": best_um,
                "median_potency_um": med_um,
                "n_active_cell_lines_10um": len(cells_10um_by_id.get(nid, set())),
                "n_potent_cell_lines_1um": len(cells_1um_by_id.get(nid, set())),
                "active_cancer_types": "|".join(sorted(cancers_by_id.get(nid, set()))),
                "npact_targets": row.targets,
                "npact_active_10um": active_10um,
                "npact_potent_1um": potent_1um,
            }
        )

    df_npact = pd.DataFrame(rows_out)
    df_npact["provenance"] = Provenance.PUBLIC_DATABASE.value
    df_npact.to_parquet(out_parquet, index=False)
    return df_npact


def attach_npact_to_phytochemicals(df_phy: pd.DataFrame, df_npact: pd.DataFrame) -> pd.DataFrame:
    """Link NPACT measured activity onto IMPPAT phytochemicals via InChIKey27 then InChIKey14."""
    valid_npact = df_npact[df_npact["inchikey14"] != ""].copy()
    valid_npact = valid_npact.sort_values(
        by=["npact_active_10um", "best_potency_um"],
        ascending=[False, True],
        na_position="last",
    )

    by_ik27 = valid_npact[valid_npact["inchikey"] != ""].drop_duplicates("inchikey").set_index("inchikey")
    by_ik14 = valid_npact.drop_duplicates("inchikey14").set_index("inchikey14")

    matched_nid: list[str] = []
    match_type: list[str] = []
    best_um: list[float] = []
    active_10: list[bool] = []
    potent_1: list[bool] = []
    cancers: list[str] = []

    for row in df_phy.itertuples(index=False):
        ik = row.inchikey
        ik14 = row.inchikey14
        if ik and ik in by_ik27.index:
            rec = by_ik27.loc[ik]
            matched_nid.append(str(rec["npact_id"]))
            match_type.append("exact_inchikey27")
            best_um.append(float(rec["best_potency_um"]) if pd.notna(rec["best_potency_um"]) else np.nan)
            active_10.append(bool(rec["npact_active_10um"]))
            potent_1.append(bool(rec["npact_potent_1um"]))
            cancers.append(str(rec["active_cancer_types"]))
        elif ik14 and ik14 in by_ik14.index:
            rec = by_ik14.loc[ik14]
            matched_nid.append(str(rec["npact_id"]))
            match_type.append("connectivity_inchikey14")
            best_um.append(float(rec["best_potency_um"]) if pd.notna(rec["best_potency_um"]) else np.nan)
            active_10.append(bool(rec["npact_active_10um"]))
            potent_1.append(bool(rec["npact_potent_1um"]))
            cancers.append(str(rec["active_cancer_types"]))
        else:
            matched_nid.append("")
            match_type.append("")
            best_um.append(np.nan)
            active_10.append(False)
            potent_1.append(False)
            cancers.append("")

    out = df_phy.copy()
    out["npact_id"] = matched_nid
    out["npact_match_tier"] = match_type
    out["npact_best_potency_um"] = best_um
    out["npact_active_10um"] = active_10
    out["npact_potent_1um"] = potent_1
    out["npact_cancer_types"] = cancers
    return out


def build_siddha_plants_master(pubmed_tsv: Path | None = None) -> pd.DataFrame:
    """
    Construct the 1,151 Siddha plant table from IMPPAT 3.0 with:
      - Strict Organ-Specific Neoplasm indications vs Broad Neoplasm/Antineoplastic indications
      - Phytochemical degree & plant-part coverage
      - Schedule E(1) statutory safety status
      - Live NCBI PubMed total & cancer citation counts (literature-bias covariate)
    """
    plants_df = pd.read_csv(RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv", sep="\t", dtype=str).fillna("")
    siddha_df = plants_df[plants_df["System_of_Medicine"].str.contains("Siddha")].copy()

    tu_df = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_TherapeuticUse_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    stu = tu_df[tu_df["IMPPAT_Plant_identifier"].isin(set(siddha_df["Plant_identifier"]))].copy()
    stu["tu_low"] = stu["Therapeutic_use"].str.lower().str.strip()

    strict_ids: set[str] = set()
    broad_ids: set[str] = set()
    cancer_terms_map: dict[str, set[str]] = {}
    all_uses_count: dict[str, int] = stu.groupby("IMPPAT_Plant_identifier")["Therapeutic_use"].nunique().to_dict()

    for row in stu.itertuples(index=False):
        pid = row.IMPPAT_Plant_identifier
        t = row.tu_low
        is_organ_neoplasm = any(pat in t for pat in ORGAN_NEOPLASM_PATTERNS)
        is_broad_neoplasm = is_organ_neoplasm or any(
            w in t for w in ("neoplasms", "antineoplastic", "anticancer", "antitumor", "carcinoma", "tumor", "tumour")
        )
        if is_organ_neoplasm:
            strict_ids.add(pid)
            cancer_terms_map.setdefault(pid, set()).add(row.Therapeutic_use)
        if is_broad_neoplasm:
            broad_ids.add(pid)
            cancer_terms_map.setdefault(pid, set()).add(row.Therapeutic_use)

    # Plant -> phytochemical counts (excluding tissue-culture / cell-suspension artifacts)
    ppa_raw = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    ppa_df, _ = filter_imppat_culture_artifacts(ppa_raw)
    phy_counts = (
        ppa_df[ppa_df["Plant_identifier"].isin(set(siddha_df["Plant_identifier"]))]
        .groupby("Plant_identifier")["IMPPAT_Phytochemical_identifier"]
        .nunique()
        .to_dict()
    )

    pm_path = pubmed_tsv or (RAW_DIR / "imppat3" / "Siddha_Plants_PubMed_Counts.tsv")
    if not pm_path.exists():
        raise FileNotFoundError(
            f"Missing required PubMed covariate file: {pm_path}. "
            "Run `scripts/fetch_public_datasets.py --pubmed-only` to generate live NCBI E-utilities counts."
        )

    pm_df = pd.read_csv(pm_path, sep="\t", dtype=str, keep_default_na=True).fillna({"plant_id": ""})
    required_pm_cols = {"plant_id", "pubmed_total_count", "pubmed_cancer_count", "pubmed_count_is_live", "imppat_reference_count"}
    missing_pm_cols = required_pm_cols - set(pm_df.columns)
    if missing_pm_cols:
        raise ValueError(
            f"{pm_path} is missing required columns {sorted(missing_pm_cols)}; "
            "re-fetch via `scripts/fetch_public_datasets.py --pubmed-only --reset-pubmed-ckpt`."
        )

    def _parse_bool(val: object) -> bool:
        if pd.isna(val):
            return False
        return str(val).strip().lower() in {"true", "1", "yes"}

    def _parse_opt_int(val: object) -> int | None:
        if pd.isna(val):
            return None
        s = str(val).strip()
        if not s:
            return None
        return int(float(s))

    pm_live: dict[str, bool] = {}
    pm_total: dict[str, int | None] = {}
    pm_cancer: dict[str, int | None] = {}
    pm_imppat_ref: dict[str, int | None] = {}
    for r in pm_df.itertuples(index=False):
        pid_key = str(r.plant_id).strip()
        is_live = _parse_bool(r.pubmed_count_is_live)
        pm_live[pid_key] = is_live
        pm_total[pid_key] = _parse_opt_int(r.pubmed_total_count) if is_live else None
        pm_cancer[pid_key] = _parse_opt_int(r.pubmed_cancer_count) if is_live else None
        pm_imppat_ref[pid_key] = _parse_opt_int(r.imppat_reference_count)

    siddha_df = siddha_df.rename(
        columns={
            "Plant_identifier": "plant_id",
            "Indian_Medicinal_plant": "scientific_name",
            "Synonymous names": "synonyms",
            "Family": "family",
            "Common_name": "common_name",
            "IUCN_Red_List_Category": "iucn_status",
            "System_of_Medicine": "systems_of_medicine",
        }
    )
    siddha_df["n_phytochemicals"] = siddha_df["plant_id"].map(lambda x: int(phy_counts.get(x, 0)))
    siddha_df["n_therapeutic_uses"] = siddha_df["plant_id"].map(lambda x: int(all_uses_count.get(x, 0)))
    siddha_df["cancer_indicated_strict"] = siddha_df["plant_id"].isin(strict_ids)
    siddha_df["cancer_indicated_broad"] = siddha_df["plant_id"].isin(broad_ids)
    siddha_df["cancer_therapeutic_terms"] = siddha_df["plant_id"].map(
        lambda x: "|".join(sorted(cancer_terms_map.get(x, set())))
    )
    siddha_df["schedule_e1_severity"] = siddha_df["scientific_name"].map(
        lambda s: SCHEDULE_E1_AND_TOXIC_PLANTS.get(s, {}).get("severity", "")
    )
    siddha_df["pubmed_count_is_live"] = siddha_df["plant_id"].map(lambda x: bool(pm_live.get(x, False))).astype(bool)
    siddha_df["pubmed_total_count"] = pd.Series(
        [pm_total.get(x, None) for x in siddha_df["plant_id"]], index=siddha_df.index, dtype="Int64"
    )
    siddha_df["pubmed_cancer_count"] = pd.Series(
        [pm_cancer.get(x, None) for x in siddha_df["plant_id"]], index=siddha_df.index, dtype="Int64"
    )
    siddha_df["imppat_reference_count"] = pd.Series(
        [pm_imppat_ref.get(x, None) for x in siddha_df["plant_id"]], index=siddha_df.index, dtype="Int64"
    )
    siddha_df["log1p_pubmed_total"] = siddha_df["pubmed_total_count"].map(
        lambda v: float(np.log1p(float(v))) if pd.notna(v) else np.nan
    ).astype(float)
    siddha_df["provenance"] = Provenance.COMPUTED.value

    return siddha_df


def build_duckdb_and_neo4j_kg(
    df_plants: pd.DataFrame,
    df_phy: pd.DataFrame,
    df_formulations: pd.DataFrame,
    df_form_ing: pd.DataFrame,
) -> dict[str, int]:
    """
    Materialize the full PuttruNet Knowledge Graph into DuckDB (`puttrunet.duckdb`)
    and export Neo4j `LOAD CSV` / `neo4j-admin` compatible node & relationship tables.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    NEO4J_DIR.mkdir(parents=True, exist_ok=True)

    ppa_raw = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    ppa_df, _ = filter_imppat_culture_artifacts(ppa_raw)
    ppa_siddha = ppa_df[ppa_df["Plant_identifier"].isin(set(df_plants["plant_id"]))].copy()
    ppa_siddha["plant_part_std"] = ppa_siddha["Plant_part"].map(lambda p: standardise_plant_part(p) or "unspecified")
    ppa_siddha["provenance"] = Provenance.PUBLIC_DATABASE.value

    tgt_df = pd.read_csv(
        RAW_DIR / "imppat3" / "Target_IMPPAT_Phytochemicals.tsv", sep="\t", dtype=str
    ).fillna("")
    siddha_phy_ids = set(ppa_siddha["IMPPAT_Phytochemical_identifier"])
    tgt_siddha = tgt_df[tgt_df["IMPPAT_Phytochemical_identifier"].isin(siddha_phy_ids)].copy()
    tgt_siddha["provenance"] = Provenance.PUBLIC_DATABASE.value

    if "provenance" not in df_plants.columns:
        df_plants["provenance"] = Provenance.COMPUTED.value
    if "provenance" not in df_phy.columns:
        df_phy["provenance"] = Provenance.COMPUTED.value
    if "provenance" not in df_formulations.columns:
        df_formulations["provenance"] = Provenance.PRIMARY_SOURCE_VERIFIED.value
    if "provenance" not in df_form_ing.columns:
        df_form_ing["provenance"] = Provenance.PRIMARY_SOURCE_VERIFIED.value

    for name, frame in [("formulations", df_formulations), ("edges_formulation_ingredient", df_form_ing)]:
        if not frame.empty and (frame["provenance"] == Provenance.UNVERIFIED_LLM.value).any():
            raise ValueError(
                f"Refusing to materialize {name} into Knowledge Graph: contains UNVERIFIED_LLM records."
            )

    df_plants.to_parquet(PROCESSED_DIR / "siddha_plants.parquet", index=False)
    df_phy.to_parquet(PROCESSED_DIR / "phytochemicals_enriched.parquet", index=False)
    ppa_siddha.to_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet", index=False)
    tgt_siddha.to_parquet(PROCESSED_DIR / "edges_phytochemical_target.parquet", index=False)
    df_formulations.to_parquet(PROCESSED_DIR / "formulations.parquet", index=False)
    df_form_ing.to_parquet(PROCESSED_DIR / "edges_formulation_ingredient.parquet", index=False)

    # Materialize DuckDB database
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.execute("CREATE TABLE plants AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "siddha_plants.parquet")])
        con.execute("CREATE TABLE phytochemicals AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "phytochemicals_enriched.parquet")])
        con.execute("CREATE TABLE plant_phytochemical_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "edges_plant_phytochemical.parquet")])
        con.execute("CREATE TABLE phytochemical_target_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "edges_phytochemical_target.parquet")])
        con.execute("CREATE TABLE formulations AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "formulations.parquet")])
        con.execute("CREATE TABLE formulation_ingredients AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "edges_formulation_ingredient.parquet")])
    finally:
        con.close()

    # Export clean Neo4j CSV bundle + Cypher script
    df_plants[
        [
            "plant_id", "scientific_name", "family", "n_phytochemicals",
            "cancer_indicated_strict", "cancer_indicated_broad",
            "pubmed_total_count", "pubmed_count_is_live", "imppat_reference_count",
            "schedule_e1_severity", "provenance",
        ]
    ].to_csv(NEO4J_DIR / "nodes_plants.csv", index=False)

    df_phy_siddha = df_phy[df_phy["imppat_phy_id"].isin(siddha_phy_ids)].copy()
    phy_cols = [
        c for c in [
            "imppat_phy_id", "chemical_name", "inchikey", "canonical_smiles", "mw", "qed",
            "npact_active_10um", "npact_best_potency_um", "gnn_prob_active", "max_tanimoto_ad",
            "cyp3a4_prob", "tox_composite_prob", "provenance",
        ]
        if c in df_phy_siddha.columns
    ]
    df_phy_siddha[phy_cols].to_csv(NEO4J_DIR / "nodes_phytochemicals.csv", index=False)

    nodes_targets = (
        tgt_siddha[["Gene_identifier", "HGNC_Symbol", "Entrez gene identifier"]]
        .drop_duplicates("HGNC_Symbol")
        .rename(columns={"Gene_identifier": "ensembl_id", "HGNC_Symbol": "hgnc_symbol", "Entrez gene identifier": "entrez_id"})
    )
    nodes_targets["provenance"] = Provenance.PUBLIC_DATABASE.value
    nodes_targets.to_csv(NEO4J_DIR / "nodes_targets.csv", index=False)

    df_formulations.to_csv(NEO4J_DIR / "nodes_formulations.csv", index=False)
    df_form_ing.to_csv(NEO4J_DIR / "edges_formulation_ingredient.csv", index=False)
    ppa_siddha[["Plant_identifier", "IMPPAT_Phytochemical_identifier", "plant_part_std", "provenance"]].drop_duplicates().to_csv(
        NEO4J_DIR / "edges_plant_phytochemical.csv", index=False
    )
    tgt_siddha[["IMPPAT_Phytochemical_identifier", "HGNC_Symbol", "Source", "provenance"]].drop_duplicates().to_csv(
        NEO4J_DIR / "edges_phytochemical_target.csv", index=False
    )

    cypher = """// PuttruNet — Neo4j 5.x Schema & Bulk Import Cypher Script
CREATE CONSTRAINT formulation_id_unique IF NOT EXISTS FOR (f:Formulation) REQUIRE f.formulation_id IS UNIQUE;
CREATE CONSTRAINT plant_id_unique IF NOT EXISTS FOR (p:Plant) REQUIRE p.plant_id IS UNIQUE;
CREATE CONSTRAINT phy_id_unique IF NOT EXISTS FOR (c:Phytochemical) REQUIRE c.imppat_phy_id IS UNIQUE;
CREATE CONSTRAINT target_symbol_unique IF NOT EXISTS FOR (t:ProteinTarget) REQUIRE t.hgnc_symbol IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes_plants.csv' AS row
MERGE (p:Plant {plant_id: row.plant_id})
SET p.scientific_name = row.scientific_name,
    p.family = row.family,
    p.n_phytochemicals = toInteger(row.n_phytochemicals),
    p.cancer_indicated_strict = (row.cancer_indicated_strict = 'True'),
    p.cancer_indicated_broad = (row.cancer_indicated_broad = 'True'),
    p.pubmed_total_count = CASE WHEN row.pubmed_total_count = '' THEN null ELSE toInteger(row.pubmed_total_count) END,
    p.pubmed_count_is_live = (row.pubmed_count_is_live = 'True'),
    p.imppat_reference_count = CASE WHEN row.imppat_reference_count = '' THEN null ELSE toInteger(row.imppat_reference_count) END,
    p.schedule_e1_severity = row.schedule_e1_severity,
    p.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_phytochemicals.csv' AS row
MERGE (c:Phytochemical {imppat_phy_id: row.imppat_phy_id})
SET c.chemical_name = row.chemical_name,
    c.inchikey = row.inchikey,
    c.canonical_smiles = row.canonical_smiles,
    c.mw = toFloat(row.mw),
    c.qed = toFloat(row.qed),
    c.npact_active_10um = (row.npact_active_10um = 'True'),
    c.gnn_prob_active = toFloat(row.gnn_prob_active),
    c.max_tanimoto_ad = toFloat(row.max_tanimoto_ad),
    c.cyp3a4_prob = toFloat(row.cyp3a4_prob),
    c.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_targets.csv' AS row
MERGE (t:ProteinTarget {hgnc_symbol: row.hgnc_symbol})
SET t.ensembl_id = row.ensembl_id,
    t.entrez_id = row.entrez_id,
    t.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_formulations.csv' AS row
MERGE (f:Formulation {formulation_id: row.formulation_id})
SET f.canonical_name = row.canonical_name,
    f.dosage_category = row.dosage_category,
    f.cancer_indicated_strict = (row.cancer_indicated_strict = 'True'),
    f.cancer_indicated_broad = (row.cancer_indicated_broad = 'True'),
    f.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///edges_formulation_ingredient.csv' AS row
MATCH (f:Formulation {formulation_id: row.formulation_id})
MATCH (p:Plant {plant_id: row.imppat_plant_id})
MERGE (f)-[r:CONTAINS_PLANT {part_used: coalesce(row.standardised_part, 'unspecified')}]->(p)
SET r.confidence_score = toFloat(row.confidence_score),
    r.authority_source = row.authority_source,
    r.provenance = row.provenance,
    r.is_ambiguous = (row.is_ambiguous = 'True');

LOAD CSV WITH HEADERS FROM 'file:///edges_plant_phytochemical.csv' AS row
MATCH (p:Plant {plant_id: row.Plant_identifier})
MATCH (c:Phytochemical {imppat_phy_id: row.IMPPAT_Phytochemical_identifier})
MERGE (p)-[r:PRODUCES {plant_part: row.plant_part_std}]->(c)
SET r.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///edges_phytochemical_target.csv' AS row
MATCH (c:Phytochemical {imppat_phy_id: row.IMPPAT_Phytochemical_identifier})
MATCH (t:ProteinTarget {hgnc_symbol: row.HGNC_Symbol})
MERGE (c)-[r:TARGETS_PROTEIN]->(t)
SET r.evidence_source = row.Source,
    r.provenance = row.provenance;
"""
    (NEO4J_DIR / "schema_and_import.cypher").write_text(cypher, encoding="utf-8")

    return {
        "n_siddha_plants": int(len(df_plants)),
        "n_siddha_phytochemicals": int(len(df_phy_siddha)),
        "n_plant_phytochemical_edges": int(len(ppa_siddha)),
        "n_human_protein_targets": int(len(nodes_targets)),
        "n_phytochemical_target_edges": int(len(tgt_siddha)),
        "n_formulations": int(len(df_formulations)),
    }
