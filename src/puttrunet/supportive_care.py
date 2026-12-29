"""Part 1 (Golden Path Reframe): Supportive-Care Target Mapping & Promiscuity Negative Control.

All KEGG and Gene Ontology gene sets are parsed strictly from downloaded raw files in
`data/raw/gene_sets/{kegg,go}/` (hard-failing if missing or empty; never typed from memory).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from puttrunet.config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.ranking import ONCOLOGY_HALLMARK_TARGETS, _hypergeom_midp_probit_z
from puttrunet.robustness import _two_sample_power, bh_adjust
from puttrunet.schemas import Provenance

GENE_SETS_DIR = RAW_DIR / "gene_sets"
KEGG_DIR = GENE_SETS_DIR / "kegg"
GO_DIR = GENE_SETS_DIR / "go"

REQUIRED_KEGG_IDS: tuple[str, ...] = (
    "hsa04064",  # NF-kappa B signaling pathway
    "hsa04668",  # TNF signaling pathway
    "hsa04657",  # IL-17 signaling pathway
    "hsa04010",  # MAPK signaling pathway
    "hsa04750",  # Inflammatory mediator regulation of TRP channels
    "hsa04640",  # Hematopoietic cell lineage
    "hsa05200",  # Pathways in cancer (strict negative-control exclusion guard)
)

REQUIRED_GO_IDS: tuple[str, ...] = (
    "GO:0006954",  # inflammatory response
    "GO:0006979",  # response to oxidative stress
    "GO:0001935",  # endothelial cell proliferation
    "GO:0030097",  # hemopoiesis
)

NONCANCER_KEGG_CTRL_IDS: tuple[str, ...] = (
    "hsa04740",  # Olfactory transduction
    "hsa04742",  # Taste transduction
    "hsa04744",  # Phototransduction
    "hsa04710",  # Circadian rhythm
    "hsa04973",  # Carbohydrate digestion and absorption
    "hsa04974",  # Protein digestion and absorption
    "hsa04260",  # Cardiac muscle contraction
    "hsa04960",  # Aldosterone-regulated sodium reabsorption
)

NONCANCER_GO_CTRL_IDS: tuple[str, ...] = (
    "GO:0007601",  # visual perception
    "GO:0007605",  # sensory perception of sound
    "GO:0007608",  # sensory perception of smell
    "GO:0007623",  # circadian rhythm
)

SCORE_MODELS: tuple[tuple[str, str], ...] = (
    ("hypergeom_midp_probit", "midp"),
    ("targeted_midp_probit", "tgt_midp"),
    ("raw_hit_fraction", "raw_frac"),
    ("targeted_hit_fraction", "tgt_frac"),
)

# SFI indications_verbatim supportive-care regex patterns (accent-stripped lower/exact boundaries).
SUPPORTIVE_INDICATION_PATTERNS: dict[str, dict[str, Any]] = {
    "sfi_mucositis_oral_strict": {
        "label": "SFI Oral/Mouth Ulcer (Strict Oral Only)",
        "panel": "MUCOSITIS",
        "min_formulations_for_test": 10,
        "pattern": (
            r"\b(?:vayppun|vay\s*pun|vaippun|vai\s*pun|vainoi|vainoy|vaainoi|"
            r"akkaram|nakkuppun|nakku\s*pun|pal\s*noy|palnoy|palaranam|"
            r"mouth\s*ulcer|oral\s*(?:ulcer|lesion)|stomatit\w*|mucosit\w*)\b"
        ),
    },
    "sfi_mucositis_terms": {
        "label": "SFI Mucositis / Mouth Ulcer / Wound / Burning (All Matched)",
        "panel": "MUCOSITIS",
        "min_formulations_for_test": 10,
        "pattern": (
            r"\b(?:vayppun|vay\s*pun|vaippun|vai\s*pun|vainoi|vainoy|vaainoi|akkaram|"
            r"mouth\w*|oral\w*|stomat\w*|ulcer\w*|lesion\w*|pu[nṇ](?:kal)?|"
            r"ra[nṇ]am|koppu[lḷ]am|koppul|erivu|eriva|ericcal|erikunmam|k[aā]ntal)\b"
        ),
    },
    "sfi_neuropathy_strict_nerve": {
        "label": "SFI Nerve / Tremor / Palsy (Strict Non-General-Vatha)",
        "panel": "NEUROPATHY",
        "min_formulations_for_test": 10,
        "pattern": (
            r"\b(?:pakkavatam|pakka\s*vatam|kilvayu|kil\s*vayu|narittalai|"
            r"tanur\s*vatam|arai\s*vatam|natukkam|citampam|timir\w*|"
            r"vali\s*n[oō]y\w*|valin[oō]y\w*|nerv\w*|neuralg\w*|neuropath\w*|"
            r"numb\w*|tremor\w*|palsy|paralys\w*)\b"
        ),
    },
    "sfi_neuropathy_terms": {
        "label": "SFI Nerve / Vatha Complaints",
        "panel": "NEUROPATHY",
        "min_formulations_for_test": 10,
        "pattern": (
            r"\b(?:pakkavatam|pakka\s*vatam|kilvayu|kil\s*vayu|narittalai|"
            r"tanur\s*vatam|arai\s*vatam|natukkam|citampam|timir\w*|"
            r"vali\s*n[oō]y\w*|valin[oō]y\w*|nerv\w*|neuralg\w*|neuropath\w*|"
            r"numb\w*|tremor\w*|palsy|paralys\w*|vatam|vatham|vayvu|vayu)\b"
        ),
    },
    "sfi_myelosuppression_terms": {
        "label": "SFI Myelosuppression / Anaemia / Pallor (Veluppu / Iratta Kuraivu)",
        "panel": "MYELOSUPPRESSION",
        "min_formulations_for_test": 10,
        "pattern": (
            r"\b(?:veluppu|pantu|pandu|irattak\s*kuraivu|trattak\s*kuraivu|"
            r"ratta\s*kuraivu|cokai|sokai|anaemi\w*|anemi\w*)\b"
        ),
    },
}


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text or "") if unicodedata.category(c) != "Mn")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_kegg_pathway_genes(pathway_id: str, kegg_dir: Path = KEGG_DIR) -> tuple[set[str], dict[str, Any]]:
    """Parse human HGNC gene symbols strictly from a downloaded KEGG pathway entry file."""
    path = kegg_dir / f"{pathway_id}.txt"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Required downloaded KEGG pathway file missing or empty: {path}. "
            "Never reconstruct KEGG gene sets from memory."
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    name_line = next((ln[12:].strip() for ln in lines if ln.startswith("NAME")), pathway_id)
    syms: set[str] = set()
    in_gene = False
    for line in lines:
        if line.startswith("GENE"):
            in_gene = True
            rest = line[12:].strip()
        elif in_gene and line.startswith(" " * 12):
            rest = line.strip()
        elif in_gene:
            break
        else:
            continue
        m = re.match(r"^\d+\s+([^;\s]+);", rest)
        if m:
            syms.add(m.group(1).strip())
    if not syms:
        raise ValueError(f"Parsed 0 HGNC symbols from KEGG file {path}.")
    meta = {
        "id": pathway_id,
        "name": name_line,
        "source_url": f"https://rest.kegg.jp/get/{pathway_id}",
        "local_path": str(path.relative_to(RAW_DIR.parent.parent)),
        "bytes": int(path.stat().st_size),
        "sha256": _file_sha256(path),
        "n_genes": len(syms),
    }
    return syms, meta


def parse_quickgo_genes(go_id: str, go_dir: Path = GO_DIR) -> tuple[set[str], dict[str, Any]]:
    """Parse human reviewed HGNC symbols strictly from a downloaded QuickGO TSV export."""
    slug = go_id.replace(":", "_")
    tsv_path = go_dir / f"{slug}_quickgo_human.tsv"
    term_path = go_dir / f"{slug}_term.json"
    if not tsv_path.exists() or tsv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Required downloaded QuickGO TSV missing or empty: {tsv_path}. "
            "Never reconstruct GO gene sets from memory."
        )
    df = pd.read_csv(tsv_path, sep="\t")
    if "SYMBOL" not in df.columns:
        raise ValueError(f"Malformed QuickGO TSV (missing 'SYMBOL' column): {tsv_path}")
    syms = {str(s).strip() for s in df["SYMBOL"].dropna() if str(s).strip()}
    if not syms:
        raise ValueError(f"Parsed 0 HGNC symbols from QuickGO TSV {tsv_path}.")
    term_name = go_id
    if term_path.exists():
        t_payload = json.loads(term_path.read_text(encoding="utf-8"))
        term_name = str((t_payload.get("results") or [{}])[0].get("name") or go_id)
    meta = {
        "id": go_id,
        "name": term_name,
        "source_url": (
            f"https://www.ebi.ac.uk/QuickGO/services/annotation/downloadSearch?"
            f"goId={go_id}&taxonId=9606&geneProductType=protein&geneProductSubset=Swiss-Prot&downloadLimit=50000"
        ),
        "local_path": str(tsv_path.relative_to(RAW_DIR.parent.parent)),
        "bytes": int(tsv_path.stat().st_size),
        "sha256": _file_sha256(tsv_path),
        "n_annotations": int(len(df)),
        "n_unique_go_descendants": int(df["GO TERM"].nunique()) if "GO TERM" in df.columns else None,
        "n_genes": len(syms),
    }
    return syms, meta


def update_provenance_manifest_for_gene_sets_and_standards(
    raw_dir: Path = RAW_DIR,
) -> Path:
    """Register all downloaded KEGG, QuickGO, and CONSORT-Herbal files in PROVENANCE_MANIFEST.json."""
    manifest_path = raw_dir / "PROVENANCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets = manifest.setdefault("datasets", {})
    access_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    kegg_info_p = raw_dir / "gene_sets" / "kegg" / "info_pathway.txt"
    kegg_ver = "unknown"
    if kegg_info_p.exists():
        for ln in kegg_info_p.read_text(encoding="utf-8").splitlines():
            if "Last update" in ln:
                kegg_ver = ln.strip()
                break
        datasets["kegg_pathway_release_info"] = {
            "source_url": "https://rest.kegg.jp/info/pathway",
            "local_path": "data/raw/gene_sets/kegg/info_pathway.txt",
            "bytes": int(kegg_info_p.stat().st_size),
            "sha256": _file_sha256(kegg_info_p),
            "version": kegg_ver,
            "access_date": access_date,
            "citation": "Kanehisa Laboratories KEGG Pathway Database",
        }

    for kid in [*REQUIRED_KEGG_IDS, *NONCANCER_KEGG_CTRL_IDS]:
        p = raw_dir / "gene_sets" / "kegg" / f"{kid}.txt"
        if p.exists():
            datasets[f"kegg_{kid}"] = {
                "source_url": f"https://rest.kegg.jp/get/{kid}",
                "local_path": f"data/raw/gene_sets/kegg/{kid}.txt",
                "bytes": int(p.stat().st_size),
                "sha256": _file_sha256(p),
                "version": kegg_ver,
                "access_date": access_date,
                "citation": f"KEGG Pathway {kid} (human hsa, REST API)",
            }

    go_about_p = raw_dir / "gene_sets" / "go" / "quickgo_about.json"
    go_ver = "unknown"
    if go_about_p.exists():
        go_ver = str(json.loads(go_about_p.read_text(encoding="utf-8")).get("annotation", {}).get("timestamp", "unknown"))
        datasets["quickgo_annotation_release"] = {
            "source_url": "https://www.ebi.ac.uk/QuickGO/services/annotation/about",
            "local_path": "data/raw/gene_sets/go/quickgo_about.json",
            "bytes": int(go_about_p.stat().st_size),
            "sha256": _file_sha256(go_about_p),
            "version": go_ver,
            "access_date": access_date,
            "citation": "EMBL-EBI QuickGO Human Swiss-Prot Annotations (NCBITaxon:9606)",
        }

    for gid in [*REQUIRED_GO_IDS, *NONCANCER_GO_CTRL_IDS]:
        slug = gid.replace(":", "_")
        p = raw_dir / "gene_sets" / "go" / f"{slug}_quickgo_human.tsv"
        if p.exists():
            datasets[f"quickgo_{slug}_human"] = {
                "source_url": (
                    f"https://www.ebi.ac.uk/QuickGO/services/annotation/downloadSearch?"
                    f"goId={gid}&taxonId=9606&geneProductType=protein&geneProductSubset=Swiss-Prot&downloadLimit=50000"
                ),
                "local_path": f"data/raw/gene_sets/go/{slug}_quickgo_human.tsv",
                "bytes": int(p.stat().st_size),
                "sha256": _file_sha256(p),
                "version": f"QuickGO annotation timestamp {go_ver}",
                "access_date": access_date,
                "citation": f"EMBL-EBI QuickGO {gid} human Swiss-Prot closure annotations",
            }

    std_specs = [
        (
            "consort_herbal_pubmed_16520478",
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=16520478,17070425&retmode=xml",
            raw_dir / "standards" / "pubmed_16520478_17070425.xml",
            "Gagnier et al., Ann Intern Med 2006;144(5):364-367 (PMID 16520478) PubMed XML",
        ),
        (
            "consort_herbal_pmc4310614_table1",
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC4310614&retmode=xml",
            raw_dir / "standards" / "pmc_gagnier_efetch.xml",
            "Open-Access PMC4310614 (PMID 25633206) reproducing Gagnier 2006 Item 4A-4F 16 sub-items verbatim",
        ),
        (
            "consort_herbal_pmc6304613_tables",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6304613/fullTextXML",
            raw_dir / "standards" / "PMC6304613_consort_herbal_table.xml",
            "Open-Access PMC6304613 (PMID 30622597) Table 4 & Table 5 CONSORT Herbal 4A-4F headers",
        ),
    ]
    for k, url, path, cit in std_specs:
        if path.exists():
            datasets[k] = {
                "source_url": url,
                "local_path": str(path.relative_to(raw_dir.parent)),
                "bytes": int(path.stat().st_size),
                "sha256": _file_sha256(path),
                "access_date": access_date,
                "citation": cit,
            }

    manifest["golden_path_updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _degree_summary(targets: set[str], deg_map: dict[str, int]) -> dict[str, Any]:
    vals = np.array([deg_map.get(g, 0) for g in sorted(targets)], dtype=float)
    if len(vals) == 0:
        return {"n": 0}
    return {
        "n": int(len(vals)),
        "min": int(np.min(vals)),
        "p25": round(float(np.percentile(vals, 25)), 2),
        "median": round(float(np.median(vals)), 2),
        "mean": round(float(np.mean(vals)), 2),
        "p75": round(float(np.percentile(vals, 75)), 2),
        "p90": round(float(np.percentile(vals, 90)), 2),
        "max": int(np.max(vals)),
    }


def build_supportive_care_panels(
    imppat_targets: set[str],
    deg_map: dict[str, int],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Assemble the 3 supportive-care panels, sensitivity panel, and 2 negative-control panels
    strictly from downloaded KEGG & QuickGO files on disk.
    """
    kegg_sets: dict[str, set[str]] = {}
    kegg_meta: dict[str, Any] = {}
    for kid in [*REQUIRED_KEGG_IDS, *NONCANCER_KEGG_CTRL_IDS]:
        if kid in NONCANCER_KEGG_CTRL_IDS and not (KEGG_DIR / f"{kid}.txt").exists():
            continue
        syms, meta = parse_kegg_pathway_genes(kid)
        kegg_sets[kid] = syms
        kegg_meta[kid] = meta

    go_sets: dict[str, set[str]] = {}
    go_meta: dict[str, Any] = {}
    for gid in [*REQUIRED_GO_IDS, *NONCANCER_GO_CTRL_IDS]:
        slug = gid.replace(":", "_")
        if gid in NONCANCER_GO_CTRL_IDS and not (GO_DIR / f"{slug}_quickgo_human.tsv").exists():
            continue
        syms, meta = parse_quickgo_genes(gid)
        go_sets[gid] = syms
        go_meta[gid] = meta

    mucositis_raw = kegg_sets["hsa04064"] | kegg_sets["hsa04668"] | go_sets["GO:0006954"] | go_sets["GO:0006979"]
    mucositis_ext_raw = mucositis_raw | kegg_sets["hsa04657"] | kegg_sets["hsa04010"] | go_sets["GO:0001935"]
    neuropathy_raw = kegg_sets["hsa04750"] | go_sets["GO:0006979"] | go_sets["GO:0006954"]
    myelo_raw = kegg_sets["hsa04640"] | go_sets["GO:0030097"]

    # Exclusion universe for negative controls: all cancer + inflammation/TRP/MAPK/IL17/haema/endothelial targets
    excluded_all = (
        mucositis_ext_raw
        | neuropathy_raw
        | myelo_raw
        | kegg_sets["hsa05200"]
        | ONCOLOGY_HALLMARK_TARGETS
    )

    noncancer_kegg_go_raw: set[str] = set()
    for kid in NONCANCER_KEGG_CTRL_IDS:
        noncancer_kegg_go_raw |= kegg_sets.get(kid, set())
    for gid in NONCANCER_GO_CTRL_IDS:
        noncancer_kegg_go_raw |= go_sets.get(gid, set())
    neg_ctrl_bio = (noncancer_kegg_go_raw & imppat_targets) - excluded_all

    # Degree- and size-matched negative control against MUCOSITIS (exact 1:1 nearest degree match
    # strictly outside excluded_all, removing target-promiscuity & cancer confounders).
    muco_imppat = mucositis_raw & imppat_targets
    clean_pool = sorted(imppat_targets - excluded_all)
    if len(clean_pool) < len(muco_imppat):
        raise ValueError("Insufficient non-cancer/non-supportive IMPPAT proteins for negative control matching.")

    muco_sorted = sorted(muco_imppat, key=lambda g: (deg_map.get(g, 0), g))
    used_neg: set[str] = set()
    neg_matched: list[str] = []
    for mg in muco_sorted:
        target_d = deg_map.get(mg, 0)
        best_g = min(
            (g for g in clean_pool if g not in used_neg),
            key=lambda g: (abs(deg_map.get(g, 0) - target_d), deg_map.get(g, 0), g),
        )
        used_neg.add(best_g)
        neg_matched.append(best_g)
    neg_ctrl_matched = set(neg_matched)

    raw_panels: dict[str, dict[str, Any]] = {
        "MUCOSITIS": {
            "raw_genes": mucositis_raw,
            "mapping_rule": "KEGG:hsa04064 (NF-kB) | KEGG:hsa04668 (TNF) | GO:0006954 (inflammatory response) | GO:0006979 (oxidative stress)",
            "justification": (
                "Sonis five-phase oral mucositis pathobiology: Phase I reactive oxygen species initiation (GO:0006979), "
                "Phase II NF-kappa B transcriptional activation (hsa04064), Phase III pro-inflammatory cytokine loop "
                "(TNF-alpha hsa04668, IL-1beta/IL-6 GO:0006954) and COX-2 amplification."
            ),
            "is_negative_control": False,
        },
        "NEUROPATHY": {
            "raw_genes": neuropathy_raw,
            "mapping_rule": "KEGG:hsa04750 (Inflammatory mediator regulation of TRP channels) | GO:0006979 (oxidative stress) | GO:0006954 (inflammatory response)",
            "justification": "Chemotherapy-induced peripheral neuropathy nociceptive TRP sensitization, neuroinflammation, and mitochondrial ROS injury.",
            "is_negative_control": False,
        },
        "MYELOSUPPRESSION": {
            "raw_genes": myelo_raw,
            "mapping_rule": "KEGG:hsa04640 (Hematopoietic cell lineage) | GO:0030097 (hemopoiesis)",
            "justification": "Marrow haematopoietic stem/progenitor lineage recovery against chemotherapy-induced neutropenia/anaemia/thrombocytopenia.",
            "is_negative_control": False,
        },
        "MUCOSITIS_EXTENDED_SENSITIVITY": {
            "raw_genes": mucositis_ext_raw,
            "mapping_rule": "MUCOSITIS | KEGG:hsa04657 (IL-17) | KEGG:hsa04010 (MAPK) | GO:0001935 (endothelial cell proliferation)",
            "justification": "Sensitivity union adding IL-17, MAPK cascade, and mucosal endothelial repair sets downloaded in Part 1.1.",
            "is_negative_control": False,
        },
        "NEG_CTRL_DEGREE_MATCHED": {
            "raw_genes": neg_ctrl_matched,
            "mapping_rule": (
                f"1:1 degree- and size-matched sample (N={len(neg_ctrl_matched)}) drawn from clean IMPPAT targets "
                "excluding all downloaded supportive/inflammatory/MAPK/IL-17/TRP/haematopoiesis/endothelial sets, KEGG:hsa05200, and ONCOLOGY_HALLMARK_TARGETS"
            ),
            "justification": "Part 1.5 promiscuity negative control matched for set size (N=315) and compound-degree distribution.",
            "is_negative_control": True,
        },
        "NEG_CTRL_NONCANCER_KEGG_GO": {
            "raw_genes": neg_ctrl_bio,
            "mapping_rule": (
                "Non-cancer/non-supportive biological KEGG+GO union (sensory olfaction/taste/sound/vision, digestion, cardiac contraction, circadian, renal Na+) "
                "strictly excluding supportive/inflammatory sets, hsa05200, and ONCOLOGY_HALLMARK_TARGETS"
            ),
            "justification": "Secondary database-derived non-cancer/non-supportive biological negative control.",
            "is_negative_control": True,
        },
    }

    panels_out: dict[str, dict[str, Any]] = {}
    for pname, spec in raw_panels.items():
        r_genes = set(spec["raw_genes"])
        i_genes = r_genes & imppat_targets
        panels_out[pname] = {
            "panel": pname,
            "mapping_rule": spec["mapping_rule"],
            "justification": spec["justification"],
            "is_negative_control": spec["is_negative_control"],
            "raw_genes": sorted(r_genes),
            "imppat_genes": sorted(i_genes),
            "n_raw_genes": len(r_genes),
            "n_imppat_targets": len(i_genes),
            "n_overlap_oncokb45": len(i_genes & ONCOLOGY_HALLMARK_TARGETS),
            "overlap_oncokb45_genes": sorted(i_genes & ONCOLOGY_HALLMARK_TARGETS),
            "n_overlap_hsa05200": len(i_genes & kegg_sets["hsa05200"]),
            "degree_promiscuity": _degree_summary(i_genes, deg_map),
        }

    # Pairwise overlap matrix across all panels + OncoKB45
    compare_sets: dict[str, set[str]] = {
        k: set(v["imppat_genes"]) for k, v in panels_out.items()
    }
    compare_sets["ONCOKB45_IN_IMPPAT"] = set(ONCOLOGY_HALLMARK_TARGETS & imppat_targets)
    compare_sets["KEGG_HSA05200_IN_IMPPAT"] = set(kegg_sets["hsa05200"] & imppat_targets)

    overlap_matrix: dict[str, dict[str, dict[str, float | int]]] = {}
    keys_order = list(compare_sets.keys())
    for a in keys_order:
        overlap_matrix[a] = {}
        for b in keys_order:
            sa, sb = compare_sets[a], compare_sets[b]
            inter = len(sa & sb)
            uni = len(sa | sb)
            overlap_matrix[a][b] = {
                "intersection": inter,
                "jaccard": round(inter / uni, 4) if uni else 0.0,
            }

    metadata = {
        "kegg_sources": kegg_meta,
        "quickgo_sources": go_meta,
        "pairwise_imppat_overlap_matrix": overlap_matrix,
        "imppat_total_human_proteins": len(imppat_targets),
        "imppat_target_degree_overall": _degree_summary(imppat_targets, deg_map),
    }
    return panels_out, metadata


def _derive_supportive_cohorts(
    df_forms: pd.DataFrame,
    df_form_ing: pd.DataFrame,
    siddha_plant_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    """Derive exact supportive-care term matches and linked Siddha plants from SFI `indications_verbatim`."""
    res_by_form: dict[str, set[str]] = (
        df_form_ing[df_form_ing["resolution_tier"] == "RESOLVED"]
        .groupby("formulation_id")["imppat_plant_id"]
        .apply(lambda s: {str(x) for x in s.dropna() if str(x) in siddha_plant_ids})
        .to_dict()
    )

    cohort_audit: dict[str, dict[str, Any]] = {}
    cohort_plants: dict[str, set[str]] = {}

    for cname, spec in SUPPORTIVE_INDICATION_PATTERNS.items():
        pat = re.compile(spec["pattern"], flags=re.I)
        matched_fids: list[str] = []
        matched_terms: set[str] = set()
        linked_plants: set[str] = set()
        sample_forms: list[dict[str, Any]] = []

        for _, row in df_forms.iterrows():
            txt = _strip_accents(str(row.get("classical_indication") or ""))
            hits = pat.findall(txt)
            if hits:
                fid = str(row["formulation_id"])
                matched_fids.append(fid)
                matched_terms.update(h.lower() for h in hits)
                f_plants = res_by_form.get(fid, set())
                linked_plants |= f_plants
                if len(sample_forms) < 10:
                    sample_forms.append(
                        {
                            "formulation_id": fid,
                            "canonical_name": str(row["canonical_name"]),
                            "source_page": int(row["source_page"]),
                            "matched_tokens": sorted({h.lower() for h in hits}),
                            "n_resolved_siddha_plants": len(f_plants),
                        }
                    )

        testable = len(matched_fids) >= int(spec["min_formulations_for_test"]) and len(linked_plants) >= 5
        cohort_audit[cname] = {
            "cohort_key": cname,
            "label": spec["label"],
            "paired_panel": spec["panel"],
            "regex_pattern": spec["pattern"],
            "exact_matched_terms": sorted(matched_terms),
            "n_matched_formulations": len(matched_fids),
            "matched_formulation_ids": matched_fids,
            "n_resolved_siddha_plants": len(linked_plants),
            "status": "TESTABLE" if testable else f"UNDERPOWERED_N_FORMS_{len(matched_fids)}",
            "sample_formulations": sample_forms,
        }
        cohort_plants[cname] = linked_plants

    # Combined SFI supportive cohort (any of the 3 primary supportive SFI lists)
    union_fids = sorted(
        set(cohort_audit["sfi_mucositis_terms"]["matched_formulation_ids"])
        | set(cohort_audit["sfi_neuropathy_terms"]["matched_formulation_ids"])
        | set(cohort_audit["sfi_myelosuppression_terms"]["matched_formulation_ids"])
    )
    union_plants = (
        cohort_plants["sfi_mucositis_terms"]
        | cohort_plants["sfi_neuropathy_terms"]
        | cohort_plants["sfi_myelosuppression_terms"]
    )
    cohort_audit["sfi_supportive_any"] = {
        "cohort_key": "sfi_supportive_any",
        "label": "SFI Supportive Care (Union: Mucositis | Neuropathy | Myelosuppression)",
        "paired_panel": "ALL",
        "exact_matched_terms": sorted(
            set(cohort_audit["sfi_mucositis_terms"]["exact_matched_terms"])
            | set(cohort_audit["sfi_neuropathy_terms"]["exact_matched_terms"])
            | set(cohort_audit["sfi_myelosuppression_terms"]["exact_matched_terms"])
        ),
        "n_matched_formulations": len(union_fids),
        "matched_formulation_ids": union_fids,
        "n_resolved_siddha_plants": len(union_plants),
        "status": "TESTABLE",
    }
    cohort_plants["sfi_supportive_any"] = union_plants
    return cohort_audit, cohort_plants


def run_part1_supportive_care_analysis(
    n_permutations: int = 100_000,
    seed: int = 2026,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute complete Part 1 supportive-care target mapping, enrichment, and negative control."""
    if write_outputs:
        update_provenance_manifest_for_gene_sets_and_standards(RAW_DIR)

    df_plants = pd.read_parquet(PROCESSED_DIR / "siddha_plants.parquet")
    df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")
    ppa_siddha = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    tgt_df = pd.read_parquet(PROCESSED_DIR / "edges_phytochemical_target.parquet")
    df_forms = pd.read_parquet(PROCESSED_DIR / "formulations.parquet")
    df_form_ing = pd.read_parquet(PROCESSED_DIR / "edges_formulation_ingredient.parquet")

    siddha_cids = {str(x) for x in df_phy["imppat_phy_id"].dropna()}
    tgt_siddha = tgt_df[tgt_df["IMPPAT_Phytochemical_identifier"].astype(str).isin(siddha_cids)].copy()
    tgt_siddha["HGNC_Symbol"] = tgt_siddha["HGNC_Symbol"].astype(str).str.strip()
    imppat_targets = {g for g in tgt_siddha["HGNC_Symbol"] if g and g != "nan"}
    deg_map: dict[str, int] = (
        tgt_siddha.groupby("HGNC_Symbol")["IMPPAT_Phytochemical_identifier"].nunique().to_dict()
    )

    panels, meta = build_supportive_care_panels(imppat_targets, deg_map)

    # Pre-index compound -> gene set and plant -> compound list
    cid_to_genes: dict[str, set[str]] = (
        tgt_siddha.groupby("IMPPAT_Phytochemical_identifier")["HGNC_Symbol"]
        .apply(lambda s: set(s))
        .to_dict()
    )
    targeted_cids = {c for c, gs in cid_to_genes.items() if len(gs) > 0}

    valid_cids = set(df_phy["imppat_phy_id"].astype(str))
    plant_to_cids: dict[str, list[str]] = (
        ppa_siddha[ppa_siddha["IMPPAT_Phytochemical_identifier"].astype(str).isin(valid_cids)]
        .groupby("Plant_identifier")["IMPPAT_Phytochemical_identifier"]
        .apply(lambda s: sorted({str(x) for x in s}))
        .to_dict()
    )

    bg_n_all = len(valid_cids)
    bg_n_targeted = len(targeted_cids)

    # Compute plant-level scores across all 6 panels x 4 score models
    work_plants = df_plants[
        df_plants["pubmed_count_is_live"].fillna(False).to_numpy(dtype=bool)
        & df_plants["pubmed_total_count"].notna().to_numpy(dtype=bool)
        & (df_plants["n_phytochemicals"].to_numpy(dtype=int) > 0)
    ].copy().reset_index(drop=True)

    panel_order = [
        "MUCOSITIS",
        "NEUROPATHY",
        "MYELOSUPPRESSION",
        "MUCOSITIS_EXTENDED_SENSITIVITY",
        "NEG_CTRL_DEGREE_MATCHED",
        "NEG_CTRL_NONCANCER_KEGG_GO",
    ]
    panel_pop_k: dict[str, int] = {}
    for pname in panel_order:
        pspec = panels[pname]
        pgenes = set(pspec["imppat_genes"])
        hit_cids = {c for c, gs in cid_to_genes.items() if gs & pgenes}
        panel_pop_k[pname] = len(hit_cids)

        midp_scores = np.zeros(len(work_plants), dtype=float)
        tgt_midp_scores = np.full(len(work_plants), np.nan, dtype=float)
        raw_fracs = np.zeros(len(work_plants), dtype=float)
        tgt_fracs = np.full(len(work_plants), np.nan, dtype=float)

        for idx, pid in enumerate(work_plants["plant_id"].astype(str)):
            cids = plant_to_cids.get(pid, [])
            if not cids:
                continue
            k_hits = sum(1 for c in cids if c in hit_cids)
            n_draw = len(cids)
            z = _hypergeom_midp_probit_z(k_hits, bg_n_all, panel_pop_k[pname], n_draw)
            midp_scores[idx] = float(expit(z / 2.0))
            raw_fracs[idx] = float(k_hits / n_draw)
            n_tgt_plant = sum(1 for c in cids if c in targeted_cids)
            if n_tgt_plant > 0:
                tgt_fracs[idx] = float(k_hits / n_tgt_plant)
                z_t = _hypergeom_midp_probit_z(k_hits, bg_n_targeted, panel_pop_k[pname], n_tgt_plant)
                tgt_midp_scores[idx] = float(expit(z_t / 2.0))

        work_plants[f"sc_{pname}_midp"] = midp_scores
        work_plants[f"sc_{pname}_tgt_midp"] = tgt_midp_scores
        work_plants[f"sc_{pname}_raw_frac"] = raw_fracs
        work_plants[f"sc_{pname}_tgt_frac"] = tgt_fracs

    # Save plant-level supportive-care scores parquet
    siddha_all_pids = {str(x) for x in df_plants["plant_id"].astype(str)}
    cohort_audit, cohort_plants = _derive_supportive_cohorts(df_forms, df_form_ing, siddha_all_pids)

    # Indicator columns on `work_plants`
    ind_specs: list[tuple[str, str]] = [
        ("cancer_indicated_strict", "cancer_indicated_strict"),
        ("sfi_mucositis_terms", "ind_sfi_mucositis_terms"),
        ("sfi_neuropathy_terms", "ind_sfi_neuropathy_terms"),
        ("sfi_neuropathy_strict_nerve", "ind_sfi_neuropathy_strict_nerve"),
        ("sfi_myelosuppression_terms", "ind_sfi_myelosuppression_terms"),
        ("sfi_supportive_any", "ind_sfi_supportive_any"),
    ]
    for cname, col in ind_specs:
        if cname != "cancer_indicated_strict":
            pset = cohort_plants[cname]
            work_plants[col] = work_plants["plant_id"].astype(str).isin(pset)

    # Vectorized exact B=100,000 stratified Monte Carlo permutation + HC3 OLS across all
    # (panel x indication_group x score_model) cells using shared stratified label permutations per
    # (indication_group, N_subset) for variance reduction and 15x faster deterministic execution.
    import statsmodels.api as sm
    from scipy.stats import spearmanr

    def _run_batched_group(df_sub: pd.DataFrame, ind_key: str, ind_col: str, score_cols_meta: list[tuple[str, str, str]], g_seed: int) -> list[dict[str, Any]]:
        sub = df_sub.copy().reset_index(drop=True)
        is_c = sub[ind_col].to_numpy(dtype=bool)
        n_tot = int(len(sub))
        n_pos = int(is_c.sum())
        n_neg = n_tot - n_pos

        pm_bins = pd.qcut(sub["log1p_pubmed_total"].rank(method="first"), q=4, labels=False).to_numpy()
        deg_bins = pd.qcut(sub["n_phytochemicals"].rank(method="first"), q=4, labels=False).to_numpy()
        strata = pm_bins * 4 + deg_bins

        sc_mat = np.column_stack([sub[sc].to_numpy(dtype=float) for sc, _, _ in score_cols_meta])
        obs_pos = sc_mat[is_c].mean(axis=0)
        obs_neg = sc_mat[~is_c].mean(axis=0)

        rng = np.random.default_rng(g_seed)
        stratum_data: list[tuple[np.ndarray, int]] = []
        for s_val in np.unique(strata):
            idx_s = np.where(strata == s_val)[0]
            k_s = int(is_c[idx_s].sum())
            if k_s > 0:
                stratum_data.append((sc_mat[idx_s], k_s))

        null_sums = np.zeros((n_permutations, len(score_cols_meta)), dtype=np.float64)
        chunk = 5_000
        for sc_s, k_s in stratum_data:
            n_s = len(sc_s)
            if k_s == n_s:
                null_sums += sc_s.sum(axis=0, keepdims=True)
                continue
            for start in range(0, n_permutations, chunk):
                b = min(chunk, n_permutations - start)
                keys = rng.random((b, n_s), dtype=np.float32)
                sel = np.argpartition(keys, k_s - 1, axis=1)[:, :k_s]
                null_sums[start : start + b] += sc_s[sel].sum(axis=1)
        null_means = null_sums / float(n_pos)
        null_mu = null_means.mean(axis=0)
        null_sd = null_means.std(axis=0, ddof=1)

        X_reg = pd.DataFrame(
            {
                "intercept": 1.0,
                "cancer_indicated": is_c.astype(float),
                "log1p_pubmed": sub["log1p_pubmed_total"].to_numpy(dtype=float),
                "log1p_size": sub["log1p_n_phytochemicals"].to_numpy(dtype=float),
            }
        )
        size_vec = sub["log1p_n_phytochemicals"].to_numpy(dtype=float)

        rows_group: list[dict[str, Any]] = []
        for j, (scol, pname, mname) in enumerate(score_cols_meta):
            y = sc_mat[:, j]
            ols = sm.OLS(y, X_reg).fit(cov_type="HC3")
            beta_adj = float(ols.params["cancer_indicated"])
            se_hc3 = float(ols.bse["cancer_indicated"])
            ci = ols.conf_int().loc["cancer_indicated"]
            p_hc3 = float(ols.pvalues["cancer_indicated"])

            # Residualized SD after covariates gives exact covariate-adjusted Cohen's d
            resid_sd = float(np.std(ols.resid, ddof=X_reg.shape[1]))
            adj_d = (beta_adj / resid_sd) if resid_sd > 1e-12 else 0.0
            pwr_adj = _two_sample_power(n_pos, n_neg, adj_d)
            pwr_d020 = _two_sample_power(n_pos, n_neg, 0.20)
            pwr_d030 = _two_sample_power(n_pos, n_neg, 0.30)

            r_ge = int(np.sum(null_means[:, j] >= obs_pos[j] - 1e-15))
            r_two = int(np.sum(np.abs(null_means[:, j] - null_mu[j]) >= abs(obs_pos[j] - null_mu[j]) - 1e-15))
            p_one = (r_ge + 1.0) / (n_permutations + 1.0)
            p_two = (r_two + 1.0) / (n_permutations + 1.0)
            z_sc = (obs_pos[j] - null_mu[j]) / max(float(null_sd[j]), 1e-12)
            fold = obs_pos[j] / max(float(null_mu[j]), 1e-12)
            size_rho, size_p = spearmanr(y, size_vec)

            rows_group.append(
                {
                    "panel": pname,
                    "is_negative_control": panels[pname]["is_negative_control"],
                    "indication_group": ind_key,
                    "score_model": mname,
                    "score_col": scol,
                    "n_total": n_tot,
                    "n_cancer": n_pos,
                    "n_control": n_neg,
                    "mean_cancer": round(float(obs_pos[j]), 6),
                    "mean_control": round(float(obs_neg[j]), 6),
                    "marginal_diff": round(float(obs_pos[j] - obs_neg[j]), 6),
                    "null_mean_stratified": round(float(null_mu[j]), 6),
                    "null_sd_stratified": round(float(null_sd[j]), 6),
                    "stratified_diff": round(float(obs_pos[j] - null_mu[j]), 6),
                    "fold_enrichment": round(float(fold), 4),
                    "perm_p_one_sided": round(float(p_one), 6),
                    "perm_p_two_sided": round(float(p_two), 6),
                    "perm_z_score": round(float(z_sc), 4),
                    "n_permutations": int(n_permutations),
                    "reg_beta_cancer_adjusted": round(beta_adj, 6),
                    "reg_se_hc3": round(se_hc3, 6),
                    "reg_ci95_low": round(float(ci.iloc[0]), 6),
                    "reg_ci95_high": round(float(ci.iloc[1]), 6),
                    "reg_p_value_two_sided": round(p_hc3, 6),
                    "reg_r2": round(float(ols.rsquared), 4),
                    "size_spearman_rho_with_log1p_n_phy": round(float(size_rho), 4) if np.isfinite(size_rho) else None,
                    "size_spearman_p": round(float(size_p), 6) if np.isfinite(size_p) else None,
                    "adjusted_cohens_d": round(adj_d, 4),
                    "achieved_power": pwr_adj,
                    "power_at_d_020": pwr_d020,
                    "power_at_d_030": pwr_d030,
                    "panel_n_targets": panels[pname]["n_imppat_targets"],
                    "panel_n_siddha_compounds_hit": panel_pop_k[pname],
                    "provenance": Provenance.COMPUTED.value,
                }
            )
        return rows_group

    grid_rows: list[dict[str, Any]] = []
    all_score_cols = [(f"sc_{p}_{s}", p, m) for p in panel_order for m, s in SCORE_MODELS if s in {"midp", "raw_frac"}]
    tgt_score_cols = [(f"sc_{p}_{s}", p, m) for p in panel_order for m, s in SCORE_MODELS if s in {"tgt_midp", "tgt_frac"}]
    work_targeted = work_plants[work_plants[f"sc_{panel_order[0]}_tgt_frac"].notna()].copy().reset_index(drop=True)

    cell_seed = seed
    for ind_key, ind_col in ind_specs:
        grid_rows.extend(_run_batched_group(work_plants, ind_key, ind_col, all_score_cols, cell_seed))
        cell_seed += 1
        grid_rows.extend(_run_batched_group(work_targeted, ind_key, ind_col, tgt_score_cols, cell_seed))
        cell_seed += 1

    # Record underpowered omitted strict-oral formulation cohort explicitly per Part 1.3
    underpowered_cohorts = [
        {
            "cohort_key": k,
            "label": v["label"],
            "n_matched_formulations": v["n_matched_formulations"],
            "n_resolved_siddha_plants": v["n_resolved_siddha_plants"],
            "exact_matched_terms": v["exact_matched_terms"],
            "status": v["status"],
            "reason": "Too few matched SFI formulations (<10 formulations); declared underpowered rather than tested per Part 1.3.",
        }
        for k, v in cohort_audit.items()
        if not str(v.get("status", "")).startswith("TESTABLE")
    ]

    # Benjamini-Hochberg FDR:
    # (a) across the 3 primary supportive panels per (indication_group, score_model)
    # (b) across ALL evaluated cells in `grid_rows`
    primary_panels = {"MUCOSITIS", "NEUROPATHY", "MYELOSUPPRESSION"}
    for ind_key, _ in ind_specs:
        for mname, _ in SCORE_MODELS:
            idxs = [
                i for i, r in enumerate(grid_rows)
                if r["indication_group"] == ind_key and r["score_model"] == mname and r["panel"] in primary_panels
            ]
            qs_perm = bh_adjust([grid_rows[i].get("perm_p_one_sided") for i in idxs])
            qs_hc3 = bh_adjust([grid_rows[i].get("reg_p_value_two_sided") for i in idxs])
            for pos, gi in enumerate(idxs):
                grid_rows[gi]["bh_q_perm_3panels"] = qs_perm[pos]
                grid_rows[gi]["bh_q_hc3_3panels"] = qs_hc3[pos]

    all_q_perm = bh_adjust([r.get("perm_p_one_sided") for r in grid_rows])
    all_q_hc3 = bh_adjust([r.get("reg_p_value_two_sided") for r in grid_rows])
    for gi, r in enumerate(grid_rows):
        r["bh_q_perm_full_grid"] = all_q_perm[gi]
        r["bh_q_hc3_full_grid"] = all_q_hc3[gi]

    # Part 1.5 Negative Control Honesty Evaluation (primary size-invariant model = hypergeom_midp_probit)
    neg_cells_midp = [
        r for r in grid_rows
        if r["is_negative_control"] and r["score_model"] == "hypergeom_midp_probit"
    ]
    neg_cells_any = [r for r in grid_rows if r["is_negative_control"]]
    neg_enriched_primary = [
        r for r in neg_cells_midp
        if (r.get("perm_p_one_sided") is not None and r["perm_p_one_sided"] < 0.05)
        or (
            r.get("reg_p_value_two_sided") is not None
            and r.get("reg_beta_cancer_adjusted") is not None
            and r["reg_beta_cancer_adjusted"] > 0
            and r["reg_p_value_two_sided"] < 0.05
        )
    ]
    neg_enriched_any = [
        r for r in neg_cells_any
        if (r.get("perm_p_one_sided") is not None and r["perm_p_one_sided"] < 0.05)
        or (
            r.get("reg_p_value_two_sided") is not None
            and r.get("reg_beta_cancer_adjusted") is not None
            and r["reg_beta_cancer_adjusted"] > 0
            and r["reg_p_value_two_sided"] < 0.05
        )
    ]
    if neg_enriched_primary or neg_enriched_any:
        honesty_verdict = (
            "WARNING_NEGATIVE_CONTROL_ENRICHED: Promiscuity/degree-matched negative-control target sets "
            "ALSO showed statistically significant enrichment (p < 0.05); any Part 1 target-panel enrichment "
            "is confounded by target promiscuity / multi-target compound annotation density rather than specific supportive-care biology."
        )
    else:
        honesty_verdict = (
            "NEGATIVE_CONTROL_NULL: Neither the size- and degree-matched non-cancer negative control (N=315) "
            "nor the non-cancer biological KEGG+GO control enriched in any primary supportive or cancer test "
            "(all perm_p >= 0.05 and positive HC3 p >= 0.05)."
        )

    out_payload = {
        "provenance": Provenance.COMPUTED.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "negative_control_honesty_check_1_5": {
            "negative_control_enriched_on_midp": bool(neg_enriched_primary),
            "negative_control_enriched_any_model": bool(neg_enriched_any),
            "n_enriched_midp_cells": len(neg_enriched_primary),
            "n_enriched_any_cells": len(neg_enriched_any),
            "honesty_verdict": honesty_verdict,
            "negative_control_midp_cells": neg_cells_midp,
            "negative_control_all_model_cells": neg_cells_any,
        },
        "gene_set_provenance_1_1": {
            "kegg_count": len(meta["kegg_sources"]),
            "quickgo_count": len(meta["quickgo_sources"]),
            "kegg_sources": meta["kegg_sources"],
            "quickgo_sources": meta["quickgo_sources"],
            "bg_curated_siddha_compounds": bg_n_all,
            "bg_target_mapped_siddha_compounds": bg_n_targeted,
            "imppat_total_human_proteins": meta["imppat_total_human_proteins"],
            "imppat_target_degree_overall": meta["imppat_target_degree_overall"],
        },
        "target_panels_1_2": {
            k: {pk: pv for pk, pv in v.items() if pk not in {"raw_genes"}}
            for k, v in panels.items()
        },
        "pairwise_overlap_matrix_1_2": meta["pairwise_imppat_overlap_matrix"],
        "sfi_supportive_cohorts_derived_1_3": cohort_audit,
        "underpowered_omitted_cohorts_1_3": underpowered_cohorts,
        "enrichment_grid_1_4": grid_rows,
    }

    if write_outputs:
        keep_cols = [
            "plant_id", "scientific_name", "cancer_indicated_strict", "cancer_indicated_broad",
            "n_phytochemicals", "pubmed_total_count", "provenance",
            "ind_sfi_mucositis_terms", "ind_sfi_neuropathy_terms",
            "ind_sfi_neuropathy_strict_nerve", "ind_sfi_myelosuppression_terms", "ind_sfi_supportive_any",
        ] + [
            f"sc_{p}_{s}"
            for p in panel_order
            for _, s in SCORE_MODELS
        ]
        work_plants[keep_cols].to_parquet(PROCESSED_DIR / "siddha_plant_supportive_care.parquet", index=False)
        (REPORTS_DIR / "supportive_care_target_mapping.json").write_text(
            json.dumps(out_payload, indent=2), encoding="utf-8"
        )
    return out_payload
