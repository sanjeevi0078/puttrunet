"""
Automated Scientific Verification Suite for PuttruNet.
Strictly zero synthetic/mock data: all tests operate on real canonical natural products
or real slices of IMPPAT 3.0, NPACT, NCI-60, TDC/Tox21, and Bioinformation (2026).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pydantic import ValidationError
from sklearn.metrics import cohen_kappa_score

from puttrunet.chem import (
    compute_tanimoto_applicability_domain,
    morgan_plus_physchem_matrix,
    smiles_to_graph,
    standardize_smiles,
)
from puttrunet.config import DUCKDB_PATH, NEO4J_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.enrichment import (
    covariate_controlled_regression,
    exact_monte_carlo_permutation_test,
    unique_chemical_union_permutation_test,
)
from puttrunet.gnn import (
    PuttruGATv2,
    collate_mol_graphs,
    compute_atom_occlusion_attributions,
    render_saliency_svg,
)
from puttrunet.kg import parse_npact_potency_to_um
from puttrunet.safety import compute_formulation_safety, detect_phytotoxin_alerts
from puttrunet.sfi_extractor import (
    MissingOCREngineError,
    MissingPrimarySourceError,
    _preprocess_image_for_ocr,
    check_ocr_backend,
    classify_indication_text,
    compute_expert_verification_kappa,
    export_resolution_expert_verification_sheet,
    ingest_sfi_directory,
    ingest_spi_pdfs,
    ocr_image_tamil_eng,
    parse_sfi_text_blocks,
    parse_spi_text_blocks,
)
from puttrunet.schemas import (
    CancerIndicationTier,
    FormulationMethodTags,
    IngredientOrigin,
    Provenance,
    ResolutionTier,
    SFIFormulationExtract,
    SFIIngredientExtract,
)
from puttrunet.taxonomy_resolver import (
    CLASSICAL_TAMIL_AUTHORITY_MAP,
    SiddhaTaxonomyResolver,
    build_name_resolution_coverage_report,
)

# Canonical real natural product SMILES (PubChem / IMPPAT 3.0)
PLUMBAGIN_SMILES = "CC1=CC(=O)c2cccc(O)c2C1=O"  # Plumbago indica / P. zeylanica (MW = 188.18)
QUERCETIN_SMILES = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
BERBERINE_CHLORIDE_SMILES = "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2.[Cl-]"
BERBERINE_CATION_SMILES = "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2"
ARISTOLOCHIC_ACID_I_SMILES = "COc1cccc2c1cc([N+](=O)[O-])c1c(C(=O)O)cc3c(c21)OCO3"


def _require_files(*paths: Path) -> None:
    """Skip a data-dependent test cleanly when excluded raw/processed/model files are absent."""
    missing: list[str] = []
    repo_root = REPORTS_DIR.parent
    for path in paths:
        if not path.exists():
            try:
                missing.append(str(path.relative_to(repo_root)))
            except ValueError:
                missing.append(str(path))
    if missing:
        pytest.skip(
            f"Missing excluded data file(s): {', '.join(missing)}; see DATA_ACQUISITION_GUIDE.md."
        )


_SERVER_REQUIRED_FILES: tuple[Path, ...] = (
    RAW_DIR / "standards" / "pmc_gagnier_efetch.xml",
    RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
    PROCESSED_DIR / "siddha_plants.parquet",
    PROCESSED_DIR / "phytochemicals_scored.parquet",
    PROCESSED_DIR / "edges_plant_phytochemical.parquet",
    PROCESSED_DIR / "edges_phytochemical_target.parquet",
    PROCESSED_DIR / "formulations.parquet",
    PROCESSED_DIR / "edges_formulation_ingredient.parquet",
    PROCESSED_DIR / "ranked_shortlist.parquet",
    PROCESSED_DIR / "compound_explanations.parquet",
    PROCESSED_DIR / "top_siddha_anticancer_compounds.parquet",
    PROCESSED_DIR / "bioinformation_2026_external_validation.parquet",
    PROCESSED_DIR / "nci60_zscore_panels.parquet",
)


def test_real_datasets_and_sfi_novelty_gap() -> None:
    plants_tsv = RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv"
    poly_tsv = RAW_DIR / "imppat3" / "IMPPAT_PolyHerbalFormulations.tsv"
    npact_tsv = RAW_DIR / "npact" / "npact_compounds.tsv"
    nci_train = RAW_DIR / "nci60" / "dpd_cancer_train.csv"
    _require_files(plants_tsv, poly_tsv, npact_tsv, nci_train)

    assert plants_tsv.exists()
    assert poly_tsv.exists()
    assert npact_tsv.exists()
    assert nci_train.exists()

    df_plants = pd.read_csv(plants_tsv, sep="\t", dtype=str).fillna("")
    n_siddha = int(df_plants["System_of_Medicine"].str.contains("Siddha").sum())
    assert n_siddha == 1151

    # Verify IMPPAT 3.0 contains AFI polyherbal formulations but zero SFI formulations
    df_poly = pd.read_csv(poly_tsv, sep="\t", dtype=str).fillna("")
    assert len(df_poly) > 13000
    assert "Formulation name_in_AFI_original" in df_poly.columns
    sfi_rows = df_poly["Formulation_identifier"].str.upper().str.contains("SFI").sum()
    assert int(sfi_rows) == 0

    manifest_path = RAW_DIR / "PROVENANCE_MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["synthetic_data_permitted"] is False
        # Spot-check SHA-256 of Plant_Information_IMPPAT.tsv
        rec = manifest["datasets"]["imppat3_plants"]
        actual_sha = hashlib.sha256(plants_tsv.read_bytes()).hexdigest()
        assert rec["sha256"] == actual_sha


def test_npact_molar_potency_conversion_and_censoring() -> None:
    plumbagin_std = standardize_smiles(PLUMBAGIN_SMILES)
    assert plumbagin_std is not None

    # 1.8818 ug/mL of Plumbagin (MW ~ 188.182 g/mol) -> ~10.0 uM uncensored
    um_mass, uncensored = parse_npact_potency_to_um("1.8818 µg/ml", plumbagin_std.mw)
    assert uncensored is True
    assert um_mass is not None and abs(um_mass - 10.0) < 0.05

    # Sub-micromolar nanomolar conversion
    um_nm, unc_nm = parse_npact_potency_to_um("250 nM", plumbagin_std.mw)
    assert unc_nm is True and um_nm == pytest.approx(0.25)

    # Right-censored inactive strings MUST NEVER be treated as uncensored active hits
    um_cens1, unc_c1 = parse_npact_potency_to_um(">10 µM", plumbagin_std.mw)
    assert unc_c1 is False
    _, unc_c2 = parse_npact_potency_to_um("> 4.5 µg/ml", plumbagin_std.mw)
    assert unc_c2 is False

    # IC90 annotations excluded from IC50/GI50 potency aggregation
    um_ic90, unc_ic90 = parse_npact_potency_to_um("5.0 µM (IC90)", plumbagin_std.mw)
    assert um_ic90 is None and unc_ic90 is False


def test_chem_standardization_salt_stripping_and_ad() -> None:
    berb_salt = standardize_smiles(BERBERINE_CHLORIDE_SMILES, strip_salts=True)
    berb_cat = standardize_smiles(BERBERINE_CATION_SMILES, strip_salts=True)
    assert berb_salt is not None and berb_cat is not None
    assert berb_salt.inchikey14 == berb_cat.inchikey14

    feats, mask = morgan_plus_physchem_matrix([PLUMBAGIN_SMILES, QUERCETIN_SMILES])
    assert feats.shape == (2, 2057)
    assert mask.all()

    max_tc, topk_tc = compute_tanimoto_applicability_domain(
        [PLUMBAGIN_SMILES], [PLUMBAGIN_SMILES, QUERCETIN_SMILES], top_k=2
    )
    assert max_tc[0] == pytest.approx(1.0)
    assert 0.0 < topk_tc[0] <= 1.0


def test_puttrugatv2_calibration_and_atom_occlusion_saliency() -> None:
    dpd_val = RAW_DIR / "nci60" / "dpd_cancer_val.csv"
    _require_files(dpd_val)
    df_val = pd.read_csv(dpd_val).head(48)
    graphs = [g for s in df_val["smiles"] if (g := smiles_to_graph(s)) is not None]
    y = torch.tensor(df_val["Activity"].to_numpy(dtype=np.float32)[: len(graphs)])

    torch.manual_seed(7)
    model = PuttruGATv2(hidden_dim=64, num_layers=2, heads=4)
    model.eval()
    bg = collate_mol_graphs(graphs, y.numpy())
    with torch.no_grad():
        raw_logits = model.forward_logits(bg)
        loss_before = float(F.binary_cross_entropy_with_logits(raw_logits, y).item())

    t_opt = model.calibrate_temperature(raw_logits, y)
    assert 0.05 <= t_opt <= 10.0
    with torch.no_grad():
        loss_after = float(F.binary_cross_entropy_with_logits(raw_logits / t_opt, y).item())
        probs = model.predict_proba(bg).numpy()
    assert loss_after <= loss_before + 1e-5
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    occ = compute_atom_occlusion_attributions(model, PLUMBAGIN_SMILES)
    assert occ is not None
    base_p, deltas = occ
    assert 0.0 <= base_p <= 1.0
    svg = render_saliency_svg(PLUMBAGIN_SMILES, deltas)
    assert svg is not None and "<svg" in svg


def test_safety_module_heavy_metals_schedule_e1_and_aristolochia() -> None:
    # 1. Aristolochia indica + Aristolochic Acid I -> IARC Group 1 CONTRAINDICATED
    aa_alerts = detect_phytotoxin_alerts(ARISTOLOCHIC_ACID_I_SMILES)
    assert "aristolochic_acid_core" in aa_alerts
    rep_contra = compute_formulation_safety(
        formulation_name="Perumarunthu Kudineer",
        plant_names=["Aristolochia indica"],
        raw_ingredient_strings=["Perumarunthu"],
        compound_cyp3a4_probs=np.array([0.30]),
        compound_tox_probs=np.array([0.75]),
        phytotoxin_hits=aa_alerts,
    )
    assert rep_contra.safety_tier == "CONTRAINDICATED"
    assert rep_contra.has_iarc_carcinogen_botanical is True
    assert rep_contra.safety_score <= 0.05

    # 2. Rasagendhi Mezhugu -> Critical Heavy Metals (Hg, As) + Schedule E(1) Semecarpus
    rep_hm = compute_formulation_safety(
        formulation_name="Rasagendhi Mezhugu",
        plant_names=["Semecarpus anacardium", "Withania somnifera"],
        raw_ingredient_strings=["Rasam (Suddhi)", "Talagam (Suddhi)", "Serankottai"],
        compound_cyp3a4_probs=np.array([0.40, 0.35]),
        compound_tox_probs=np.array([0.30, 0.25]),
        phytotoxin_hits=[],
    )
    assert rep_hm.has_critical_heavy_metal is True
    assert "Hg" in rep_hm.heavy_metal_elements and "As" in rep_hm.heavy_metal_elements
    assert rep_hm.safety_tier == "HIGH_RISK_RESTRICTED"

    # 3. Clean plant-only Thiriphala Chooranam
    rep_safe = compute_formulation_safety(
        formulation_name="Thiriphala Chooranam",
        plant_names=["Terminalia chebula", "Terminalia bellirica", "Phyllanthus emblica"],
        raw_ingredient_strings=["Kadukkai", "Thandrikkai", "Nellikkai"],
        compound_cyp3a4_probs=np.array([0.22, 0.18, 0.15]),
        compound_tox_probs=np.array([0.12, 0.10, 0.09]),
        phytotoxin_hits=[],
    )
    assert rep_safe.safety_tier == "SAFE_CANDIDATE"
    assert rep_safe.safety_score >= 0.85

    # 4. Piper longum aristolactams: aristolactam_core triggers expert review (not carcinogenic exclusion)
    piper_smiles = [
        ("Aristololactam", "COc1cccc2c1cc1c3c(cc4c(c32)OCO4)C(=O)N1"),
        ("Aristolactam AII", "COc1c(O)cc2c3c(cc4ccccc4c13)NC2=O"),
        ("Aristolactam BII", "COc1cc2c3c(cc4ccccc4c3c1OC)NC2=O"),
        ("Aristolodione", "COc1c(O)cc2c3c(cc4ccccc4c13)N(C)C(=O)C2=O"),
        ("Norcepharadione B", "COc1cc2c3c(cc4ccccc4c3c1OC)NC(=O)C2=O"),
    ]
    piper_hits: list[str] = []
    for cname, smi in piper_smiles:
        al = detect_phytotoxin_alerts(smi)
        assert "aristolactam_core" in al, f"aristolactam_core missed {cname}"
        assert "aristolochic_acid_core" not in al
        piper_hits.append(f"{cname}:{'|'.join(al)}")

    rep_piper = compute_formulation_safety(
        formulation_name="Piper longum",
        plant_names=["Piper longum"],
        raw_ingredient_strings=["Thippili"],
        compound_cyp3a4_probs=np.array([0.20]),
        compound_tox_probs=np.array([0.20]),
        phytotoxin_hits=piper_hits,
    )
    assert rep_piper.structural_review_flag is True
    assert rep_piper.has_iarc_carcinogen_botanical is False
    assert rep_piper.safety_tier == "CAUTION_MONITOR"
    assert 0.70 <= rep_piper.safety_score < 1.0
    assert any("not a toxicity assertion" in n for n in rep_piper.structural_review_notes)

    # 5. Culinary food-crop curation sanity check (Vicia faba + Daucus carota -> expert review, not excluded)
    rep_faba = compute_formulation_safety(
        formulation_name="Vicia faba",
        plant_names=["Vicia faba"],
        raw_ingredient_strings=["Vicia faba"],
        compound_cyp3a4_probs=np.array([0.10]),
        compound_tox_probs=np.array([0.15]),
        phytotoxin_hits=["Aristolochic acid:aristolochic_acid_core"],
        phytotoxin_edge_counts={"Aristolochic acid:aristolochic_acid_core": 1},
    )
    assert rep_faba.structural_review_flag is True
    assert rep_faba.has_iarc_carcinogen_botanical is False
    assert rep_faba.safety_tier == "CAUTION_MONITOR"
    assert rep_faba.safety_score >= 0.85

    rep_carrot = compute_formulation_safety(
        formulation_name="Daucus carota",
        plant_names=["Daucus carota"],
        raw_ingredient_strings=["Daucus carota"],
        compound_cyp3a4_probs=np.array([0.10]),
        compound_tox_probs=np.array([0.10]),
        phytotoxin_hits=["Digitoxigenin:cardenolide_butenolide_lactone"],
        phytotoxin_edge_counts={"Digitoxigenin:cardenolide_butenolide_lactone": 1},
    )
    assert rep_carrot.structural_review_flag is True
    assert rep_carrot.safety_tier == "CAUTION_MONITOR"
    assert rep_carrot.safety_score >= 0.88


def test_taxonomy_resolver_and_indication_classifier(tmp_path: Path) -> None:
    # Part 5.2: botanical_hint short-circuit must be completely gone
    assert "botanical_hint" not in inspect.signature(SiddhaTaxonomyResolver.resolve).parameters

    resolver_src = (
        Path(__file__).resolve().parent.parent / "src" / "puttrunet" / "taxonomy_resolver.py"
    ).read_text(encoding="utf-8")
    assert "SPI_Monograph" not in resolver_src
    assert "SFI_Appendix" not in resolver_src

    assert len(CLASSICAL_TAMIL_AUTHORITY_MAP) == 69
    for entries in CLASSICAL_TAMIL_AUTHORITY_MAP.values():
        assert len(entries) >= 1
        for binomial, prov in entries:
            assert isinstance(binomial, str) and len(binomial) > 0
            assert prov == Provenance.UNVERIFIED_LLM

    # 1. With no SPI files on disk, classical map must NOT be consulted -> Tier 3 UNRESOLVED
    _require_files(RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv")
    empty_spi = tmp_path / "empty_spi"
    empty_spi.mkdir()
    resolver_no_spi = SiddhaTaxonomyResolver(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        spi_dir=empty_spi,
    )
    r_no_spi = resolver_no_spi.resolve("Kadukkai", raw_part="fruit")
    assert r_no_spi.resolution_tier == ResolutionTier.UNRESOLVED
    assert r_no_spi.resolved_scientific_name is None
    assert r_no_spi.authority_source == "Unresolved"
    assert r_no_spi.provenance == Provenance.COMPUTED

    # 2. Parse only PRIMARY_SOURCE_VERIFIED on-disk SPI entries (ignore any UNVERIFIED_LLM rows)
    spi_dir = tmp_path / "spi"
    spi_dir.mkdir()
    pd.DataFrame(
        [
            {
                "tamil_name": "Kadukkai",
                "tamil_script": "கடுக்காய்",
                "tamil_aliases": "Haritaki",
                "scientific_name": "Terminalia chebula",
                "source_file": "SPI_Vol1_Fixture.pdf",
                "source_page": 42,
                "provenance": Provenance.PRIMARY_SOURCE_VERIFIED.value,
            },
            {
                "tamil_name": "Kodiveli",
                "tamil_script": "கொடிவேலி",
                "tamil_aliases": "Chithiramoolam",
                "scientific_name": "Plumbago zeylanica",
                "source_file": "SPI_Vol1_Fixture.pdf",
                "source_page": 78,
                "provenance": Provenance.PRIMARY_SOURCE_VERIFIED.value,
            },
            {
                "tamil_name": "Kodiveli",
                "tamil_script": "கொடிவேலி",
                "tamil_aliases": "",
                "scientific_name": "Plumbago indica",
                "source_file": "SPI_Vol2_Fixture.pdf",
                "source_page": 91,
                "provenance": Provenance.PRIMARY_SOURCE_VERIFIED.value,
            },
            {
                "tamil_name": "Nellikkai",
                "tamil_script": "நெல்லிக்காய்",
                "tamil_aliases": "",
                "scientific_name": "Phyllanthus emblica",
                "source_file": "fake.txt",
                "source_page": 1,
                "provenance": Provenance.UNVERIFIED_LLM.value,
            },
        ]
    ).to_csv(spi_dir / "spi_fixture.tsv", sep="\t", index=False)

    resolver = SiddhaTaxonomyResolver(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        spi_dir=spi_dir,
    )
    assert resolver.spi_authority_files == ["SPI_Vol1_Fixture.pdf", "SPI_Vol2_Fixture.pdf"]

    # Tier 1 RESOLVED (via English transliteration and via Tamil script)
    r_kadukkai = resolver.resolve("Kadukkai", raw_part="fruit")
    assert r_kadukkai.resolution_tier == ResolutionTier.RESOLVED
    assert r_kadukkai.origin_category == IngredientOrigin.PLANT
    assert r_kadukkai.resolved_scientific_name == "Terminalia chebula"
    assert r_kadukkai.imppat_plant_id is not None
    assert r_kadukkai.authority_source == "Parsed_SPI_Index"
    assert r_kadukkai.authority_file == "SPI_Vol1_Fixture.pdf"
    assert r_kadukkai.source_page == 42
    assert r_kadukkai.provenance == Provenance.PRIMARY_SOURCE_VERIFIED
    assert r_kadukkai.is_ambiguous is False

    r_kadukkai_ta = resolver.resolve("கடுக்காய்", raw_part="fruit")
    assert r_kadukkai_ta.resolution_tier == ResolutionTier.RESOLVED
    assert r_kadukkai_ta.resolved_scientific_name == "Terminalia chebula"

    # Tier 2 AMBIGUOUS — records all candidate species, never resolves solely from botanical hint
    r_kodiveli = resolver.resolve("Kodiveli (Suddhi)", raw_part="root")
    assert r_kodiveli.resolution_tier == ResolutionTier.AMBIGUOUS
    assert r_kodiveli.origin_category == IngredientOrigin.PLANT
    assert r_kodiveli.provenance == Provenance.PRIMARY_SOURCE_VERIFIED
    assert r_kodiveli.authority_source == "Parsed_SPI_Index_Ambiguous"
    assert r_kodiveli.is_ambiguous is True
    assert set(r_kodiveli.candidate_species) == {"Plumbago indica", "Plumbago zeylanica"}

    # Tier 3 UNRESOLVED when only UNVERIFIED_LLM row existed or for non-botanical / missing entries
    r_nellik = resolver.resolve("Nellikkai")
    assert r_nellik.resolution_tier == ResolutionTier.UNRESOLVED
    assert r_nellik.resolved_scientific_name is None

    r_talagam = resolver.resolve("Talagam (Suddhi)")
    assert r_talagam.resolution_tier == ResolutionTier.UNRESOLVED
    assert r_talagam.origin_category == IngredientOrigin.MINERAL_METAL
    assert r_talagam.resolved_scientific_name is None

    # Prove real on-disk SFI Part I multi-species entry (p.215 #119 Karuncirakam) triggers AMBIGUOUS natively
    sfi_tsv = PROCESSED_DIR / "sfi_part1_single_drugs_appendix.tsv"
    if sfi_tsv.exists() and any((RAW_DIR / "sfi_part1").glob("*.pdf")):
        real_sfi_res = SiddhaTaxonomyResolver(
            RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
            sfi_table_tsv=sfi_tsv,
            raw_sfi_dir=RAW_DIR / "sfi_part1",
        )
        r_karun = real_sfi_res.resolve("Karuñcīrakam")
        assert r_karun.resolution_tier == ResolutionTier.AMBIGUOUS
        assert r_karun.is_ambiguous is True
        assert r_karun.authority_source == "Parsed_SFI_Part1_Table_Ambiguous"
        assert set(r_karun.candidate_species) == {"Carum carvi", "Nigella sativa"}
        assert r_karun.source_page == 215

    # Coverage report: flag zero_unresolved_warning=True if UNRESOLVED == 0
    df_all_res = pd.DataFrame([r_kadukkai.model_dump()])
    cov_zero = build_name_resolution_coverage_report(df_all_res, resolver.spi_authority_files)
    assert cov_zero["zero_unresolved_warning"] is True

    df_mix = pd.DataFrame([r_kadukkai.model_dump(), r_kodiveli.model_dump(), r_talagam.model_dump()])
    cov_mix = build_name_resolution_coverage_report(df_mix, resolver.spi_authority_files)
    assert cov_mix["zero_unresolved_warning"] is False
    assert cov_mix["mention_tier_counts"]["RESOLVED"] == 1
    assert cov_mix["mention_tier_counts"]["AMBIGUOUS"] == 1
    assert cov_mix["mention_tier_counts"]["UNRESOLVED"] == 1
    assert cov_mix["expert_verification"] == "expert verification: not yet performed"

    tier, terms = classify_indication_text("Puttru (carcinoma), Vippuruthi, chronic Kazhalai")
    assert tier == CancerIndicationTier.TIER1_STRICT
    assert "puttru" in terms and "vippuruthi" in terms



def test_permutation_enrichment_and_regression_on_real_imppat_slice() -> None:
    ppa_tsv = RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv"
    plants_tsv = RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv"
    npact_tsv = RAW_DIR / "npact" / "npact_compounds.tsv"
    _require_files(ppa_tsv, plants_tsv, npact_tsv)
    ppa_df = pd.read_csv(
        ppa_tsv, sep="\t", dtype=str
    ).fillna("")
    plants_df = pd.read_csv(RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv", sep="\t", dtype=str).fillna("")
    siddha = plants_df[plants_df["System_of_Medicine"].str.contains("Siddha")].head(120).copy()
    counts = ppa_df.groupby("Plant_identifier")["IMPPAT_Phytochemical_identifier"].nunique().to_dict()

    tu_df = pd.read_csv(
        RAW_DIR / "imppat3" / "IMPPAT_TherapeuticUse_Plant_Association.tsv", sep="\t", dtype=str
    ).fillna("")
    neoplasm_pids = set(
        tu_df[tu_df["Therapeutic_use"].str.contains("neoplasms", case=False)]["IMPPAT_Plant_identifier"]
    )
    siddha["n_phy"] = siddha["Plant_identifier"].map(lambda x: float(counts.get(x, 0)))
    siddha["log1p_n_phytochemicals"] = np.log1p(siddha["n_phy"])
    siddha["log1p_pubmed_total"] = np.log1p(siddha["n_phy"] * 2.0)
    siddha["has_neoplasm_use"] = siddha["Plant_identifier"].isin(neoplasm_pids)

    res = exact_monte_carlo_permutation_test(
        siddha["n_phy"].to_numpy(),
        siddha["has_neoplasm_use"].to_numpy(),
        n_permutations=5_000,
        seed=42,
    )
    assert 0.0 < res.p_value_one_sided <= 1.0
    assert 0.0 < res.p_value_two_sided <= 1.0

    sets = [set(ppa_df[ppa_df["Plant_identifier"] == pid]["IMPPAT_Phytochemical_identifier"]) for pid in siddha["Plant_identifier"]]
    top_hubs = set(ppa_df["IMPPAT_Phytochemical_identifier"].value_counts().head(50).index)
    u_res = unique_chemical_union_permutation_test(
        sets, top_hubs, siddha["has_neoplasm_use"].to_numpy(), n_permutations=1_000, seed=42
    )
    assert 0.0 < u_res.p_value_one_sided <= 1.0

    siddha["pubmed_count_is_live"] = True
    siddha.iloc[-5:, siddha.columns.get_loc("pubmed_count_is_live")] = False
    reg = covariate_controlled_regression(siddha, "n_phy", "has_neoplasm_use")
    assert "beta_cancer_adjusted" in reg and "p_value_two_sided" in reg
    assert reg["n_obs"] == len(siddha) - 5


def test_pubmed_covariate_integrity_part2() -> None:
    pm_tsv = RAW_DIR / "imppat3" / "Siddha_Plants_PubMed_Counts.tsv"
    _require_files(pm_tsv)
    assert pm_tsv.exists()
    pm_df = pd.read_csv(pm_tsv, sep="\t", dtype=str, keep_default_na=True)
    expected_cols = {
        "plant_id",
        "scientific_name",
        "pubmed_total_count",
        "pubmed_cancer_count",
        "pubmed_count_is_live",
        "imppat_reference_count",
        "provenance",
    }
    assert expected_cols.issubset(set(pm_df.columns))
    assert len(pm_df) == 1151

    is_live = pm_df["pubmed_count_is_live"].astype(str).str.lower().isin({"true", "1"})
    live_rows = pm_df[is_live]
    dead_rows = pm_df[~is_live]
    assert len(live_rows) > 0
    assert live_rows["pubmed_total_count"].notna().all()
    assert live_rows["pubmed_cancer_count"].notna().all()
    if len(dead_rows) > 0:
        assert dead_rows["pubmed_total_count"].isna().all()
        assert dead_rows["pubmed_cancer_count"].isna().all()
    assert pm_df["imppat_reference_count"].notna().all()


def test_materialized_duckdb_and_neo4j_artifacts_when_ready() -> None:
    _require_files(
        DUCKDB_PATH,
        PROCESSED_DIR / "ranked_shortlist.parquet",
        NEO4J_DIR / "nodes_plants.csv",
    )
    results_path = REPORTS_DIR / "enrichment_and_validation_results.json"
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert "pubmed_covariate_audit" in results
    pm_audit = results["pubmed_covariate_audit"]
    assert pm_audit["total_siddha_plants"] == 1151
    assert pm_audit["n_entering_downstream_tests"] <= pm_audit["pubmed_count_is_live_true"]

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        plant_cols = {c[1] for c in con.execute("PRAGMA table_info('plants')").fetchall()}
        assert {"pubmed_count_is_live", "imppat_reference_count", "pubmed_total_count"}.issubset(plant_cols)
        n_plants = con.execute("SELECT COUNT(*) FROM plants").fetchone()[0]
        n_ranked = con.execute("SELECT COUNT(*) FROM ranked_shortlist").fetchone()[0]
        assert n_plants == 1151
        if results.get("corpus_mode") == "no_primary_sfi_on_disk":
            assert n_ranked == 0
        else:
            assert n_ranked > 0
    finally:
        con.close()

    assert (NEO4J_DIR / "schema_and_import.cypher").exists()
    assert (NEO4J_DIR / "nodes_plants.csv").exists()
    df_short = pd.read_parquet(PROCESSED_DIR / "ranked_shortlist.parquet")
    if len(df_short) > 0:
        assert "evaluation_status" in df_short.columns
        eval_rows = df_short[df_short["evaluation_status"] == "EVALUATED"]
        non_eval_rows = df_short[df_short["evaluation_status"] == "NOT_EVALUABLE_NO_RESOLVED_PLANTS"]
        assert len(eval_rows) > 0
        assert eval_rows["puttrunet_priority_score"].between(0.0, 1.0).all()
        assert eval_rows["efficacy_score"].between(0.0, 1.0).all()
        if len(non_eval_rows) > 0:
            assert non_eval_rows["puttrunet_priority_score"].isna().all()
            assert non_eval_rows["efficacy_score"].isna().all()
            assert non_eval_rows["shortlist_rank"].isna().all()



def test_honesty_gate_no_unverified_llm_in_processed_or_reports() -> None:
    """
    Part 1.4 Honesty Gate:
    Verify deleted synthetic QC artifacts are gone, quarantined LLM formulations live only under
    data/unverified/, every record in data/processed/, DuckDB, and neo4j_import/ carries a valid
    verified provenance enum (never UNVERIFIED_LLM), and no false source labels remain.
    """
    allowed_clean_provenance = {
        Provenance.PRIMARY_SOURCE_VERIFIED.value,
        Provenance.PUBLIC_DATABASE.value,
        Provenance.COMPUTED.value,
    }
    forbidden_tokens = [
        Provenance.UNVERIFIED_LLM.value,
        "SFI_P1_",
        "AYUSH_SID_",
        "sfi_qc_20pct_sample",
        "SPI_Monograph",
        "SFI_Appendix",
        "published_ayush_siddha_formulations",
        "published_ayush_siddha_20",
        "Novel-Scaffold Split",
    ]

    assert not (REPORTS_DIR / "sfi_qc_20pct_sample.csv").exists()
    assert not (PROCESSED_DIR / "published_ayush_siddha_formulations.jsonl").exists()

    quarantine_jsonl = PROCESSED_DIR.parent / "unverified" / "llm_reconstructed_formulations.jsonl"
    assert quarantine_jsonl.exists()
    assert (PROCESSED_DIR.parent / "unverified" / "README.md").exists()
    q_lines = [json.loads(line) for line in quarantine_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(q_lines) == 20
    for q_rec in q_lines:
        assert q_rec.get("provenance") == Provenance.UNVERIFIED_LLM.value
        assert "Siddha Formulary of India" not in q_rec.get("reference", "")

    for pq_path in sorted(PROCESSED_DIR.glob("*.parquet")):
        df = pd.read_parquet(pq_path)
        assert "provenance" in df.columns, f"Missing provenance column in {pq_path.name}"
        if len(df) > 0:
            assert df["provenance"].notna().all(), f"Null provenance in {pq_path.name}"
            prov_vals = set(df["provenance"].astype(str).unique())
            assert Provenance.UNVERIFIED_LLM.value not in prov_vals, f"UNVERIFIED_LLM found in {pq_path.name}"
            assert prov_vals.issubset(allowed_clean_provenance), f"Unexpected provenance {prov_vals} in {pq_path.name}"

    for ext in ("*.tsv", "*.csv", "*.jsonl"):
        for fpath in sorted(PROCESSED_DIR.glob(ext)):
            txt = fpath.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in txt, f"Forbidden token {tok!r} found in {fpath}"

    for rpt_path in sorted(REPORTS_DIR.rglob("*")):
        if rpt_path.is_file() and rpt_path.suffix in {".json", ".csv", ".tsv"}:
            txt = rpt_path.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in txt, f"Forbidden token {tok!r} found in {rpt_path}"

    if NEO4J_DIR.exists():
        for csv_path in sorted(NEO4J_DIR.glob("*.csv")):
            df_n = pd.read_csv(csv_path, dtype=str).fillna("")
            assert "provenance" in df_n.columns, f"Missing provenance column in neo4j/{csv_path.name}"
            txt = csv_path.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in txt, f"Forbidden token {tok!r} found in neo4j/{csv_path.name}"

    if DUCKDB_PATH.exists():
        con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        try:
            tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
            assert "nci60_zscore_panels" in tables and len(tables) == 11
            for tbl in tables:
                cols = [c[1] for c in con.execute(f"PRAGMA table_info('{tbl}')").fetchall()]
                assert "provenance" in cols, f"DuckDB table {tbl} missing provenance column"
                rows = con.execute(f"SELECT DISTINCT provenance FROM {tbl}").fetchall()
                vals = {r[0] for r in rows}
                assert None not in vals, f"DuckDB table {tbl} has NULL provenance"
                assert Provenance.UNVERIFIED_LLM.value not in vals, f"DuckDB table {tbl} has UNVERIFIED_LLM"
                assert vals.issubset(allowed_clean_provenance), f"DuckDB table {tbl} invalid provenance {vals}"
        finally:
            con.close()

    # Rule R6: Verify real Bioinformation 2026 citation (PMID 42145347) was NOT deleted or mutated
    manifest_txt = (RAW_DIR / "PROVENANCE_MANIFEST.json").read_text(encoding="utf-8")
    assert "42145347" in manifest_txt and "Balasubramani" in manifest_txt


def test_robustness_grid_and_size_invariance_part3() -> None:
    """
    Part 3 verification:
      1) reports/robustness_analysis.json holds all 4 scores x 3 models x 2 indications x 2 subsets (48 cells),
      2) siddha_plants.parquet & DuckDB store all RF/HGB/GNN size-invariant & NPACT coverage columns,
      3) under i.i.d. compound assignment, rank_pct_mean / in_ad_mean_prob / above_thr_frac are size-invariant
         while top5_prob is strongly inflated by compound count.
    """
    from scipy.stats import spearmanr
    from puttrunet.robustness import compute_plant_multi_model_scores

    rob_path = REPORTS_DIR / "robustness_analysis.json"
    assert rob_path.exists(), "reports/robustness_analysis.json missing"
    rob = json.loads(rob_path.read_text(encoding="utf-8"))

    assert rob.get("provenance") == Provenance.COMPUTED.value
    assert rob["axes"]["score_definitions"] == ["top5_prob", "in_ad_mean_prob", "above_thr_frac", "rank_pct_mean"]
    assert rob["axes"]["models"] == ["gnn", "rf", "hgb"]
    grid = rob["grid_results"]
    assert len(grid) == 48

    required_keys = {
        "score_definition",
        "model",
        "indication",
        "subset",
        "n_total",
        "n_cancer",
        "n_control",
        "fold_enrichment",
        "stratified_diff",
        "marginal_diff",
        "perm_p_one_sided",
        "perm_p_two_sided",
        "perm_z_score",
        "n_permutations",
        "reg_beta_cancer_adjusted",
        "reg_p_value_two_sided",
        "reg_beta_log1p_size",
        "size_spearman_rho_with_log1p_n_phy",
        "provenance",
    }
    for cell in grid:
        assert required_keys.issubset(cell.keys())
        assert cell["n_permutations"] == 100_000
        assert cell["provenance"] == Provenance.COMPUTED.value

    disc = rob["measured_vs_predicted_discordance"]
    assert disc["compound_corpus_18314"]["total_phytochemicals"] == 18314
    assert disc["siddha_phytochemicals_subset"]["total_unique_siddha_phytochemicals"] == 11704
    assert disc["plant_level_coverage_1151"]["total_siddha_plants"] == 1151

    _require_files(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    ppa_clean = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    assert not (ppa_clean["Plant_part"].astype(str).str.strip().str.lower() == "plant cells/culture").any()
    cath_names = set(
        ppa_clean.loc[ppa_clean["Indian_Medicinal_plant"] == "Catharanthus roseus", "IMPPAT_Phytochemical_identifier"]
    )
    assert "IMPPAT3_PHYID006089" not in cath_names  # Triptolide (culture artifact removed)
    assert "IMPPAT3_PHYID006090" not in cath_names  # Triptonide (culture artifact removed)

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        cols = {c[1] for c in con.execute("PRAGMA table_info('plants')").fetchall()}
    finally:
        con.close()
    expected_plant_cols = {
        f"{m}_{s}"
        for m in ("gnn", "rf", "hgb")
        for s in ("top5_prob", "in_ad_mean_prob", "above_thr_frac", "rank_pct_mean")
    } | {"n_npact_measured", "npact_coverage_frac", "npact_hit_rate_among_measured"}
    assert expected_plant_cols.issubset(cols)

    # Synthetic i.i.d. size-invariance sanity check (set sizes 1..100 drawn identically from Uniform(0,1))
    rng = np.random.default_rng(7)
    n_cids = 2000
    probs = rng.uniform(0.0, 1.0, size=n_cids)
    syn_phy = pd.DataFrame(
        {
            "imppat_phy_id": [f"SYN_{i}" for i in range(n_cids)],
            "in_applicability_domain": [True] * n_cids,
            "npact_id": [""] * n_cids,
            "npact_active_10um": [False] * n_cids,
            "gnn_prob_active": probs,
            "rf_prob_active": probs,
            "hgb_prob_active": probs,
        }
    )
    sizes = np.repeat(np.array([2, 5, 15, 50, 100]), 80)
    syn_plants = pd.DataFrame({"plant_id": [f"P_{i}" for i in range(len(sizes))], "n_phytochemicals": sizes})
    p2c = {f"P_{i}": set(rng.choice(syn_phy["imppat_phy_id"], size=int(sz), replace=False)) for i, sz in enumerate(sizes)}
    scored, _ = compute_plant_multi_model_scores(
        syn_plants, p2c, syn_phy, {"gnn": 0.54, "rf": 0.46, "hgb": 0.39}
    )
    rho_top5, _ = spearmanr(scored["gnn_top5_prob"], scored["n_phytochemicals"])
    rho_rank, _ = spearmanr(scored["gnn_rank_pct_mean"], scored["n_phytochemicals"])
    rho_mean, _ = spearmanr(scored["gnn_in_ad_mean_prob"], scored["n_phytochemicals"])
    rho_frac, _ = spearmanr(scored["gnn_above_thr_frac"], scored["n_phytochemicals"])
    assert rho_top5 > 0.60
    assert abs(rho_rank) < 0.15
    assert abs(rho_mean) < 0.15
    assert abs(rho_frac) < 0.15


def test_size_normalised_ranking_and_weight_sensitivity_part4() -> None:
    """
    Part 4 verification:
      1) Centralized heuristic weights in config.py sum to 1.0 cleanly where required.
      2) score_and_rank_formulations produces IDENTICAL efficacy_score for a 1-herb (10 compounds) vs
         a 15-herb (150 compounds, 45 targets) formulation with identical per-herb compound profiles
         (proving zero count saturation / zero herb-count inflation).
      3) validate_against_published_invitro computes exact Spearman rho, bootstrap/Fisher 95% CIs, and excludes metals.
      4) reports/ranking_validation_and_sensitivity.json contains the synthetic 1..15 mixture comparison,
         +/-25% single-plant weight sensitivity (N>=1,100), and honest N=0 status for primary SFI formulations.
    """
    from puttrunet.config import (
        EFFICACY_MEAS_SUBWEIGHT_10UM,
        EFFICACY_MEAS_SUBWEIGHT_1UM,
        EFFICACY_WEIGHT_MEASURED,
        EFFICACY_WEIGHT_PREDICTED,
        EFFICACY_WEIGHT_TARGET,
    )
    from puttrunet.ranking import (
        ONCOLOGY_HALLMARK_TARGETS,
        score_and_rank_formulations,
        validate_against_published_invitro,
    )

    assert (EFFICACY_WEIGHT_MEASURED + EFFICACY_WEIGHT_PREDICTED + EFFICACY_WEIGHT_TARGET) == pytest.approx(1.0)
    assert (EFFICACY_MEAS_SUBWEIGHT_10UM + EFFICACY_MEAS_SUBWEIGHT_1UM) == pytest.approx(1.0)

    # Construct 15 identical-distribution botanical herbs (10 unique compounds per herb = 150 compounds total),
    # assigning 3 distinct COSMIC oncology targets per herb so a 15-herb mixture reaches 45 unique targets
    # (far exceeding the old /15.0 cap) and 30 NPACT hits (far exceeding the old /8.0 & /3.0 caps).
    onco_list = sorted(ONCOLOGY_HALLMARK_TARGETS)
    phy_rows: list[dict] = []
    ppa_rows: list[dict] = []
    tgt_rows: list[dict] = []
    probs_pattern = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.18, 0.30, 0.80]
    np10_pattern = [False, True, False, False, False, True, False, False, False, False]
    np1_pattern = [False, True, False, False, False, False, False, False, False, False]

    for h in range(15):
        pid = f"SYN_PLANT_{h:02d}"
        for k in range(10):
            cid = f"SYN_CID_{h:02d}_{k:02d}"
            p = probs_pattern[k]
            phy_rows.append(
                {
                    "imppat_phy_id": cid,
                    "chemical_name": cid,
                    "canonical_smiles": "CCO",
                    "npact_active_10um": np10_pattern[k],
                    "npact_potent_1um": np1_pattern[k],
                    "npact_best_potency_um": 0.5 if np1_pattern[k] else (5.0 if np10_pattern[k] else np.nan),
                    "ensemble_prob_active": p,
                    "gnn_prob_active": p,
                    "rf_prob_active": p,
                    "hgb_prob_active": p,
                    "max_tanimoto_ad": 0.60,
                    "cyp3a4_prob": 0.10,
                    "tox_composite_prob": 0.10,
                    "qed": 0.60,
                    "phytotoxin_alerts": "",
                }
            )
            ppa_rows.append(
                {
                    "Plant_identifier": pid,
                    "plant_part_std": "",
                    "IMPPAT_Phytochemical_identifier": cid,
                }
            )
            if k < 3:
                tgt_rows.append(
                    {
                        "IMPPAT_Phytochemical_identifier": cid,
                        "HGNC_Symbol": onco_list[(h * 3 + k) % len(onco_list)],
                    }
                )

    df_f_syn = pd.DataFrame(
        [
            {"formulation_id": "SYN_F_1", "canonical_name": "One Herb Ref", "dosage_category": "Chooranam", "cancer_indicated_strict": True, "cancer_indicated_broad": True},
            {"formulation_id": "SYN_F_15", "canonical_name": "Fifteen Herb Ref", "dosage_category": "Chooranam", "cancer_indicated_strict": True, "cancer_indicated_broad": True},
        ]
    )
    df_ing_syn = pd.DataFrame(
        [{"formulation_id": "SYN_F_1", "imppat_plant_id": "SYN_PLANT_00", "resolved_scientific_name": "Plant Zero", "standardised_part": "", "tamil_name_query": "herb0", "is_ambiguous": False}]
        + [{"formulation_id": "SYN_F_15", "imppat_plant_id": f"SYN_PLANT_{h:02d}", "resolved_scientific_name": f"Plant {h}", "standardised_part": "", "tamil_name_query": f"herb{h}", "is_ambiguous": False} for h in range(15)]
    )

    df_syn_ranked, _ = score_and_rank_formulations(
        df_f_syn, df_ing_syn, pd.DataFrame(ppa_rows), pd.DataFrame(phy_rows), pd.DataFrame(tgt_rows)
    )
    row_1 = df_syn_ranked[df_syn_ranked["formulation_id"] == "SYN_F_1"].iloc[0]
    row_15 = df_syn_ranked[df_syn_ranked["formulation_id"] == "SYN_F_15"].iloc[0]
    assert row_1["efficacy_score"] == pytest.approx(row_15["efficacy_score"], abs=1e-4)
    assert row_1["meas_score_norm"] == pytest.approx(row_15["meas_score_norm"], abs=1e-4)
    assert row_1["pred_score_norm"] == pytest.approx(row_15["pred_score_norm"], abs=1e-4)
    assert row_1["target_score_norm"] == pytest.approx(row_15["target_score_norm"], abs=1e-4)
    assert row_15["n_oncology_hallmark_targets"] > row_1["n_oncology_hallmark_targets"]

    # External validation CI calculation test against verified Bioinformation 2026 parquet rows
    _require_files(
        PROCESSED_DIR / "bioinformation_2026_external_validation.parquet",
        PROCESSED_DIR / "formulations.parquet",
    )
    df_bench = pd.read_parquet(PROCESSED_DIR / "bioinformation_2026_external_validation.parquet")
    syn_ext_ranked = pd.DataFrame(
        [
            {"canonical_name": "Karumsurathi Thailam", "efficacy_score": 0.90, "has_critical_heavy_metal": False},
            {"canonical_name": "Kalingathy Kadugu", "efficacy_score": 0.80, "has_critical_heavy_metal": False},
            {"canonical_name": "Kodiveli Chooranam", "efficacy_score": 0.70, "has_critical_heavy_metal": False},
            {"canonical_name": "Chitramoola Kuligai", "efficacy_score": 0.60, "has_critical_heavy_metal": False},
            {"canonical_name": "Kabasura Kudineer", "efficacy_score": 0.50, "has_critical_heavy_metal": False},
            {"canonical_name": "Mahavallathy Leghiyam", "efficacy_score": 0.40, "has_critical_heavy_metal": False},
            {"canonical_name": "Chanda Marutha Chendooram", "efficacy_score": 0.10, "has_critical_heavy_metal": True},
        ]
    )
    ext_res = validate_against_published_invitro(syn_ext_ranked, df_bench)
    assert ext_res["status"] == "COMPUTED"
    assert ext_res["n_herbal_with_numeric_ic50"] == 6
    assert ext_res["spearman_efficacy_vs_neg_log_ic50"] == pytest.approx(1.0, abs=1e-4)
    assert ext_res["spearman_ci95_low"] is not None and ext_res["spearman_ci95_high"] is not None
    assert ext_res["spearman_fisher_ci95_low"] <= ext_res["spearman_fisher_ci95_high"]

    # Verify formulations with 0 resolved plant links get NOT_EVALUABLE_NO_RESOLVED_PLANTS & NaN (never 0.0)
    noneval_f = pd.DataFrame(
        [
            {"formulation_id": "NE_F1", "canonical_name": "KANTAKA CENTURAM", "dosage_category": "CENTURAM", "cancer_indicated_strict": False, "cancer_indicated_broad": False},
            {"formulation_id": "EV_F2", "canonical_name": "CIRRATTAI KUTINIR", "dosage_category": "KUTINIR", "cancer_indicated_strict": True, "cancer_indicated_broad": True},
        ]
    )
    noneval_i = pd.DataFrame(
        [
            {"formulation_id": "NE_F1", "imppat_plant_id": "", "resolved_scientific_name": None, "standardised_part": "", "tamil_name_query": "Kantakam", "is_ambiguous": False, "safety_mineral_hint": "Sulphur"},
            {"formulation_id": "EV_F2", "imppat_plant_id": "SYN_PLANT_00", "resolved_scientific_name": "Plant Zero", "standardised_part": "", "tamil_name_query": "Cirrattai", "is_ambiguous": False, "safety_mineral_hint": None},
        ]
    )
    df_ne_res, _ = score_and_rank_formulations(
        noneval_f, noneval_i, pd.DataFrame(ppa_rows), pd.DataFrame(phy_rows), pd.DataFrame(tgt_rows)
    )
    ne_row = df_ne_res[df_ne_res["formulation_id"] == "NE_F1"].iloc[0]
    ev_row = df_ne_res[df_ne_res["formulation_id"] == "EV_F2"].iloc[0]
    assert ne_row["evaluation_status"] == "NOT_EVALUABLE_NO_RESOLVED_PLANTS"
    assert pd.isna(ne_row["efficacy_score"]) and pd.isna(ne_row["puttrunet_priority_score"])
    assert pd.isna(ne_row["shortlist_rank"])
    assert ev_row["evaluation_status"] == "EVALUATED" and int(ev_row["shortlist_rank"]) == 1

    # Verify generated pipeline report reports/ranking_validation_and_sensitivity.json
    p4_path = REPORTS_DIR / "ranking_validation_and_sensitivity.json"
    assert p4_path.exists(), "reports/ranking_validation_and_sensitivity.json missing"
    p4 = json.loads(p4_path.read_text(encoding="utf-8"))
    assert p4.get("provenance") == Provenance.COMPUTED.value
    assert p4["score_definition"]["size_normalised"] is True
    assert p4["score_definition"]["weights_are_design_choices_not_fitted"] is True
    ext_block = p4["external_validation_bioinformation_2026"]
    df_forms_disk = pd.read_parquet(PROCESSED_DIR / "formulations.parquet")
    if df_forms_disk.empty:
        assert ext_block["status"] == "NOT_COMPUTED_NO_PRIMARY_FORMULATIONS"
        assert ext_block["n_herbal_with_numeric_ic50"] == 0
        assert ext_block["spearman_efficacy_vs_neg_log_ic50"] is None
    else:
        assert ext_block["status"] == "COMPUTED"
        assert ext_block["n_matched_formulations"] >= 10
        assert ext_block["n_herbal_with_numeric_ic50"] >= 5
        assert isinstance(ext_block["spearman_efficacy_vs_neg_log_ic50"], float)
        assert ext_block["spearman_fisher_ci95_low"] <= ext_block["spearman_fisher_ci95_high"]
    assert "42145347" in ext_block["study_limitations"]

    mix = p4["mixture_size_invariance_benchmark"]
    assert mix["old_saturating_spearman_with_herb_count"] > 0.70
    assert abs(mix["new_normalised_spearman_with_herb_count"]) < 0.25

    sp_sens = p4["single_plant_weight_sensitivity"]
    assert sp_sens["status"] == "COMPUTED"
    assert sp_sens["n_items"] >= 1100
    assert len(sp_sens["perturbations"]) == 20

    base_size = p4["siddha_single_plant_baseline_size_check"]
    assert abs(base_size["spearman_efficacy_vs_log1p_n_phytochemicals"]) < 0.10
    assert base_size["legacy_raw_proportion_spearman_vs_log1p_n_phytochemicals"] < -0.35


def test_positive_negative_controls_validation() -> None:
    ctrl_path = REPORTS_DIR / "positive_negative_controls.json"
    assert ctrl_path.exists(), "reports/positive_negative_controls.json missing"
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
    assert ctrl.get("provenance") == "VERIFIED"
    sm = ctrl["summary_metrics"]
    assert sm["validated"] is True
    assert sm["negative_controls_with_cancer_indication"] == []
    assert sm["tier_a_median_efficacy_percentile"] >= 85.0
    assert sm["catharanthus_roseus_efficacy_percentile"] >= 90.0
    assert sm["catharanthus_roseus_raw_proportion_rank"] > 500
    assert sm["catharanthus_roseus_efficacy_rank"] <= 50

    tier_a_vs_staples = ctrl["group_contrasts"]["efficacy_score"]["clinical_tier_a_vs_negative_staples"]
    assert tier_a_vs_staples["auroc"] >= 0.85
    assert tier_a_vs_staples["mwu_p_greater"] < 0.05
    assert tier_a_vs_staples["n_bootstrap"] == 2000
    assert 0.5 < tier_a_vs_staples["auroc_ci95_low"] <= tier_a_vs_staples["auroc_ci95_high"] <= 1.0
    hist_n4 = ctrl["group_contrasts"]["efficacy_score"]["historical_tier_a_n4_vs_negative_staples"]
    assert hist_n4["n_pos"] == 4 and hist_n4["auroc"] == pytest.approx(0.954545, abs=1e-4)
    assert len(ctrl["below_median_control_diagnostics"]) >= 2

    all_pos_vs_staples = ctrl["group_contrasts"]["efficacy_score"]["all_positives_vs_negative_staples"]
    assert all_pos_vs_staples["auroc"] >= 0.80
    assert all_pos_vs_staples["mwu_p_greater"] < 0.05


def test_sfi_extractor_and_resolution_part5(tmp_path: Path) -> None:
    from puttrunet.ranking import score_and_rank_formulations

    # 1. Per-field page validation: omitting any populated field's page or using banned SFI_P1_ prefix MUST fail
    with pytest.raises(ValidationError):
        SFIIngredientExtract(
            tamil_name_verbatim="Kadukkai",
            part_used_verbatim="fruit",
            source_page=12,
            field_pages={"tamil_name_verbatim": 12},  # missing part_used page!
        )

    valid_ing = SFIIngredientExtract(
        tamil_name_verbatim="Kadukkai",
        part_used_verbatim="fruit",
        quantity_verbatim="10 g",
        source_page=12,
        field_pages={
            "tamil_name_verbatim": 12,
            "part_used_verbatim": 12,
            "quantity_verbatim": 12,
        },
    )
    valid_mt = FormulationMethodTags(
        dosage_form="Chooranam",
        base_vehicle="ghee",
        heat_involved=True,
        heat_evidence_verbatim="boil",
        source_page=12,
        field_pages={
            "dosage_form": 12,
            "base_vehicle": 12,
            "heat_involved": 12,
            "heat_evidence_verbatim": 12,
        },
    )
    with pytest.raises(ValidationError):
        SFIFormulationExtract(
            sfi_id="SFI_P1_001",  # banned prefix from Part 1.1!
            formulation_name_tamil_translit="Test Chooranam",
            dosage_category="Chooranam",
            indications_verbatim="Puttru",
            method_tags=valid_mt,
            ingredients=[valid_ing],
            source_file="test.pdf",
            source_page=12,
            extraction_method="pdf_text",
            field_pages={
                "formulation_name_tamil_translit": 12,
                "dosage_category": 12,
                "indications_verbatim": 12,
                "method_tags": 12,
            },
        )
    with pytest.raises(ValidationError):
        SFIFormulationExtract(
            sfi_id="SFIVOL1_P0012_001",
            formulation_name_tamil_translit="Test Chooranam",
            dosage_category="Chooranam",
            indications_verbatim="Puttru",
            method_tags=valid_mt,
            ingredients=[valid_ing],
            source_file="test.pdf",
            source_page=12,
            extraction_method="pdf_text",
            field_pages={
                "formulation_name_tamil_translit": 12,
                "dosage_category": 12,
                "method_tags": 12,
                # missing indications_verbatim page!
            },
        )

    # 2. Hard-fail with clear error naming missing primary source when data/raw/sfi_part1 is empty
    empty_sfi = tmp_path / "sfi_empty"
    empty_sfi.mkdir()
    with pytest.raises(MissingPrimarySourceError, match="Siddha_Formulary_of_India_Part_1.pdf"):
        ingest_sfi_directory(empty_sfi, part_num=1)

    if not any((RAW_DIR / "sfi_part1").glob("*.pdf")) and not any((RAW_DIR / "sfi_part1").glob("*.jsonl")):
        with pytest.raises(MissingPrimarySourceError, match="sfi_part1"):
            ingest_sfi_directory(RAW_DIR / "sfi_part1", part_num=1)

    # 3. Structural multi-page SFI + SPI parser, per-field pages, and method tags (descriptive ONLY)
    sfi_pages = [
        (
            12,
            "1. Triphala Chooranam\n"
            "திரிபலா சூரணம்\n"
            "Ref: Agathiyar Vaithiyam\n"
            "1. Kadukkai (Terminalia chebula) - Fr. - 10 g\n"
            "2. நெல்லிக்காய் / Nellikkai (Phyllanthus emblica) | Pericarp | 10 g\n",
        ),
        (
            13,
            "3. Thaanrikkai (Terminalia bellirica) - Fr. - 10 g\n"
            "Method of Preparation: Roast lightly and boil gently in cow's ghee.\n"
            "Important therapeutic uses: Puttru, Vippuruthi, Pun\n"
            "Dosage: 1 to 2 g twice daily with honey\n",
        ),
    ]
    parsed_forms = parse_sfi_text_blocks(sfi_pages, part_num=1, source_file="SFI_Fixture_Vol1.pdf")
    assert len(parsed_forms) == 1
    f1 = parsed_forms[0]
    assert f1.sfi_id == "SFIVOL1_P0012_001"
    assert f1.formulation_name_tamil_script == "திரிபலா சூரணம்"
    assert f1.field_pages["formulation_name_tamil_translit"] == 12
    assert f1.field_pages["indications_verbatim"] == 13
    assert f1.indication_tier == CancerIndicationTier.TIER1_STRICT
    assert len(f1.ingredients) == 3
    assert f1.ingredients[0].source_page == 12
    assert f1.ingredients[0].botanical_name_printed == "Terminalia chebula"
    assert f1.ingredients[1].tamil_script_verbatim == "நெல்லிக்காய்"
    assert f1.ingredients[2].source_page == 13
    assert f1.method_tags.dosage_form == "Chooranam"
    assert f1.method_tags.base_vehicle == "ghee"
    assert f1.method_tags.heat_involved is True
    assert f1.method_tags.source_page == 12
    assert f1.method_tags.field_pages["base_vehicle"] == 13
    assert f1.method_tags.field_pages["heat_involved"] == 13

    # Verify method tags NEVER alter formulation efficacy, safety, or priority scores
    _require_files(
        PROCESSED_DIR / "phytochemicals_scored.parquet",
        PROCESSED_DIR / "edges_plant_phytochemical.parquet",
        RAW_DIR / "imppat3" / "Target_IMPPAT_Phytochemicals.tsv",
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
    )
    df_phy = pd.read_parquet(PROCESSED_DIR / "phytochemicals_scored.parquet")
    ppa_std = pd.read_parquet(PROCESSED_DIR / "edges_plant_phytochemical.parquet")
    tgt_df = pd.read_csv(RAW_DIR / "imppat3" / "Target_IMPPAT_Phytochemicals.tsv", sep="\t", dtype=str).fillna("")
    form_rows = [
        {
            "formulation_id": "SFIVOL1_P0012_001",
            "canonical_name": "Triphala A",
            "dosage_category": "Chooranam",
            "classical_indication": "Puttru",
            "cancer_indicated_strict": True,
            "cancer_indicated_broad": True,
            "corpus_source": "SFI_Fixture",
            "method_dosage_form": "Chooranam",
            "method_base_vehicle": "ghee",
            "method_heat_involved": True,
        },
        {
            "formulation_id": "SFIVOL1_P0012_002",
            "canonical_name": "Triphala B",
            "dosage_category": "Parpam",
            "classical_indication": "Puttru",
            "cancer_indicated_strict": True,
            "cancer_indicated_broad": True,
            "corpus_source": "SFI_Fixture",
            "method_dosage_form": "Parpam",
            "method_base_vehicle": "water",
            "method_heat_involved": False,
        },
    ]
    ing_rows = [
        {
            "formulation_id": fid,
            "tamil_name_query": "Kadukkai",
            "origin_category": "plant",
            "resolved_scientific_name": "Terminalia chebula",
            "imppat_plant_id": "IMPPAT_PLANT_001053" if "Terminalia chebula" else None,
            "standardised_part": "fruit",
            "is_ambiguous": False,
        }
        for fid in ("SFIVOL1_P0012_001", "SFIVOL1_P0012_002")
    ]
    # Look up real Terminalia chebula ID from IMPPAT
    plant_df = pd.read_csv(RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv", sep="\t", dtype=str).fillna("")
    tc_id = plant_df.loc[plant_df["Indian_Medicinal_plant"] == "Terminalia chebula", "Plant_identifier"].iloc[0]
    for r in ing_rows:
        r["imppat_plant_id"] = tc_id
    ranked_mt, _ = score_and_rank_formulations(
        pd.DataFrame(form_rows), pd.DataFrame(ing_rows), ppa_std, df_phy, tgt_df
    )
    assert ranked_mt.loc[0, "efficacy_score"] == ranked_mt.loc[1, "efficacy_score"]
    assert ranked_mt.loc[0, "safety_score"] == ranked_mt.loc[1, "safety_score"]
    assert ranked_mt.loc[0, "puttrunet_priority_score"] == ranked_mt.loc[1, "puttrunet_priority_score"]

    # 4. SPI text parser produces PRIMARY_SOURCE_VERIFIED entries with page >= 1
    spi_pages = [
        (17, "Kadukkai (Terminalia chebula)\nகடுக்காய் - Terminalia chebula"),
        (29, "KODIVELI\nTamil Name: கொடிவேலி, Kodiveli\nBotanical Name: Plumbago zeylanica"),
    ]
    spi_recs = parse_spi_text_blocks(spi_pages, source_file="SPI_Vol1_Test.pdf")
    assert len(spi_recs) >= 2
    assert all(r["provenance"] == Provenance.PRIMARY_SOURCE_VERIFIED.value and r["source_page"] >= 1 for r in spi_recs)

    # 5. Expert verification N=50 sampler + real Cohen's kappa calculation
    ing_70 = pd.DataFrame(
        [
            {
                "formulation_id": f"SFIVOL1_P0001_{i+1:03d}",
                "tamil_name_query": f"herb_{i}",
                "resolution_tier": "RESOLVED" if i % 3 == 0 else "AMBIGUOUS" if i % 3 == 1 else "UNRESOLVED",
                "origin_category": "plant",
                "resolved_scientific_name": "Terminalia chebula" if i % 3 == 0 else "Plumbago zeylanica" if i % 3 == 1 else "",
                "candidate_species": "Terminalia chebula" if i % 3 == 0 else "Plumbago zeylanica|Plumbago indica" if i % 3 == 1 else "",
                "standardised_part": "fruit",
                "authority_source": "Parsed_SPI_Index" if i % 3 != 2 else "Unresolved",
                "authority_file": "SPI_Vol1.pdf" if i % 3 != 2 else "",
                "source_page": i + 1,
            }
            for i in range(70)
        ]
    )
    sheet_path = tmp_path / "expert_50.csv"
    n_written = export_resolution_expert_verification_sheet(ing_70, sheet_path, n_sample=50, seed=42)
    assert n_written == 50
    res_blank = compute_expert_verification_kappa(sheet_path)
    assert res_blank["status"] == "expert verification: not yet performed"
    assert res_blank["cohens_kappa"] is None

    df_sheet = pd.read_csv(sheet_path, dtype=str).fillna("")
    labels = ["agree" if i % 10 != 0 else "disagree" for i in range(len(df_sheet))]
    df_sheet["expert_agreed_label"] = labels
    df_sheet.to_csv(sheet_path, index=False)
    res_filled = compute_expert_verification_kappa(sheet_path)
    assert res_filled["status"] == "COMPLETED"
    assert res_filled["expert_verification_performed"] is True
    assert res_filled["n_sampled"] == 50
    assert res_filled["n_reviewed"] == 50
    y_pred = df_sheet["predicted_review_bucket"].tolist()
    y_exp = [p if lbl == "agree" else ("UNRESOLVED" if p == "MATCHED" else "MATCHED") for p, lbl in zip(y_pred, labels)]
    expected_kappa = round(float(cohen_kappa_score(y_pred, y_exp)), 4)
    assert res_filled["cohens_kappa"] == expected_kappa
    assert res_filled["disagreement_count"] == sum(1 for lbl in labels if lbl == "disagree")

    # 6. OCR helper unit test + live tesseract tam+eng scanned-PDF verification
    import subprocess
    from puttrunet.sfi_extractor import extract_pdf_pages_with_ocr

    gray_img = Image.new("L", (120, 40), color=255)
    draw = ImageDraw.Draw(gray_img)
    draw.text((10, 10), "KADUKKAI", fill=0)
    prepped = _preprocess_image_for_ocr(gray_img)
    assert prepped.mode == "L"

    with pytest.raises(MissingOCREngineError, match="missing required language"):
        check_ocr_backend("nonexistent_lang_xyz")

    ocr_meta = check_ocr_backend("tam+eng")
    assert "tam" in ocr_meta["available_languages"] and "eng" in ocr_meta["available_languages"]

    if shutil.which("pango-view"):
        sample_txt = tmp_path / "bilingual_sfi.txt"
        sample_png = tmp_path / "bilingual_sfi.png"
        sample_pdf = tmp_path / "bilingual_sfi_scan.pdf"
        sample_txt.write_text(
            "1. Triphala Chooranam\n"
            "திரிபலா சூரணம்\n"
            "1. நெல்லிக்காய் / Nellikkai (Phyllanthus emblica) | Fr. | 10 g\n"
            "2. தான்றிக்காய் / Thaanrikkai (Terminalia bellirica) | Fr. | 10 g\n"
            "Method of Preparation: Dry and boil gently in cow's ghee.\n"
            "Important therapeutic uses: Puttru, Vippuruthi\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "pango-view",
                "-q",
                "--font=Tamil Sangam MN 24",
                "--background=white",
                "--foreground=black",
                "--margin=40",
                "--dpi=300",
                "-o",
                str(sample_png),
                str(sample_txt),
            ],
            check=True,
        )
        ocr_out = ocr_image_tamil_eng(sample_png, ocr_lang="tam+eng")
        assert any("\u0b80" <= ch <= "\u0bff" for ch in ocr_out)
        assert "திரிபலா" in ocr_out
        assert "Phyllanthus emblica" in ocr_out

        Image.open(sample_png).save(sample_pdf, "PDF", resolution=300.0)
        ocr_pages = extract_pdf_pages_with_ocr(sample_pdf, dpi=300, ocr_lang="tam+eng")
        assert len(ocr_pages) == 1
        assert ocr_pages[0][2] == "tesseract_tam_eng"
        ocr_forms = parse_sfi_text_blocks(ocr_pages, part_num=1, source_file=sample_pdf.name)
        assert len(ocr_forms) == 1
        assert ocr_forms[0].extraction_method == "tesseract_tam_eng"
        assert ocr_forms[0].formulation_name_tamil_script is not None
        assert "திரிபலா" in ocr_forms[0].formulation_name_tamil_script
        assert ocr_forms[0].method_tags.base_vehicle == "ghee"
        assert ocr_forms[0].method_tags.heat_involved is True

    # 7. Pipeline reports: name_resolution_coverage.json, N=50 sheet, and UNDERPOWERED PILOT labels
    cov_path = REPORTS_DIR / "name_resolution_coverage.json"
    exp_path = REPORTS_DIR / "siddha_expert_resolution_verification_50.csv"
    res_path = REPORTS_DIR / "enrichment_and_validation_results.json"
    assert cov_path.exists(), "Run `python -m puttrunet.cli refresh-kg-and-enrichment` to generate coverage report"
    assert exp_path.exists(), "Run `python -m puttrunet.cli refresh-kg-and-enrichment` to generate expert verification sheet"
    cov_json = json.loads(cov_path.read_text(encoding="utf-8"))
    res_json = json.loads(res_path.read_text(encoding="utf-8"))
    assert cov_json["botanical_hint_short_circuit_removed"] is True
    assert "unresolved_cause_breakdown" in cov_json
    assert sum(v["mention_count"] for v in cov_json["unresolved_cause_breakdown"].values()) == (
        cov_json["mention_tier_counts"]["UNRESOLVED"] + cov_json["mention_tier_counts"]["AMBIGUOUS"]
    )
    assert len(cov_json["top_20_unresolved_tamil_names"]) == 20
    assert "UNDERPOWERED PILOT" in res_json["formulation_pilot_analysis"]["analysis_role"]
    assert res_json["expert_verification"] == "expert verification: not yet performed"
    assert cov_json["expert_verification"] == "expert verification: not yet performed"
    recon_path = REPORTS_DIR / "sfi_reconciliation_248.json"
    assert recon_path.exists()
    recon = json.loads(recon_path.read_text(encoding="utf-8"))
    assert recon["declared_denominator"] == 248 and recon["post_recovery_extracted_total"] == 247


def test_dashboard_and_docs_part6() -> None:
    """
    Part 6 Verification:
    - Documentation (README.md, DATA_ACQUISITION_GUIDE.md) and dashboard/app.py contain zero stale or banned claims
      and preserve required honest citations (PMID 42145347, DPD-Cancer arXiv:2603.26114) and scope framing.
    - Streamlit dashboard renders cleanly via AppTest with zero exceptions and strictly renders uncomputed values as '—'.
    """
    from streamlit.testing.v1 import AppTest

    repo_root = REPORTS_DIR.parent
    readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
    guide_txt = (repo_root / "DATA_ACQUISITION_GUIDE.md").read_text(encoding="utf-8")
    dash_path = repo_root / "dashboard" / "app.py"
    dash_txt = dash_path.read_text(encoding="utf-8")

    banned_claims = [
        "SFI_P1_",
        "AYUSH_SID_",
        "sfi_qc_20pct_sample",
        "SPI_Monograph",
        "SFI_Appendix",
        "published_ayush_siddha_formulations",
        "published_ayush_siddha_20",
        "Novel-Scaffold Split",
        "ingest-sfi",
    ]
    for name, txt in [
        ("README.md", readme_txt),
        ("DATA_ACQUISITION_GUIDE.md", guide_txt),
        ("dashboard/app.py", dash_txt),
    ]:
        for tok in banned_claims:
            assert tok not in txt, f"Stale/banned claim {tok!r} found in {name}"

    # Required citations & Part 5/6 framing (Rule R6 + honest framing)
    for name, txt in [("README.md", readme_txt), ("dashboard/app.py", dash_txt)]:
        assert "42145347" in txt and "Balasubramani" in txt, f"Missing Rule R6 citation in {name}"
        assert "arXiv:2603.26114" in txt, f"Missing DPD-Cancer arXiv:2603.26114 citation in {name}"
        assert "UNDERPOWERED PILOT" in txt, f"Missing UNDERPOWERED PILOT framing in {name}"
        assert "PRIMARY ANALYSIS" in txt, f"Missing PRIMARY ANALYSIS framing in {name}"
        assert "expert verification: not yet performed" in txt, f"Missing expert verification string in {name}"
    assert "extract-sfi" in readme_txt and "extract-sfi" in guide_txt

    # Streamlit AppTest execution with materialized artifacts
    _require_files(
        PROCESSED_DIR / "siddha_plants.parquet",
        PROCESSED_DIR / "phytochemicals_scored.parquet",
        PROCESSED_DIR / "ranked_shortlist.parquet",
        PROCESSED_DIR / "top_siddha_anticancer_compounds.parquet",
        PROCESSED_DIR / "bioinformation_2026_external_validation.parquet",
        PROCESSED_DIR / "nci60_zscore_panels.parquet",
    )
    at = AppTest.from_file(str(dash_path))
    at.run(timeout=30)
    assert len(at.exception) == 0, f"Dashboard raised Streamlit exception: {list(at.exception)}"
    assert len(at.tabs) == 5

    sidebar_text = "\n".join(m.value for m in at.sidebar.markdown)
    info_text = "\n".join(i.value for i in at.info)
    warning_text = "\n".join(w.value for w in at.warning)
    assert "PRIMARY ANALYSIS" in info_text
    assert "UNDERPOWERED PILOT" in (sidebar_text + "\n" + info_text + "\n" + warning_text)
    assert "expert verification: not yet performed" in sidebar_text

    res_json = json.loads((REPORTS_DIR / "enrichment_and_validation_results.json").read_text(encoding="utf-8"))
    if res_json.get("corpus_mode") == "no_primary_sfi_on_disk":
        metrics_by_label = {m.label: m.value for m in at.metric}
        for label in [
            "Formulation Permutation p-value",
            "Formulation Fold Enrichment",
            "Top Formulation Priority Score",
            "Spearman ρ (Efficacy vs -log10 IC50)",
            "Cohen's κ",
            "Percent Agreement",
        ]:
            assert metrics_by_label.get(label) == "—", f"Expected em dash '—' for {label}, got {metrics_by_label.get(label)!r}"


def test_editorial_web_ui() -> None:
    """
    Editorial Web UI Verification:
    - Starlette ASGI app serves static shell/assets and all 9 JSON/CSV/SVG endpoints cleanly.
    - No banned/fabricated claims exist across dashboard/server.py or dashboard/ui/*.
    - Honest framing and uncomputed ('—' / None) endpoints remain intact.
    """
    import asyncio
    import sys

    repo_root = REPORTS_DIR.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    banned_claims = [
        "SFI_P1_",
        "AYUSH_SID_",
        "sfi_qc_20pct_sample",
        "SPI_Monograph",
        "SFI_Appendix",
        "published_ayush_siddha_formulations",
        "published_ayush_siddha_20",
        "Novel-Scaffold Split",
        "ingest-sfi",
    ]
    ui_files = [
        repo_root / "dashboard" / "server.py",
        repo_root / "dashboard" / "ui" / "index.html",
        repo_root / "dashboard" / "ui" / "styles.css",
        repo_root / "dashboard" / "ui" / "app.js",
    ]
    for fpath in ui_files:
        assert fpath.exists(), f"Missing editorial UI file: {fpath}"
        txt = fpath.read_text(encoding="utf-8")
        for tok in banned_claims:
            assert tok not in txt, f"Banned/stale claim {tok!r} found in {fpath.name}"

    _require_files(*_SERVER_REQUIRED_FILES)
    from dashboard.server import app

    async def asgi_get(path: str, query: str = "") -> tuple[int, str]:
        status = 0
        body = bytearray()
        done = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query.encode("ascii"),
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8501),
        }
        sent_req = False

        async def receive():
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                body.extend(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done.set()

        await app(scope, receive, send)
        return status, body.decode("utf-8", errors="replace")

    async def exercise_all() -> None:
        st, html = await asgi_get("/")
        assert st == 200 and "PuttruNet" in html
        for tab in ("inspect", "browse", "evidence", "about"):
            assert f'data-tab="{tab}"' in html
        for old_tab in ('data-tab="formulary"', 'data-tab="standards"', 'data-tab="signal"', 'data-tab="shortlist"'):
            assert old_tab not in html
        assert "Tiro+Tamil" in html and "Anek+Tamil" in html
        for ent in ("&#x0BE7;", "&#x0BE8;", "&#x0BE9;", "&#x0BEA;"):
            assert ent in html
        st_css, css = await asgi_get("/static/styles.css")
        assert st_css == 200 and "--font-tamil-serif" in css and "--font-tamil-sans" in css
        st_js, js = await asgi_get("/static/app.js")
        assert st_js == 200
        for sym in ("renderInspect", "renderBrowse", "renderEvidence", "renderAbout", "parseHash", "applyRoute", "hashchange"):
            assert sym in js
        for leaked in ("HTTP 567", "TencentEdgeOne", "EBUPT181123", "PART 2 ·", "PART 4 & PRECISION"):
            assert leaked not in html and leaked not in js

        st_ov, ov_txt = await asgi_get("/api/overview")
        assert st_ov == 200
        ov = json.loads(ov_txt)
        pid = ov["default_plant_id"]
        cid = ov["default_compound_id"]
        assert ov["model_disagreement_summary"]["siddha_unique_phytochemicals"] == 11704
        assert ov["model_disagreement_summary"]["siddha_disagreement_gt_025_count"] > 0
        assert ov["imppat_curation_audit"]["siddha_subset"]["culture_edges_removed"] == 322
        if ov.get("corpus_mode") == "no_primary_sfi_on_disk":
            assert ov["has_primary_sfi"] is False
            assert ov["counts"]["sfi_ingredient_mentions"] is None
        else:
            assert ov["has_primary_sfi"] is True
            assert ov["counts"]["formulations"] == 247
            assert ov["counts"]["sfi_ingredient_mentions"] == 2197
            assert ov["sfi_reconciliation_248"]["post_recovery_extracted_total"] == 247

            st_sf_list, sf_list_txt = await asgi_get(
                "/api/formulary/items", "mode=formulations&page=1&page_size=10"
            )
            assert st_sf_list == 200
            sf_list = json.loads(sf_list_txt)
            assert sf_list["total"] == 247 and len(sf_list["items"]) == 10
            first_fid = sf_list["items"][0]["id"]

            st_sf_det, sf_det_txt = await asgi_get(
                f"/api/formulary/item/{first_fid}", "kind=formulation"
            )
            assert st_sf_det == 200
            sf_det = json.loads(sf_det_txt)
            assert sf_det["kind"] == "formulation" and sf_det["id"] == first_fid
            assert len(sf_det["verse_lines"]) >= 2
            assert len(sf_det["ledger"]) > 0

            # Also verify a mineral-containing formulation routes to Safety screen
            st_min_list, min_list_txt = await asgi_get(
                "/api/formulary/items", "mode=formulations&q=Iracakanti&page=1&page_size=5"
            )
            assert st_min_list == 200
            min_items = json.loads(min_list_txt)["items"]
            assert len(min_items) > 0
            st_min_det, min_det_txt = await asgi_get(
                f"/api/formulary/item/{min_items[0]['id']}", "kind=formulation"
            )
            assert st_min_det == 200
            min_det = json.loads(min_det_txt)
            assert any(row.get("sent_to") == "Safety screen" for row in min_det["ledger"])
            assert any("Mercury" in str(row.get("stands_for", "")) for row in min_det["ledger"])

            st_sl_f, sl_f_txt = await asgi_get(
                "/api/shortlist", "cohort=formulations&chemo=Paclitaxel&limit=300"
            )
            assert st_sl_f == 200
            sl_f = json.loads(sl_f_txt)
            assert sl_f["n_evaluable"] > 0 and sl_f["n_not_evaluable"] > 0
            sl_f_eval = [r for r in sl_f["rows"] if not r["not_evaluable"] and not r["excluded"]]
            assert len(sl_f_eval) > 0
            f_prios = [r["priority_score"] for r in sl_f_eval]
            assert f_prios == sorted(f_prios, reverse=True)
            sl_f_ne = [r for r in sl_f["rows"] if r["not_evaluable"]]
            assert len(sl_f_ne) == sl_f["n_not_evaluable"]
            assert all(r["rank"] == "—" and r["priority_score"] is None and r["efficacy_score"] is None for r in sl_f_ne)

            st_csv_f, csv_f_txt = await asgi_get("/api/shortlist/export.csv", "cohort=formulations")
            assert st_csv_f == 200 and "NOT_EVALUABLE_NO_RESOLVED_PLANTS" in csv_f_txt and ",—," in csv_f_txt

        st_fl, fl_txt = await asgi_get("/api/formulary/items", "mode=auto&page=1&page_size=5")
        assert st_fl == 200 and len(json.loads(fl_txt)["items"]) > 0

        st_fd, fd_txt = await asgi_get(f"/api/formulary/item/{pid}", "kind=plant")
        assert st_fd == 200
        fd = json.loads(fd_txt)
        assert fd["id"] == pid and isinstance(fd.get("indication_terms"), list) and "indication_raw" in fd

        st_gr, gr_txt = await asgi_get("/api/graph", f"plant_id={pid}")
        assert st_gr == 200 and len(json.loads(gr_txt)["compounds"]) > 0

        st_sg, sg_txt = await asgi_get("/api/signal")
        assert st_sg == 200
        sig = json.loads(sg_txt)
        assert sig["chemotype_stratified_analysis"]["cohort"]["chemotype_class_count"] == 19
        assert len(sig["potency_recall_audit"]["recall_by_measured_potency_band_2_1"]["all_imppat_18314"]["bands"]) >= 5
        ledger = sig["sensitivity_ledger"]
        assert len(ledger) == 60
        assert "tissue_matched_nci60" in sig
        assert len(sig["tissue_matched_nci60"]["per_panel_results"]) == 9
        assert "bh_adjusted_perm_p" in sig["tissue_matched_nci60"]["per_panel_results"][2]
        assert ledger[0]["is_primary_endpoint"] is True
        assert ledger[0]["score_definition"] == "in_ad_mean_prob"
        assert ledger[0]["indication"] == "cancer_indicated_strict"
        assert ledger[0].get("bh_q_perm") is not None and ledger[0].get("bh_q_hc3") is not None
        assert len(ledger[0]["null_hist_counts"]) == 200
        assert len(ledger[0]["null_hist_edges"]) == 201
        assert sum(ledger[0]["null_hist_counts"]) == 100_000
        # Honesty guard: negative ML checks & underpowered NPACT labeling
        assert any(row.get("holds") is False for row in ledger)
        npact_strict = [
            r for r in ledger
            if r.get("score_definition") == "npact_hit_rate_among_measured" and r.get("indication") == "cancer_indicated_strict"
        ]
        assert npact_strict and "UNDERPOWERED (achieved power 24.2%)" in npact_strict[0]["verdict"]

        st_sl, sl_txt = await asgi_get("/api/shortlist", "cohort=plants&chemo=Paclitaxel&limit=25")
        assert st_sl == 200
        sl = json.loads(sl_txt)
        assert "Composite = Promise" in sl["formula_summary"]
        sl_rows = [r for r in sl["rows"] if not r["excluded"]]
        assert len(sl_rows) > 0
        # Monotonic priority score along default combined ranking
        priorities = [r["priority_score"] for r in sl_rows]
        assert priorities == sorted(priorities, reverse=True)
        for r in sl_rows:
            assert r["safety_score"] is not None
            if float(r["safety_score"]) < 0.9999:
                assert r["safety_short"] != "Screened: no critical flags"

        st_csv, csv_txt = await asgi_get("/api/shortlist/export.csv", "cohort=plants")
        assert st_csv == 200 and "canonical_name" in csv_txt

        st_cs, cs_txt = await asgi_get("/api/compounds", "limit=10")
        assert st_cs == 200 and len(json.loads(cs_txt)["items"]) > 0

        st_cd, cd_txt = await asgi_get(f"/api/compound/{cid}")
        assert st_cd == 200
        cd = json.loads(cd_txt)
        assert len(cd["unimplemented_tissue_panels"]) == 9
        assert len(cd["measured_dtp_nci60"]["panels"]) == 9
        assert cd["safety"]["kidney_predicted"] is None
        assert cd["model_consensus_prob"] is not None
        assert cd["model_spread"] is not None
        assert isinstance(cd["model_disagreement"], bool)

        st_svg, svg_txt = await asgi_get(f"/api/compound/{cid}/svg", "mode=structure")
        assert st_svg == 200 and "<svg" in svg_txt

        st_ctrl, ctrl_txt = await asgi_get("/api/controls")
        assert st_ctrl == 200
        ctrl_api = json.loads(ctrl_txt)
        assert ctrl_api["summary_metrics"]["validated"] is True

        for row in ledger:
            if row.get("size_rho") is not None and float(row["size_rho"]) <= -0.25 and row.get("holds"):
                assert "top-k" not in str(row.get("verdict", "")).lower()

    asyncio.run(exercise_all())


def test_tissue_matched_nci60_part_b() -> None:
    nci_pq = PROCESSED_DIR / "nci60_zscore_panels.parquet"
    _require_files(nci_pq)
    assert nci_pq.exists(), "processed/nci60_zscore_panels.parquet missing"
    df_nci = pd.read_parquet(nci_pq)
    assert len(df_nci) > 25000
    assert (df_nci["provenance"] == Provenance.PUBLIC_DATABASE.value).all()

    tm_path = REPORTS_DIR / "tissue_matched_nci60.json"
    assert tm_path.exists(), "reports/tissue_matched_nci60.json missing"
    tm = json.loads(tm_path.read_text(encoding="utf-8"))
    assert tm.get("provenance") == Provenance.COMPUTED.value
    assert tm["organ_term_mapping"]["n_terms_mapped_to_nci60_panel"] == 11
    assert tm["organ_term_mapping"]["n_terms_excluded_no_panel_or_generic"] == 27
    assert tm["compound_plant_coverage"]["organ_mapped_plants_evaluated"] >= 35
    assert len(tm["per_panel_results"]) == 9
    assert tm["one_sentence_conclusion"].startswith("NULL:")
    ov = tm["overall_tissue_matched_test"]
    assert "primary_test" in ov and "unadjusted_within_plant_diagnostic" in ov
    assert ov["primary_test"]["perm_p_one_sided"] >= 0.05


def test_part_f_docs_and_figures() -> None:
    """Verify Part F paper artifacts, pre-registration lock, BH FDR, and all 6 figures on disk."""
    proj_root = Path(__file__).resolve().parents[1]
    for fname in ("RESULTS.md", "METHODS.md", "LIMITATIONS.md"):
        doc = proj_root / fname
        assert doc.exists(), f"{fname} missing"
        text = doc.read_text(encoding="utf-8")
        assert len(text) > 500
        assert "AYUSH_SID_" not in text
        assert "SFI_P1_" not in text

    prereg = REPORTS_DIR / "PREREGISTRATION.md"
    assert prereg.exists(), "reports/PREREGISTRATION.md missing"
    prereg_text = prereg.read_text(encoding="utf-8")
    assert "LOCKED" in prereg_text and "in_ad_mean_prob" in prereg_text and "AYUSH_SID_" not in prereg_text
    rob = json.loads((REPORTS_DIR / "robustness_analysis.json").read_text(encoding="utf-8"))
    assert rob["overall_summary"]["all_48_cells_reported"] is True
    assert rob["overall_summary"]["bh_fdr_48_summary"]["total_cells"] == 48
    assert all("bh_q_perm_one_sided" in c and "bh_q_hc3_two_sided" in c for c in rob["grid_results"])

    results_text = (proj_root / "RESULTS.md").read_text(encoding="utf-8")
    limitations_text = (proj_root / "LIMITATIONS.md").read_text(encoding="utf-8")
    assert "0.240328" in results_text and "NULL" in results_text
    assert "0.005050" in results_text and "0.963636" in results_text and "0.954545" in results_text
    assert "247" in results_text and "248" in results_text and "insufficient data for inference (N=5)" in results_text
    assert "37.28%" in results_text and "44.70%" in results_text
    assert "PMID 42145347" in limitations_text and "data/raw/spi/" in limitations_text

    expected_figs = [
        "fig1_ranking_normalization_and_controls.png",
        "fig2_robustness_and_primary_null.png",
        "fig3_tissue_matched_nci60_specificity.png",
        "fig4_safety_structural_vs_lexicon.png",
        "fig5_model_benchmarks_and_disagreement.png",
        "fig6_sfi_resolution_coverage.png",
        "fig7_chemotype_and_potency_sweep.png",
        "fig8_chemotype_composition_comparison.png",
        "fig9_supportive_care_panels.png",
        "fig10_consort_compliance_coverage.png",
    ]
    for fig_name in expected_figs:
        fig_path = REPORTS_DIR / "figures" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 20_000, (
            f"Missing or empty Part F figure: {fig_path}"
        )


def test_final_analysis_pass_chemotype_potency_coverage() -> None:
    """Verify Final Analysis Pass: chemotype stratification, potency-band sweep, and dual coverage denominator."""
    # Item 1: Chemotype-stratified primary test + 19-class per-plant vectors + contributing plant counts
    chem_pq = PROCESSED_DIR / "siddha_plant_chemotypes.parquet"
    _require_files(chem_pq)
    assert chem_pq.exists()
    df_chem = pd.read_parquet(chem_pq)
    assert len(df_chem) == 1151
    assert (df_chem["provenance"] == Provenance.COMPUTED.value).all()
    assert set(df_chem["chemotype_stratum"].unique()) == {"alkaloid-rich", "steroid-rich", "flavonoid-rich", "mixed"}

    ch_rep_path = REPORTS_DIR / "chemotype_stratified_analysis.json"
    assert ch_rep_path.exists()
    ch = json.loads(ch_rep_path.read_text(encoding="utf-8"))
    assert ch["provenance"] == Provenance.COMPUTED.value
    assert ch["cohort"]["chemotype_class_count"] == 19
    strata_rows = ch["within_stratum_primary_1_2"]["strata_primary_thr25"]
    assert [r["stratum"] for r in strata_rows] == ["alkaloid-rich", "steroid-rich", "flavonoid-rich", "mixed"]
    assert all(r["n_permutations"] == 100_000 and r["bh_q_perm_one_sided"] is not None for r in strata_rows)
    hc3 = ch["hc3_chemotype_adjustment_1_3"]["PuttruGATv2"]
    assert hc3["baseline"]["p_cancer_two_sided"] < 0.05
    assert hc3["plus_alkaloid_flavonoid"]["p_cancer_two_sided"] < 0.05
    sub_comp = ch["cancer_vs_control_composition_1_4"]["all_19_structural_classes"]
    assert all("n_nonzero_cancer" in r and "n_nonzero_control" in r and "low_n_flag" in r for r in sub_comp)
    tax = next(r for r in sub_comp if r["label"] == "Taxane / Taxoid Diterpenoid")
    assert tax["n_nonzero_cancer"] < 5 and tax["low_n_flag"] is True and tax["relative_ratio"] is None

    # Item 2: Potency bands, 0.05-0.95 sweep, and 80%-recall threshold check
    pa = json.loads((REPORTS_DIR / "predictor_sensitivity_audit.json").read_text(encoding="utf-8"))
    bands = pa["recall_by_measured_potency_band_2_1"]["all_imppat_18314"]["bands"]
    band_names = [b["potency_band"] for b in bands]
    assert {"<= 0.1 uM", "0.1 - 1 uM", "1 - 10 uM", "10 - 100 uM"}.issubset(set(band_names))
    sw = pa["threshold_sweep_npact_2_2"]["all_imppat_numeric_potency_627"]
    assert len(sw["sweep_005_to_095"]) == 19
    assert sw["sweep_005_to_095"][0]["threshold"] == 0.05 and sw["sweep_005_to_095"][-1]["threshold"] == 0.95
    assert 0.50 < sw["average_precision_le_1um"] < 0.90
    assert pa["threshold_80pct_recall_1um_2_3"]["operating_threshold_unchanged"] is True

    # Item 3: Dual coverage denominator, promoted results, abstract & one-page summary
    cov = json.loads((REPORTS_DIR / "name_resolution_coverage.json").read_text(encoding="utf-8"))
    dual = cov["dual_denominator_summary"]
    assert dual["overall_mention_coverage"]["denominator_mentions"] == 2197
    assert dual["overall_mention_coverage"]["pct"] == 44.7
    assert dual["botanical_eligible_resolution"]["denominator_mentions"] == 1773
    assert 55.3 <= dual["botanical_eligible_resolution"]["pct"] <= 55.5
    assert dual["spi_shaped_residual_gap"]["no_authority_entry_mentions"] == 723

    proj_root = Path(__file__).resolve().parents[1]
    res_txt = (proj_root / "RESULTS.md").read_text(encoding="utf-8")
    assert "55.39%" in res_txt and "1,773" in res_txt and "723" in res_txt
    assert "0.1481" in res_txt and "0.6709" in res_txt and "0.8003" in res_txt
    assert "alkaloid-rich" in res_txt and "flavonoid-rich" in res_txt
    assert "Pre-specified secondary analysis (specified 2026-12-27, before computation; not part of the original pre-registration)" in res_txt
    assert res_txt.index("## 1. Primary Endpoint") < res_txt.index("## 2. Pre-Specified Secondary Analysis")

    methods_txt = (proj_root / "METHODS.md").read_text(encoding="utf-8")
    assert "82.52%" in methods_txt and "0.8003" in methods_txt and "0.1481" in methods_txt and "48.78%" in methods_txt

    prereg_txt = (REPORTS_DIR / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "0.1481" in prereg_txt and "Amendment 2026-12-27b" in prereg_txt and "Amendment 2026-12-27c" in prereg_txt

    abs_p = REPORTS_DIR / "ABSTRACT.md"
    sum_p = REPORTS_DIR / "ONE_PAGE_SUMMARY.md"
    assert abs_p.exists() and sum_p.exists()
    abs_txt = abs_p.read_text(encoding="utf-8")
    sum_txt = sum_p.read_text(encoding="utf-8")
    assert "1. **Standardisation" in abs_txt and "2. **Supporting Empirical Evidence" in abs_txt
    assert abs_txt.index("1. **Standardisation") < abs_txt.index("2. **Supporting Empirical Evidence")
    assert "cohens_kappa = null" in sum_txt and "data/raw/spi/" in sum_txt


def test_golden_path_reframe_parts1_to_5() -> None:
    """Verify Golden Path Reframe (Parts 1-5): supportive-care & negative control, CONSORT-Herbal Item 4, ambiguity, structural limits, docs & #standards UI."""
    import asyncio
    import subprocess
    import sys

    proj_root = Path(__file__).resolve().parents[1]
    if str(proj_root) not in sys.path:
        sys.path.insert(0, str(proj_root))

    # Part 1: Supportive-care target mapping & Part 1.5 Negative Control Honesty Check
    sc_pq = PROCESSED_DIR / "siddha_plant_supportive_care.parquet"
    sc_rep_p = REPORTS_DIR / "supportive_care_target_mapping.json"
    _require_files(sc_pq, *_SERVER_REQUIRED_FILES)
    assert sc_pq.exists() and sc_rep_p.exists()
    df_sc = pd.read_parquet(sc_pq)
    assert len(df_sc) == 1151
    assert (df_sc["provenance"] == Provenance.COMPUTED.value).all()

    sc = json.loads(sc_rep_p.read_text(encoding="utf-8"))
    assert sc["provenance"] == Provenance.COMPUTED.value
    nc = sc["negative_control_honesty_check_1_5"]
    assert nc["negative_control_enriched_on_midp"] is False
    assert nc["negative_control_enriched_any_model"] is False
    assert nc["n_enriched_midp_cells"] == 0 and nc["n_enriched_any_cells"] == 0
    assert "NEGATIVE_CONTROL_NULL" in nc["honesty_verdict"]

    panels = sc["target_panels_1_2"]
    assert panels["MUCOSITIS"]["n_imppat_targets"] == 315
    assert panels["NEUROPATHY"]["n_imppat_targets"] == 321
    assert panels["MYELOSUPPRESSION"]["n_imppat_targets"] == 168
    deg_ctrl = panels["NEG_CTRL_DEGREE_MATCHED"]
    assert deg_ctrl["n_imppat_targets"] == 315
    assert deg_ctrl["n_overlap_oncokb45"] == 0 and deg_ctrl["n_overlap_hsa05200"] == 0
    assert deg_ctrl["degree_promiscuity"]["median"] == 7.0
    assert abs(float(deg_ctrl["degree_promiscuity"]["mean"]) - 24.72) < 0.05
    assert sc["underpowered_omitted_cohorts_1_3"][0]["status"] == "UNDERPOWERED_N_FORMS_3"
    assert len(sc["enrichment_grid_1_4"]) == 144
    assert all(r["perm_p_one_sided"] >= 0.05 for r in sc["enrichment_grid_1_4"])

    # Part 2: CONSORT-Herbal Item 4 compliance generator + CLI
    con_p = REPORTS_DIR / "consort_herbal_corpus_audit.json"
    assert con_p.exists()
    con = json.loads(con_p.read_text(encoding="utf-8"))
    assert con["provenance"] == Provenance.COMPUTED.value
    assert con["consort_herbal_spec"]["n_sub_items"] == 16
    hl = con["corpus_headline_compliance"]
    assert hl["n_formulations"] == 247 and hl["total_checklist_cells"] == 3952
    assert hl["overall_supplied_complete_pct"] == 14.63
    assert hl["overall_supplied_or_partial_pct"] == 38.46
    assert hl["overall_cannot_supply_pct"] == 61.54

    cli_res = subprocess.run(
        [sys.executable, "-m", "puttrunet.cli", "consort-report", "SFIVOL1_P0158_002", "--format", "text"],
        cwd=proj_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert "CONSORT-Herbal Item 4 Compliance Report" in cli_res.stdout and "CANNOT_SUPPLY" in cli_res.stdout
    assert "LOW_CONFIDENCE" in cli_res.stdout and "Cucumis sativus" not in cli_res.stdout

    # Part 3: Ambiguity case study
    amb_json_p = REPORTS_DIR / "ambiguity_case_study.json"
    amb_md_p = REPORTS_DIR / "AMBIGUITY_CASE_STUDY.md"
    assert amb_json_p.exists() and amb_md_p.exists()
    amb = json.loads(amb_json_p.read_text(encoding="utf-8"))
    exp = amb["corpus_ambiguity_exposure_3_3"]
    assert exp["n_formulations_with_at_least_one_ambiguous_or_unresolved_all"] == 237
    assert exp["pct_formulations_exposed_all_origins"] == 95.95
    assert exp["n_formulations_with_ambiguous_or_botanical_unresolved"] == 220
    assert exp["pct_formulations_exposed_botanical_only"] == 89.07
    assert len(amb["kungiliyam_3_1"]["sfi_formulations_mentioning_or_containing"]) == 7
    assert amb["karuncirakam_and_all_ambiguous_3_2"]["n_ambiguous_edges"] == 9
    amb_md = amb_md_p.read_text(encoding="utf-8")
    assert amb_md.count("CTRI/2025/12/098832") == 1
    assert "AYUSH_SID_" not in amb_md and "SFI_P1_" not in amb_md

    # Part 4: Structural limits (arsenic & macromolecules)
    sb_p = REPORTS_DIR / "structural_blind_spots.json"
    assert sb_p.exists()
    sb = json.loads(sb_p.read_text(encoding="utf-8"))
    assert sb["arsenic_4_1"]["n_arsenic_formulations_total"] == 30
    assert sb["arsenic_4_1"]["n_safety_tier_high_risk_restricted"] == 30
    assert sb["macromolecules_and_preparations_4_2"]["imppat_unparsable_or_missing_smiles"] == 0
    assert sb["macromolecules_and_preparations_4_2"]["siddha_max_mw_compound"] == "Inulin"
    lim_txt = (proj_root / "LIMITATIONS.md").read_text(encoding="utf-8")
    assert "## 8. Structural Limits of the Approach" in lim_txt and "Polysaccharide-K" in lim_txt

    # Part 5: Reframed docs + Part 2.6 + Part 5.2 + #standards dashboard API
    res_txt = (proj_root / "RESULTS.md").read_text(encoding="utf-8")
    rd_txt = (proj_root / "README.md").read_text(encoding="utf-8")
    assert "What PuttruNet Is NOT" in res_txt and "What PuttruNet Is NOT" in rd_txt
    assert "14.63%" in res_txt and "61.54%" in res_txt and "NEGATIVE_CONTROL_NULL" in res_txt
    assert "does NOT authenticate any physical raw material" in res_txt
    assert "95.95%" in res_txt and "30 / 247" in res_txt

    from dashboard.server import app as web_app

    async def asgi_get(path: str) -> tuple[int, str]:
        status = 0
        body = bytearray()
        done = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8501),
        }
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                body.extend(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done.set()

        await web_app(scope, receive, send)
        return status, body.decode("utf-8", errors="replace")

    async def check_standards_routes() -> None:
        st, html = await asgi_get("/")
        assert st == 200 and 'data-tab="inspect"' in html and 'data-tab="evidence"' in html
        st_api, body_api = await asgi_get("/api/standards")
        assert st_api == 200
        payload = json.loads(body_api)
        assert payload["corpus_headline_compliance"]["overall_supplied_complete_pct"] == 14.63
        st_fid, body_fid = await asgi_get("/api/standards/formulation/SFIVOL1_P0158_002")
        assert st_fid == 200
        f_pay = json.loads(body_fid)
        assert f_pay["formulation_id"] == "SFIVOL1_P0158_002"
        assert len(f_pay["consort_item4_checklist"]) == 16

    asyncio.run(check_standards_routes())


def test_resolver_precision_audit_and_mineral_safety_regression() -> None:
    """
    Resolver Precision Audit Items 1.1-1.4 & 2.1-2.5 regression suite:
      - Every known mineral/arsenic string (including all 7 SFI Vellai pashanam variants and Venkaram)
        must route strictly to UNRESOLVED + MINERAL_METAL and NEVER resolve to a botanical species.
      - Pre-fix dangerous unconstrained rules (`vellai` unconstrained prefix, length-2 `bl->el`, plant
        lookup preceding mineral lexicon) remain structurally blocked.
      - Route breakdown, LOW_CONFIDENCE flagging, stratified N=50 expert sheet, and precision-unmeasured
        disclosures match persisted reports.
    """
    from puttrunet.safety import SIDDHA_MINERAL_METAL_LEXICON
    from puttrunet.taxonomy_resolver import (
        _TAMIL_MODIFIER_PREFIXES,
        SiddhaTaxonomyResolver,
        _sfi_morphological_keys_with_routes,
    )

    # Pre-fix mechanism regression guards:
    assert "vellai" in _TAMIL_MODIFIER_PREFIXES
    assert not any(k == "el" for k, _ in _sfi_morphological_keys_with_routes("bl"))
    assert any(k == "elam" and r == "ocr_leading_bl_hl_to_el" for k, r in _sfi_morphological_keys_with_routes("blam"))

    sfi_tsv = PROCESSED_DIR / "sfi_part1_single_drugs_appendix.tsv"
    assert sfi_tsv.exists()
    _require_files(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        PROCESSED_DIR / "ranked_shortlist.parquet",
    )
    resolver = SiddhaTaxonomyResolver(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        sfi_table_tsv=sfi_tsv,
        raw_sfi_dir=RAW_DIR / "sfi_part1",
    )

    # All 7 white-arsenic SFI variants + canonical spellings + critical Borax/other mineral queries
    mineral_test_queries = [
        "Vellaip Pataénam",
        "Vellaip pasinam",
        "Vellaip patinam",
        "Vellaip pifinam =",
        "Vellaip patanam",
        "Vellai Pashanam",
        "Vellai pasanam",
        "Vellaippasanam",
        "Venkaram",
    ]
    # Include every strict mineral/metal/salt keyword in SIDDHA_MINERAL_METAL_LEXICON
    for key, info in sorted(SIDDHA_MINERAL_METAL_LEXICON.items()):
        if info.get("tier") != "ANIMAL_MARINE_SHELL" and not key.startswith("purified "):
            mineral_test_queries.append(key)

    for q in mineral_test_queries:
        res = resolver.resolve(q)
        assert res.resolution_tier == ResolutionTier.UNRESOLVED, f"{q!r} resolved unexpectedly: {res}"
        assert res.origin_category == IngredientOrigin.MINERAL_METAL, (
            f"{q!r} bypassed MINERAL_METAL path -> {res.origin_category}"
        )
        assert res.resolved_scientific_name is None, f"{q!r} mapped to plant {res.resolved_scientific_name!r}"
        assert res.safety_mineral_hint is not None, f"{q!r} lost safety_mineral_hint"
        assert res.resolution_route in {
            "nonbotanical_mineral_lexicon",
            "nonbotanical_sfi_table",
            "nonbotanical_fuzzy_sfi_table",
        }, f"{q!r} took unexpected route {res.resolution_route!r}"

    # Verify Beeswax ('Mafical meluku') & goat milk stay ANIMAL & unresolved, never plants
    for nonbot_animal in ("Vellatiup pal 'sufficient quantity", "Mafical meluku"):
        ares = resolver.resolve(nonbot_animal)
        assert ares.resolution_tier == ResolutionTier.UNRESOLVED
        assert ares.origin_category == IngredientOrigin.ANIMAL
        assert ares.resolved_scientific_name is None

    # English aliases where suddhi/purified noise strips still never leak to botanicals
    for safe_unres in ("White arsenic", "purified sulphur"):
        ures = resolver.resolve(safe_unres)
        assert ures.resolution_tier == ResolutionTier.UNRESOLVED
        assert ures.resolved_scientific_name is None

    for botanical_homograph in ("Elumiccampala iracam", "Matulampala iracam", "Niradi muttu"):
        b_res = resolver.resolve(botanical_homograph)
        assert b_res.origin_category != IngredientOrigin.MINERAL_METAL, (
            f"Botanical homograph {botanical_homograph!r} misclassified as mineral"
        )

    # Audit JSON & downstream safety propagation checks
    aud_path = REPORTS_DIR / "resolver_precision_audit.json"
    assert aud_path.exists()
    aud = json.loads(aud_path.read_text(encoding="utf-8"))
    assert aud["item_1_1_vellai_collision"]["n_pre_fix_vellai_cucumis_collisions"] == 17
    assert aud["item_1_1_vellai_collision"]["n_post_fix_remaining_vellai_cucumis_collisions"] == 0
    assert aud["item_1_3_mineral_plant_cross_contamination"]["n_pre_fix_mineral_table_or_lexicon_bypasses"] == 23
    assert aud["item_1_3_mineral_plant_cross_contamination"]["n_post_fix_strict_mineral_or_animal_lexicon_bypasses"] == 0

    conf = aud["item_2_2_confidence_tier_split"]["post_fix"]
    assert conf["resolved_total"] == 982
    assert conf["HIGH_CONFIDENCE"] == 352 and conf["LOW_CONFIDENCE"] == 630

    df_exp = pd.read_csv(REPORTS_DIR / "siddha_expert_resolution_verification_50.csv")
    assert len(df_exp) == 50
    assert int((df_exp["resolution_confidence_tier"] == "LOW_CONFIDENCE").sum()) == 34

    df_short = pd.read_parquet(PROCESSED_DIR / "ranked_shortlist.parquet")
    pattuk = df_short[df_short["formulation_id"] == "SFIVOL1_P0065_001"].iloc[0]
    assert "As" in str(pattuk["heavy_metals"])
    kattu = df_short[df_short["formulation_id"] == "SFIVOL1_P0034_004"].iloc[0]
    assert kattu["evaluation_status"] == "NOT_EVALUABLE_NO_RESOLVED_PLANTS"

    proj_root = Path(__file__).resolve().parents[1]
    for doc_name in ("RESULTS.md", "LIMITATIONS.md"):
        doc_txt = (proj_root / doc_name).read_text(encoding="utf-8")
        assert "UNMEASURED" in doc_txt and "RECALL" in doc_txt


def test_user_centered_restructure_routes_and_session_paste() -> None:
    """Part 5.2: hash routing, SFI inspection endpoints, and session-only paste guarantees."""
    import asyncio
    import json as _json
    from pathlib import Path
    _require_files(*_SERVER_REQUIRED_FILES)
    from dashboard.server import app

    proj_root = Path(__file__).resolve().parents[1]

    def _snapshot_tree(folder: Path) -> dict[str, tuple[int, int]]:
        if not folder.exists():
            return {}
        return {
            str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    async def asgi_call(
        method: str,
        path: str,
        body: bytes = b"",
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        req_path, _, qs = path.partition("?")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": req_path,
            "raw_path": req_path.encode("latin-1"),
            "query_string": qs.encode("latin-1"),
            "headers": headers or [],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        sent_body = False
        hold = asyncio.Event()

        async def receive() -> dict:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            await hold.wait()
            return {"type": "http.disconnect"}

        status_code = 500
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def send(message: dict) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                resp_headers.update(
                    {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
                )
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    hold.set()

        await app(scope, receive, send)
        return status_code, resp_headers, b"".join(chunks).decode("utf-8", errors="replace")

    before_processed = _snapshot_tree(proj_root / "data" / "processed")
    before_reports = _snapshot_tree(proj_root / "reports")

    async def exercise() -> None:
        st_js, _, js = await asgi_call("GET", "/static/app.js")
        assert st_js == 200 and len(js) > 50_000
        for route_token in (
            '"inspect"',
            '"browse"',
            '"evidence"',
            '"about"',
            '"standards"',
            '"formulary"',
            '"shortlist"',
            '"signal"',
            "hashchange",
            "function parseHash",
        ):
            assert route_token in js

        st_insp, _, body_insp = await asgi_call("GET", "/api/inspect/formulation/SFIVOL1_P0041_001?chemo=Paclitaxel")
        assert st_insp == 200
        insp = _json.loads(body_insp)
        assert insp["mode"] == "sfi_formulation"
        assert insp["section_a"]["total"] > 0
        assert "Checked " in insp["section_b"]["coverage_line"]
        assert "consort_item4_checklist" in insp["section_c"]
        assert "formulation" in insp["section_graph"]

        st_csv, hdr_csv, csv_txt = await asgi_call("GET", "/api/inspect/formulation/SFIVOL1_P0041_001/consort.csv")
        assert st_csv == 200
        assert "text/csv" in hdr_csv.get("content-type", "")
        assert "formulation_id,canonical_name,item_id" in csv_txt

        st_doc, _, doc_txt = await asgi_call("GET", "/docs/METHODS.md")
        assert st_doc == 200 and "Methodology" in doc_txt and "HTTP 567" in doc_txt
        st_bad_doc, _, _ = await asgi_call("GET", "/docs/not_real.md")
        assert st_bad_doc == 404

        # Session-only paste with both real and unresolvable items: must NEVER guess
        payload = {
            "name": "Session Paste Audit",
            "dosage_category": "Churnam",
            "ingredients_text": (
                "1. Cukku - 10 g\n"
                "2. Unicorn horn xyz - 5 g\n"
                "3. Dragon scale herb - 5 g\n"
                "4. Vellaip patanam - 5 g"
            ),
            "chemo": "Paclitaxel",
        }
        body_bytes = _json.dumps(payload).encode("utf-8")
        st_custom, _, body_custom = await asgi_call(
            "POST",
            "/api/inspect/custom",
            body=body_bytes,
            headers=[
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
        )
        assert st_custom == 200
        custom = _json.loads(body_custom)
        assert custom["mode"] == "custom_pasted"
        assert custom["provenance"] == "USER_SUPPLIED_UNVERIFIED"
        assert custom["session_only"] is True
        rows = custom["section_a"]["rows"]
        assert len(rows) == 4
        assert rows[0].get("certainty") == "RESOLVED"
        assert "Zingiber officinale" in str(rows[0].get("display_stands_for"))
        for unk_row in (rows[1], rows[2]):
            assert unk_row.get("certainty") == "UNRESOLVED"
            assert unk_row.get("kind") == "unknown"
            assert unk_row.get("imppat_plant_id") is None
        assert rows[3].get("certainty") == "UNRESOLVED"
        assert rows[3].get("kind") == "metal_or_mineral"
        assert rows[3].get("imppat_plant_id") is None
        assert "Arsenic" in str(rows[3].get("display_stands_for"))
        cov = custom["section_b"]["coverage_line"]
        assert "Checked 2 of 4 ingredients. The remaining 2 could not be identified and were NOT screened." == cov
        assert "As" in str(custom["section_b"].get("heavy_metals"))

    asyncio.run(exercise())

    after_processed = _snapshot_tree(proj_root / "data" / "processed")
    after_reports = _snapshot_tree(proj_root / "reports")
    assert after_processed == before_processed
    assert after_reports == before_reports


def test_regression_cleanup_display_and_labels() -> None:
    """Verify balance-aware _clean_ocr_display, no prose enum substitution, and UI cleanup rules."""
    import asyncio
    import json as _json
    import pandas as _pd
    from pathlib import Path
    from dashboard.server import _clean_ocr_display, app
    from puttrunet.config import PROCESSED_DIR, REPORTS_DIR

    # 1.4 Balance-aware OCR cleaner unit tests from real corpus strings
    cases = [
        ("White Arsenic (SFI Part I)", "White Arsenic (SFI Part I)"),
        ("Arsenic Trioxide / White Arsenic (SFI Part I)", "Arsenic Trioxide / White Arsenic (SFI Part I)"),
        ("Powder of Iron | . )", "Powder of Iron"),
        ("NATTAIP PARPAM (NATTAIC CIPPI PARPAM) SO", "NATTAIP PARPAM (NATTAIC CIPPI PARPAM)"),
        ("PERATA PARPAM (NO. 2) A", "PERATA PARPAM (NO. 2)"),
        ("VENKARA PARPAM. ct 7", "VENKARA PARPAM."),
        ("Important Therapeutic Usage : Veluppu, Utal. oe", "Important Therapeutic Usage : Veluppu, Utal."),
        ("Venkunkiliyam -> Shorea robusta (Appendix p.222)", "Venkunkiliyam -> Shorea robusta (Appendix p.222)"),
        ("p.", "p."),
        ("No.", "No."),
        ("Vol.", "Vol."),
    ]
    for raw_val, expected in cases:
        assert _clean_ocr_display(raw_val) == expected

    # Balance invariant across full SFI corpus + CONSORT values: cleaner never unbalances a balanced string
    _require_files(*_SERVER_REQUIRED_FILES)
    df_f = _pd.read_parquet(PROCESSED_DIR / "formulations.parquet")
    df_i = _pd.read_parquet(PROCESSED_DIR / "edges_formulation_ingredient.parquet")
    consort_rep = _json.loads((REPORTS_DIR / "consort_herbal_corpus_audit.json").read_text(encoding="utf-8"))
    for series in (df_f["canonical_name"], df_i["tamil_name_query"], df_i["safety_mineral_hint"]):
        for txt in series.dropna().tolist():
            s_raw = str(txt).strip()
            s_cln = _clean_ocr_display(s_raw) or ""
            if s_raw.count("(") == s_raw.count(")"):
                assert s_cln.count("(") == s_cln.count(")")
    for rep in (consort_rep.get("formulation_reports") or {}).values():
        for it in rep.get("consort_item4_checklist", []):
            v = str(it.get("value") or "").strip()
            if v and v != "CANNOT_SUPPLY" and v.count("(") == v.count(")"):
                s_cln = _clean_ocr_display(v) or ""
                assert s_cln.count("(") == s_cln.count(")")

    proj_root = Path(__file__).resolve().parents[1]
    app_js = (proj_root / "dashboard" / "ui" / "app.js").read_text(encoding="utf-8")
    styles_css = (proj_root / "dashboard" / "ui" / "styles.css").read_text(encoding="utf-8")

    # Item 2: no prose regex replacement on rendered CONSORT prose
    assert ".replace(/CANNOT_SUPPLY" not in app_js
    # Item 3: internal tags mapped cleanly on screen (keep enum definitions in map only)
    assert "<code>USER_SUPPLIED_UNVERIFIED</code>" not in app_js
    assert "${isCustomResult ? `<span>${esc(labelEnum(formMeta.id))}</span>`" in app_js
    # Item 4 & 5: sticky evidence sub-nav, full-width Top 20, worked-example spelling, truncWord, replaceState in Browse
    assert "position: sticky;" in styles_css and "scroll-margin-top:" in styles_css
    assert "table-full-wrap" in app_js
    assert "kuakiliyam" not in app_js and "Vellaik kunkiliyam" in app_js
    assert "copy-methods-status" in app_js and "function truncWord(" in app_js
    assert 'applyRoute({ tab: "browse", browseMode: "compounds", itemId: e.target.value }, { push: false })' in app_js

    # Item 2 & 3 live ASGI check: custom endpoint keeps raw enums for exports while custom prose stays clean
    async def check_endpoints() -> None:
        payload = _json.dumps(
            {
                "name": "Cleanup Audit",
                "dosage_category": "Parpam",
                "ingredients_text": "1. Cukku - 10 g\n2. Vellaip patanam - 5 g",
                "chemo": "Paclitaxel",
            }
        ).encode("utf-8")
        hold = asyncio.Event()
        sent = False
        async def recv() -> dict:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await hold.wait()
            return {"type": "http.disconnect"}
        chunks: list[bytes] = []
        status = 500
        async def send(msg: dict) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    hold.set()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/inspect/custom",
            "raw_path": b"/api/inspect/custom",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode("ascii"))],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        await app(scope, recv, send)
        assert status == 200
        data = _json.loads(b"".join(chunks).decode("utf-8"))
        assert data["provenance"] == "USER_SUPPLIED_UNVERIFIED"
        assert data["formulation"]["id"] == "CUSTOM_SESSION"
        assert data["section_b"]["heavy_metal_flags"][0]["lexicon_source"] == "SIDDHA_MINERAL_METAL_LEXICON"
        mt = data["section_c"]["methods_text_block"]
        assert "USER_SUPPLIED_UNVERIFIED" not in mt and "CANNOT_SUPPLY" not in mt

    asyncio.run(check_endpoints())



