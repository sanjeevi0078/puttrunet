"""Command-line interface for PuttruNet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from puttrunet.config import DUCKDB_PATH, MODELS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.pipeline import (
    ingest_and_resolve_formulations,
    prepare_phytochemicals_and_npact,
    run_full_pipeline,
    run_kg_enrichment_and_ranking,
    train_and_benchmark_nci60,
    train_and_score_safety_models,
)
from puttrunet.sfi_extractor import (
    MissingOCREngineError,
    check_ocr_backend,
    compute_expert_verification_kappa,
    export_resolution_expert_verification_sheet,
    ingest_spi_pdfs,
)
from puttrunet.taxonomy_resolver import SiddhaTaxonomyResolver, build_name_resolution_coverage_report


def cmd_status() -> int:
    sfi_files = list((RAW_DIR / "sfi_part1").glob("*")) if (RAW_DIR / "sfi_part1").exists() else []
    spi_files = list((RAW_DIR / "spi").glob("*")) if (RAW_DIR / "spi").exists() else []
    try:
        ocr_info: dict[str, object] = {"ready": True, **check_ocr_backend()}
    except MissingOCREngineError as exc:
        ocr_info = {"ready": False, "error": str(exc)}

    status = {
        "raw_provenance_manifest": (RAW_DIR / "PROVENANCE_MANIFEST.json").exists(),
        "siddha_pubmed_counts_tsv": (RAW_DIR / "imppat3" / "Siddha_Plants_PubMed_Counts.tsv").exists(),
        "safety_models_trained": (MODELS_DIR / "safety_models.joblib").exists(),
        "puttrugatv2_nci60_trained": (MODELS_DIR / "puttrugatv2_nci60.pt").exists(),
        "duckdb_kg_ready": DUCKDB_PATH.exists(),
        "enrichment_report_ready": (REPORTS_DIR / "enrichment_and_validation_results.json").exists(),
        "ocr_backend": ocr_info,
        "offline_sfi_part1_files": [p.name for p in sfi_files if not p.name.startswith(".")],
        "offline_spi_files": [p.name for p in spi_files if not p.name.startswith(".")],
    }
    print(json.dumps(status, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="puttrunet",
        description="PuttruNet: KG + GNN Reverse-Pharmacology Framework for Siddha Oncology",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Execute full PuttruNet training, KG, enrichment & ranking pipeline")
    p_all.add_argument("--force-retrain", action="store_true", help="Retrain safety & NCI-60 GNN models from scratch")
    p_all.add_argument("--epochs", type=int, default=16, help="Number of epochs for PuttruGATv2 training")
    p_all.add_argument("--require-sfi", action="store_true", help="Hard-fail if data/raw/sfi_part1 has no primary SFI files")

    p_train = sub.add_parser("train-models", help="Standardize molecules and train safety + NCI-60 GNN models")
    p_train.add_argument("--force-retrain", action="store_true")
    p_train.add_argument("--epochs", type=int, default=16)

    p_ext = sub.add_parser(
        "extract-sfi",
        help="Run Tamil+English OCR/PDF extraction on SFI/SPI volumes and emit resolution coverage + expert sheet (hard-fails if SFI missing)",
    )
    p_ext.add_argument("--sfi-dir", type=Path, default=RAW_DIR / "sfi_part1", help="Directory containing SFI Part I/II PDFs or verified JSONLs")
    p_ext.add_argument("--spi-dir", type=Path, default=RAW_DIR / "spi", help="Directory containing parsed SPI monograph TSV/CSV/JSONL/PDF files")
    p_ext.add_argument("--part", type=int, default=1, help="SFI volume part number (1 or 2)")
    p_ext.add_argument("--ocr-lang", type=str, default="tam+eng", help="Tesseract OCR language pack(s)")
    p_ext.add_argument("--force-ocr", action="store_true", help="Force OCR rasterization even when PDF contains embedded text")

    p_ref = sub.add_parser(
        "refresh-kg-and-enrichment",
        help="Rebuild DuckDB/Neo4j KG, re-run 100k permutation enrichment & shortlist (e.g., after dropping SFI Part I PDF)",
    )
    p_ref.add_argument("--require-sfi", action="store_true", help="Hard-fail if data/raw/sfi_part1 has no primary SFI files")

    p_con = sub.add_parser(
        "consort-report",
        help="Generate CONSORT-Herbal Item 4 (4A-4F) standardization compliance report for an SFI formulation",
    )
    p_con.add_argument("formulation_id", type=str, help="Formulation ID (e.g. SFIVOL1_P0158_002) or exact canonical name")
    p_con.add_argument("--format", choices=("both", "json", "text"), default="both")
    p_con.add_argument("--rebuild", action="store_true", help="Rebuild corpus CONSORT audit JSON before rendering")

    sub.add_parser("status", help="Display dataset, offline physical-world compendium, and model status")

    args = parser.parse_args(argv)
    if args.command == "status":
        return cmd_status()
    if args.command == "extract-sfi":
        ingest_spi_pdfs(args.spi_dir, ocr_lang=args.ocr_lang, force_ocr=args.force_ocr)
        spi_extra = args.spi_dir / "spi_authority_overrides.tsv"
        resolver = SiddhaTaxonomyResolver(
            RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
            spi_dir=args.spi_dir,
            extra_authority_tsv=spi_extra if spi_extra.exists() else None,
        )
        df_forms, df_form_ing, corpus_mode = ingest_and_resolve_formulations(
            resolver,
            require_sfi=True,
            sfi_dir=args.sfi_dir,
            part_num=args.part,
            ocr_lang=args.ocr_lang,
            force_ocr=args.force_ocr,
        )
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        expert_sheet = REPORTS_DIR / "siddha_expert_resolution_verification_50.csv"
        export_resolution_expert_verification_sheet(df_form_ing, expert_sheet, n_sample=50, seed=42)
        expert_verif = compute_expert_verification_kappa(expert_sheet)
        cov = build_name_resolution_coverage_report(
            df_form_ing,
            resolver.spi_authority_files,
            expert_verification_status=str(expert_verif["status"]),
            sfi_authority_files=resolver.sfi_authority_files,
        )
        cov["corpus_mode"] = corpus_mode
        cov["n_formulations_extracted"] = int(len(df_forms))
        (REPORTS_DIR / "name_resolution_coverage.json").write_text(json.dumps(cov, indent=2), encoding="utf-8")
        print(json.dumps(cov, indent=2))
        return 0
    if args.command == "train-models":
        df_phy = prepare_phytochemicals_and_npact()
        df_phy, _ = train_and_score_safety_models(df_phy, force_retrain=args.force_retrain)
        train_and_benchmark_nci60(df_phy, epochs=args.epochs, force_retrain=args.force_retrain)
        return 0
    if args.command == "refresh-kg-and-enrichment":
        run_kg_enrichment_and_ranking(require_sfi=args.require_sfi)
        return 0
    if args.command == "consort-report":
        from puttrunet.consort import (
            build_corpus_consort_compliance,
            format_consort_report_text,
            get_formulation_consort_report,
        )

        if args.rebuild:
            build_corpus_consort_compliance(write_outputs=True)
        rep = get_formulation_consort_report(args.formulation_id)
        if args.format == "json":
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        elif args.format == "text":
            print(format_consort_report_text(rep))
        else:
            print(format_consort_report_text(rep))
            print("\n--- MACHINE-READABLE JSON ---")
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    if args.command == "run-all":
        run_full_pipeline(force_retrain=args.force_retrain, epochs=args.epochs, require_sfi=args.require_sfi)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
