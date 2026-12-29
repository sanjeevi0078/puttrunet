# Quarantined Unverified LLM Data

These 20 records in `llm_reconstructed_formulations.jsonl` were written from a language model's memory, were never verified against any primary source on disk (such as *The Siddha Formulary of India, Part I* or *The Siddha Pharmacopoeia of India*), and **must not be used in any reported result**.

All `"Siddha Formulary of India..."` and other unverified book/section strings have been stripped from the `reference` field of each record, retaining only verifiable pointers to `data/raw/external_validation/Balasubramani_2026_Bioinformation_88_Siddha_Formulations.pdf` (*Balasubramani et al., Bioinformation 22(3):1582-1592 (2026), PMID 42145347*) for the study name/activity context (not ingredient lists).

Every record carries `"provenance": "UNVERIFIED_LLM"`. No file in `data/processed/`, `reports/`, `neo4j_import/`, or `puttrunet.duckdb` is permitted to ingest or reference these records.
