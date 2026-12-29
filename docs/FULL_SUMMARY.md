# PuttruNet: full technical summary

This was the original README. The shorter version is [here](../README.md).

**What this is:** PuttruNet is provenance-enforced research standardisation, botanical nomenclature auditing, and computational safety-screening software built over *The Siddha Formulary of India, Part I* (*SFI Part I*, 1992) and public natural-product repositories (`IMPPAT 3.0`, `NPACT`, `DTP NCI-60`, `DPD-Cancer`, `TDC`). Evaluating `247 / 248` (`99.60%`) OCR-extracted formulations against the `16` sub-items of the Gagnier et al. CONSORT-Herbal Item 4 checklist (`247 × 16 = 3,952` cells) shows that the printed compendium completely specifies only **`14.63%` (`578 / 3,952`)** of required trial-reporting fields (**`61.54%` [`2,432 / 3,952`] explicit `CANNOT_SUPPLY`**, including `100%` of batch vouchers, solvents, manufacturers, and purity fingerprints), **`95.95%` (`237 / 247`)** of formulations contain at least one `AMBIGUOUS` or `UNRESOLVED` ingredient mention, and refusing LLM vernacular guessing yields **`44.70%` (`982 / 2,197`)** overall mention recall and **`55.39%` (`982 / 1,773`)** botanical-eligible recall once `323` minerals and `101` animal entries are separated. Pre-computed analyses include a bidirectional safety screen (`30 / 247` arsenicals flagged, `8 / 8` *Piper longum* aristolactams flagged for expert review, `553` IMPPAT tissue-culture contaminant edges removed) and an interactive four-tab audit workspace.

> **Crucial Disclosure — Quarantined AI Data (`data/unverified/`):**
> The `20` formulation records inside [`data/unverified/llm_reconstructed_formulations.jsonl`](../data/unverified/llm_reconstructed_formulations.jsonl) were **fabricated by a large language model from memory**. Every record is tagged `"provenance": "UNVERIFIED_LLM"`, was caught by our provenance gate (`test_honesty_gate_no_unverified_llm_in_processed_or_reports`), is **strictly quarantined**, is **excluded from every result, export, model, table, and UI view**, and is **retained deliberately in the repository as audit evidence**. Do not treat `data/unverified/` as primary or valid domain data.

---

## What It Found

1. **PRIMARY ANALYSIS — Small Positive Predicted Enrichment (`PuttruGATv2 in_ad_mean_prob`, `N = 1,149`, Stratified Permutation & HC3 OLS):** Across `N = 1,149` IMPPAT 3.0 Siddha plants with live NCBI PubMed covariates (`90` strict organ-neoplasm plants vs. `1,059` controls), `PuttruGATv2` `in_ad_mean_prob` yields **`1.1068×`** (`B = 100,000` PubMed $\times$ size stratified permutation `p = 0.005050`, `BH q = 0.007129`; covariate-controlled HC3 regression `beta = +0.022161, p = 0.005906`, `BH q = 0.008100`), replicating across `43 / 48` robustness cells spanning GNN, Random Forest, and HistGradientBoosting models (`reports/robustness_analysis.json`). Experimental NPACT bioassays (`N = 1,080`, `87` strict cancer plants) achieve only **`24.15%` statistical power** (`perm p = 0.165148`) and are underpowered rather than negative evidence; the `247`-formulation SFI pilot is also an **UNDERPOWERED PILOT** (`N = 194` evaluable / `53` `—`, `p = 0.3477–0.7360`).
2. **Compositional Signature (`+40.1%` Alkaloids, Pre-Specified Secondary Analysis, `N = 1,149`, Mann-Whitney U):** Specified on `2026-12-27` before computation (independent of all ML predictors), `90` strict cancer plants carry higher alkaloid proportions than `1,059` controls (**`13.09%` vs. `9.34%`**, `+40.1%`, contributing plants `68 / 90` vs. `509 / 1,059`, two-sided Mann-Whitney U `p = 0.000055`, **`BH q = 0.000385`**; `HC3 p = 0.082859`), led among classes present in `>= 5` plants per group by heterocyclic N-alkaloids (`58 / 90` vs. `402 / 1,059`, two-sided Mann-Whitney U `BH q = 0.000038`) and non-pentacyclic triterpenoids (`43 / 90` vs. `258 / 1,059`, two-sided Mann-Whitney U `BH q = 0.000038`). Rare `< 5`-plant sub-classes (*Taxane* `2 / 90` vs. `5 / 1,059`) are withheld (`reports/chemotype_stratified_analysis.json`).
3. **Method-Transfer Blind Spot & Size-Invariant Rescoring (`N = 816` / `N = 627` Quantitative NPACT; `N = 1,151` Siddha Cohort):** Across NPACT-measured actives (`N = 228 <= 1 uM`, `N = 391 <= 10 uM`), ensemble recall at `>= 0.50` is **`37.28%` (`85 / 228`, 95% Wilson CI `[31.26%, 43.72%]`)** at `<= 1 uM` and **`24.55%` (`96 / 391`, 95% Wilson CI `[20.55%, 29.05%]`)** at `<= 10 uM`, decaying steeply across potency bands (**`54.08%`** `<= 0.1 uM` [`53 / 98`] $\rightarrow$ **`24.62%`** `0.1–1 uM` [`32 / 130`] $\rightarrow$ **`6.75%`** `1–10 uM` [`11 / 163`] $\rightarrow$ **`1.73%`** `10–100 uM` [`3 / 173`]; Wilson CIs and precision-recall audits in `reports/predictor_sensitivity_audit.json`). This nanomolar training skew yields **`0 / 45` (`0.0%`)** flavonoid recall (`99.67%` in-AD) and places *Taxus wallichiana* (`#647 / 1,151` on Hypergeometric ranking) and *Curcuma longa* (`#881 / 1,151`, *Curcumin* `9.7 uM`, `ens = 0.4213`) below median, while **`0 / 4`** discrete `>= 0.25` chemotype strata pass BH permutation FDR individually (`BH q >= 0.0875`, `B = 100,000`). Concurrently, Hypergeometric mid-$P$ probit normalisation removes library-size dilution across `N = 1,151` plants (`Spearman rho = -0.4516` $\rightarrow$ `-0.0103, p = 0.7269`), moves *Catharanthus roseus* `#752` $\rightarrow$ `#21 / 1,151`, and separates `5` Tier A clinical cytotoxic plants from `11` staples (**`AUROC = 0.9636`**, two-sided Mann-Whitney U `p = 0.000916`, 2,000-bootstrap 95% CI `[0.8364, 1.0000]`).
4. **Tissue-Matched & Supportive-Care Nulls (`N = 40` vs. `447` CellMiner NCI-60; `N = 144` KEGG/GO Panel Tests):** Testing within-plant normalized CellMiner `DTP_NCI60_ZSCORE` profiles (`N = 40` organ-mapped vs. `447` controls) returns **`NULL`** for organ specificity (`B = 100,000` cross-plant stratified permutation `p = 0.240328`; **`0 / 7`** tested panels pass pre-registered BH permutation `q < 0.05`, with `Leukemia` showing unconfirmed test disagreement between `BH perm q = 0.090720` and `BH HC3 q = 0.018603`). Across downloaded `KEGG` & `QuickGO` supportive-care target panels (`MUCOSITIS = 315`, `NEUROPATHY = 321`, `MYELOSUPPRESSION = 168`) paired with degree-matched controls (`NEG_CTRL_DEGREE_MATCHED`, `N = 315`), **`0 / 48`** negative-control cells (`NEGATIVE_CONTROL_NULL`) and **`0 / 144`** supportive-care tests enrich (`min perm p = 0.075219, BH q >= 0.2183`).

### Plain-Language Caveats on Status
- **Resolution precision is UNMEASURED (`cohens_kappa = null`):** Reported percentages (`44.70%` overall, `55.39%` botanical-eligible) measure **recall against on-disk *SFI Part I* single-drug tables, NOT taxonomic accuracy** (`64.15%` [`630 / 982`] use `LOW_CONFIDENCE` rule routes).
- **Human Siddha expert verification has NOT been performed (`expert verification: not yet performed`):** Both generated practitioner review worksheets (`reports/siddha_expert_resolution_verification_50.csv` and `reports/siddha_expert_cancer_verification_sheet.csv`) remain unscored.
- ***The Siddha Pharmacopoeia of India* (Vols. I & II) is absent:** Unobtained digitally (blocked/absent online), leaving **`723` botanical-eligible mentions (`566` unique Tamil names)** with `no_authority_entry` and `53 / 247` formulations chemically unevaluable (`—`).
- **The ranked shortlist is a methodological demonstration ONLY:** Never a recommendation for laboratory, clinical, or dietary use.

---

## What PuttruNet Is NOT

- PuttruNet **does NOT identify therapeutic drug candidates** and **does NOT recommend any medical treatment, supplement, or preparation**.
- PuttruNet **does NOT authenticate physical plant raw material, batch extracts, or commercial products**, and makes **no substitute for herbarium voucher specimens or wet-lab chemical fingerprinting (`HPLC`/`HPTLC`/`LC-MS`)**.
- PuttruNet's cytotoxicity predictors reflect **broad NCI-60 antiproliferative growth inhibition**, **not** tumour selectivity over healthy human cells or human organ-site efficacy (`NULL` in CellMiner testing).
- Arsenic-containing SFI recipes (`30 / 247`) and macromolecular/calcined classes (`29.63%` ingredient mentions; `100 kDa` polysaccharides) lie outside small-molecule screening by construction (`LIMITATIONS.md` §8).

---

## How to Run (Verified Against a Clean Clone)

> **What works vs. what requires excluded datasets after cloning (`.gitignore`-filtered checkout):**
> This repository commits all source code, tests (`tests/`), pre-computed `reports/` (`*.md`, `*.json`, `*.csv`, `figures/*.png`, `saliency_svgs/*.svg`), derived `data/processed/*.tsv` tables, `neo4j_import/schema_and_import.cypher`, `data/unverified/`, and `data/raw/PROVENANCE_MANIFEST.json`, while **excluding** `data/raw/**` (except `PROVENANCE_MANIFEST.json`), `models/**`, `data/processed/*.parquet`, full OCR transcripts (`data/processed/sfi_part1_*_ocr.jsonl`), `neo4j_import/*.csv`, and `puttrunet.duckdb`.
> Directly out of the box (without re-acquiring raw datasets):
> - **Works immediately:** `python -m puttrunet.cli status` and `python -m puttrunet.cli consort-report SFIVOL1_P0158_002 --format text` (reads committed `reports/consort_herbal_corpus_audit.json`; `--rebuild` requires raw files), and `pytest -v tests/test_puttrunet.py` runs with **0 failures** (unit/report/honesty tests pass; data-dependent tests skip explicitly naming the missing file and pointing to [`DATA_ACQUISITION_GUIDE.md`](../DATA_ACQUISITION_GUIDE.md)).
> - **Requires restoring excluded data locally before running:**
>   1. `uvicorn dashboard.server:app` requires fetched `data/raw/standards/pmc_gagnier_efetch.xml`, `data/raw/imppat3/Plant_Information_IMPPAT.tsv`, and materialized `data/processed/*.parquet`.
>   2. `python -m puttrunet.cli extract-sfi` requires `data/raw/imppat3/Plant_Information_IMPPAT.tsv` and `data/raw/sfi_part1/Siddha_Formulary_of_India_Part_1.pdf`.
>   3. `python -m puttrunet.cli refresh-kg-and-enrichment --require-sfi` requires `data/processed/phytochemicals_scored.parquet` and `data/processed/bioinformation_2026_external_validation.parquet`.
>   4. `python scripts/generate_figures.py` requires `data/processed/siddha_plants.parquet` and sibling processed `.parquet` tables.

### Prerequisites
- **Python `>= 3.11`** (tested on Python `3.13.0`)
- **System binaries (only for SFI/SPI OCR re-extraction):** `tesseract` with `tam` + `eng` language packs (`brew install tesseract tesseract-lang` on macOS) and `poppler` (`pdftoppm`)
- **NCBI contact email (`NCBI_EMAIL`):** Required by `scripts/fetch_public_datasets.py` for NCBI E-utilities compliance (`export NCBI_EMAIL="<your-email-address>"`).

```bash
# 1. Create virtual environment and install PuttruNet + test extras
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Commands that work cleanly before downloading any excluded files:
python -m puttrunet.cli status
python -m puttrunet.cli consort-report SFIVOL1_P0158_002 --format text
MPLCONFIGDIR=/tmp/matplotlib-puttrunet pytest -v tests/test_puttrunet.py
```

To restore the full interactive UI, run all `23` tests without skips, train models, and reproduce analyses from scratch, fetch all excluded inputs below (`scripts/fetch_public_datasets.py` automates IMPPAT 3.0, NPACT, DPD-Cancer, CellMiner NCI-60, TDC/MoleculeNet, CONSORT-Herbal XML, and live PubMed counts, while `sfi_part1` and the *Bioinformation* 2026 PDF require separate downloads):

```bash
# 3. Fetch IMPPAT 3.0, NPACT, DPD-Cancer, CellMiner NCI-60, TDC/MoleculeNet, CONSORT-Herbal XML, and live NCBI PubMed covariates
export NCBI_EMAIL="<your-email-address>"
MPLCONFIGDIR=/tmp/matplotlib-puttrunet python scripts/fetch_public_datasets.py

# 4. Fetch the two remaining public raw sources not covered by fetch_public_datasets.py:
mkdir -p data/raw/external_validation data/raw/sfi_part1
curl -fL "https://www.bioinformation.net/022/973206300221582.pdf" \
  -o data/raw/external_validation/Balasubramani_2026_Bioinformation_88_Siddha_Formulations.pdf
curl -fL "https://archive.org/download/siddha-formulary-of-india-part-1/Siddha%20Formulary%20of%20India%20Part%201.pdf" \
  -o data/raw/sfi_part1/Siddha_Formulary_of_India_Part_1.pdf

# 5. Materialize external benchmark parquet, extract SFI, train models, rebuild KG & 100k permutation reports
python scripts/curate_external_validation.py
python -m puttrunet.cli extract-sfi
MPLCONFIGDIR=/tmp/matplotlib-puttrunet python -m puttrunet.cli run-all --require-sfi
# Optional: regenerate KEGG/GO supportive-care target mapping (downloads KEGG/QuickGO into data/raw/gene_sets/)
MPLCONFIGDIR=/tmp/matplotlib-puttrunet python -c "from puttrunet.supportive_care import run_part1_supportive_care_analysis; run_part1_supportive_care_analysis()"
MPLCONFIGDIR=/tmp/matplotlib-puttrunet python scripts/generate_figures.py

# 6. Run full test suite & launch web UI (http://localhost:8501/)
MPLCONFIGDIR=/tmp/matplotlib-puttrunet pytest -v tests/test_puttrunet.py
uvicorn dashboard.server:app --host 127.0.0.1 --port 8501
```

---

## Data You Must Obtain Yourself

- ***The Siddha Formulary of India, Part I* PDF (`Siddha_Formulary_of_India_Part_1.pdf`):** **NOT redistributed in this repository.** Our evaluation copy (`12,899,102` bytes, `SHA-256: 76bf360a038d4811d95078a96f4ebd1e84a8f9891eadbc64bbbc14276d0d8496`) was obtained from an open **Archive.org** archival scan (`https://archive.org/download/siddha-formulary-of-india-part-1/Siddha%20Formulary%20of%20India%20Part%201.pdf`) — **not** from an official Ministry of AYUSH or `.gov.in` server — and has **not** undergone page-by-page physical library verification.
- ***The Siddha Pharmacopoeia of India, Part I* (Vol. I 2008; Vol. II 2011):** Unobtained digitally; commercial print acquisition details and exact drop-in instructions (`data/raw/spi/`) live in [`DATA_ACQUISITION_GUIDE.md`](../DATA_ACQUISITION_GUIDE.md).
- **Automated Public Chemical & Bioassay Sets (`data/raw/**`):** Downloaded cleanly on demand using `scripts/fetch_public_datasets.py` and verified against `data/raw/PROVENANCE_MANIFEST.json`. Full source URLs, owners, and redistribution rules are documented in [`DATA_STATEMENT.md`](../DATA_STATEMENT.md).

---

## Limitations

Every empirical, structural, and documentary boundary is recorded in [`LIMITATIONS.md`](../LIMITATIONS.md), [`METHODS.md`](../METHODS.md), [`RESULTS.md`](../RESULTS.md), [`reports/ONE_PAGE_SUMMARY.md`](../reports/ONE_PAGE_SUMMARY.md), [`reports/AMBIGUITY_CASE_STUDY.md`](../reports/AMBIGUITY_CASE_STUDY.md), [`reports/PREREGISTRATION.md`](../reports/PREREGISTRATION.md), and [`reports/ABSTRACT.md`](../reports/ABSTRACT.md):
- Tier A positive controls comprise only `4–5` clinical species (cannot establish ranking validity alone; `AUROC = 0.9636` on `N = 5` vs `11`).
- Polyherbal formulation pilot (`UNDERPOWERED PILOT`) is underpowered (`N = 194` evaluable / `53` `—`, `p = 0.3477–0.7360`); *Bioinformation* 2026 external correlation (`N = 5`, `rho = -0.3000, p = 0.6238`, Fisher CI `[-0.9348, +0.7919]`) is `insufficient data for inference (N=5)`.
- Small-molecule predictors omit `100 kDa` immunomodulatory polysaccharides and thermal decoction/calcination products (`29.63%` mentions) and penalize `30 / 247` arsenicals (`As2O3` paradox).
- Machine botanical resolution precision (`cohens_kappa = null`) awaits Siddha practitioner review.

---

## Citation

- **Primary Source Formulary:** Government of India, Ministry of Health and Family Welfare, Department of Health (1992). *The Siddha Formulary of India, Part I*, First Edition (English). Delhi: Controller of Publications.
- **CONSORT Extension:** Gagnier JJ, Boon H, Rochon P, Moher D, Barnes J, Bombardier C (2006). Reporting randomized, controlled trials of herbal interventions: an elaborated CONSORT statement. *Annals of Internal Medicine*, 144(5):364–367 (`PMID 16520478`).
- **Phytochemical & Target Knowledge Base:** Vivek-Ananth RP et al. (2023). IMPPAT 2.0 / IMPPAT 3.0 release (`5 September 2026`), Institute of Mathematical Sciences, Chennai (*ACS Omega* 8:9).
- **Anticancer Assay Split & External Siddha Benchmark:** Strømme et al., DPD-Cancer (`arXiv:2603.26114`); Mangal et al., NPACT (*Nucleic Acids Research* 2013); Balasubramani et al. (2026), *Bioinformation* 22(3):1582–1592 (`PMID 42145347`).
- **Software:** Sanjeevi Uthchav S (`ORCID: 0009-0003-0222-5182`, `sanjeeviuthchavs23ad@psnacet.edu.in`) / PuttruNet Contributors (2026). *PuttruNet: Provenance-Enforced Standardisation, Botanical Auditing, and Safety Screening Software for Siddha Oncology* (MIT License; code only — see `LICENSE` and `DATA_STATEMENT.md`).
