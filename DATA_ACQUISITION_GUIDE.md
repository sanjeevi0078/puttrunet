# Physical-World Data Acquisition Guide ("Soldier Briefing")

This guide specifies the primary *Siddha Formulary* and *Siddha Pharmacopoeia* compendia used by `puttrunet`, showing exact ingestion, recovery, HTTP probe logs, commercial purchase routes, and WAF/repository blocks.

---

## 1. *The Siddha Formulary of India, Part I* — **ON DISK (`247 / 248` Formulations Extracted)**

* **Official Citation**: Government of India, Ministry of Health and Family Welfare, Department of Health (1992), *The Siddha Formulary of India, Part I* (First Edition, English; Controller of Publications, Civil Lines, Delhi — `284` PDF pages covering `248` declared compound formulations across Sections `1–23`, Plant [`311`], Mineral [`93`], Animal [`48`] Single-Drug tables, and Therapeutic Appendices `I–VI`).
* **On-Disk Path & Provenance Disclosure**: `puttrunet/data/raw/sfi_part1/Siddha_Formulary_of_India_Part_1.pdf` (`12,899,102` bytes / `12.3 MB`, SHA-256 `76bf360a038d4811d95078a96f4ebd1e84a8f9891eadbc64bbbc14276d0d8496`). Sourced from an open **Archive.org** archival item (`https://archive.org/details/siddha-formulary-of-india-part-1` · direct download `https://archive.org/download/siddha-formulary-of-india-part-1/Siddha%20Formulary%20of%20India%20Part%201.pdf`), **not an official AYUSH or `.gov.in` server**; page-level verification against a physical library copy has not been performed.
* **Digitization & Reconciliation Status (`reports/sfi_reconciliation_248.json`)**:
  - Formulations (`300-DPI` column-split `--psm 6` + `--psm 4` heading crop recovery): **`247 / 248` (`99.60%` recall**, `2,197` ingredient mentions; `12 / 13` baseline misses recovered, `0` false splits; only `22:11 Tiraksaik Kutinir` p. 178 remains irrecoverable due to horizontal dotted rules bisecting title glyphs).
  - Single-Drug Appendix tables (`450-DPI --psm 6` + cropped page-image visual verification `PRIMARY_SOURCE_VERIFIED`): all **`310` printed plant lines covering `311 / 311` serials** (accounting for combined line `46-47`; `304` with printed botanical names, `6` blank/`—` in print kept `UNRESOLVED`), **`93 / 93` mineral**, and **`48 / 48` animal** rows.

---

## 2. *The Siddha Pharmacopoeia of India, Part I (Vols. I & II)* — **UNOBTAINED / NOT SUBSTITUTED**

* **Official Citation**: Ministry of AYUSH / PCIM&H, Government of India, *The Siddha Pharmacopoeia of India, Part I, Volume I* (2008, `73` plant monographs) and *Volume II* (2011, `66` plant monographs).
* **Prior University Mirror (Untouched per Part 4 brief)**: `https://perpus.univpancasila.ac.id/repository/EBUPT181123.pdf` remained blocked by Tencent Cloud EdgeOne **`HTTP 567`** WAF in the earlier pass and was not retried.
* **Second Acquisition Attempt — Exact Probed URLs & HTTP Status Log (`2026-12-27`):**

| Repository / Query URL Probed (`curl` / Python Live Check) | HTTP / Transport Result | Finding for *SPI* Part I Vols. I & II |
| --- | --- | --- |
| `https://archive.org/metadata/siddha-formulary-of-india-part-1` | **`200`** | Item metadata checked (details page `https://archive.org/details/siddha-formulary-of-india-part-1`; `0` SPI volumes present) |
| Archive.org item contributor catalog query (via `archive.org/details/siddha-formulary-of-india-part-1`) | **`200`** | `8` total uploads listed (*SFI Part I*, *Bogar 7000*, *Korakkar*); **`0` SPI volumes** |
| `https://archive.org/advancedsearch.php?q=%22Siddha+Pharmacopoeia+of+India%22...` | **`200`** | **`0` matching records** on Archive.org |
| `https://archive.org/search?query=%22Siddha+Pharmacopoeia+of+India%22` | **`200`** | `0` SPI results (`Siddha Pharmacopoeia` returns historical TDL/API volumes only) |
| `https://catalog.hathitrust.org/Search/Home?lookfor=%22Siddha+Pharmacopoeia+of+India%22` | **`403`** | Forbidden (`HathiTrust` search blocked automated retrieval) |
| `https://books.google.com/books?q=%22Siddha+Pharmacopoeia+of+India%22` & API | **`429`** | Google rate-limit / anti-bot redirect (`sorry/index`) |
| `https://www.google.com/books/edition/_/3N4RAQAAMAAJ?hl=en` | **`200`** | Catalog metadata only (`has_full_pdf: False`, no downloadable PDF) |
| `https://nischennai.org/?s=pharmacopoeia` (`nischennai.org/main/`), `.../siddha-medicine-dossier/`, `.../library/` | **`200`** | Hosts NIS bylaws/dossier PDFs only; **`0` SPI Vol I/II PDFs** |
| `https://siddhacouncil.com/` & `https://www.siddhacouncil.com/` (CCRS) | **`403`** | Forbidden |
| `https://siddhacouncil.gov.in/` & `https://www.siddhacouncil.org/` | **`DNS error`** | Hostname does not resolve (`nodename nor servname provided`) |
| `https://pcimh.gov.in/` / `pcimh.gov.in/index.php` / `www.pcimh.gov.in/index1.php?...` | **`200` / `404` / `000`** | Homepage `200` has **`0` SPI PDF links**; subpaths `404`/`000` (`.gov.in` chain fails Python default SSL CA) |

* **Commercial Purchase Route (Print Acquisition Path):**
  Both volumes are commercially published physical government editions and must be acquired lawfully in print/scan before digitization if institutional library interlibrary loan fails:
  1. **Government Publisher / Official Counters:** Department of Publication (*Controller of Publications*), Civil Lines, Delhi, and authorized *PCIM&H* / *CCRS* publication sales counters.
  2. **Part I, Volume I (2008, `73` plant monographs):** Official Government price **₹300 / US\$30**; **ISBN `978-906489-1-5`** (set ISBN `978-906489-0-5`), stocked periodically via Indian academic/Indology distributors (e.g., *Vedams Books*, *Exotic India Art*, *Om Publications*, *Divine Books* ~₹400–₹500).
  3. **Part I, Volume II (2011, `66` plant monographs):** Official Government price **₹500**; **ISBN `9788191019520` (`8191019520`)**, listed via Indian academic booksellers (*Exotic India Art*, *Om Publications*, *Vedams Books* ~₹570–₹670).

* **Drop-in Path & Exact Re-Run Command (`Zero Authority Substitution`):**
  - No secondary pharmacopoeia or modern dictionary is substituted for *SPI*. Until *SPI Part I Vols. I & II* are legally placed in `puttrunet/data/raw/spi/`, Tier-1 `spi_authority_files_on_disk` remains `[]` (`Parsed_SPI_Index = 0`), and machine resolution rests solely on `Parsed_SFI_Part1_Table` (**`1,029 / 2,197 = 46.84%`** mentions `RESOLVED` + `9` `AMBIGUOUS`; **`536 / 1,342 = 39.94%`** unique names).
  - Once `SPI_Part1_Vol1.pdf` / `SPI_Part1_Vol2.pdf` are scanned/dropped into `puttrunet/data/raw/spi/` (note: Tamil monographs require `>= 300 DPI` `tesseract tam+eng` raster OCR rather than embedded text extraction), run from `puttrunet/`:

```bash
"../.venv/bin/python" -m puttrunet.cli extract-sfi
MPLCONFIGDIR=/tmp/matplotlib-puttrunet "../.venv/bin/python" -m puttrunet.cli refresh-kg-and-enrichment --require-sfi
```

---

## 3. Primary Review & Verification Sheets

* Primary review outputs live under `puttrunet/reports/`: `name_resolution_coverage.json`, `sfi_reconciliation_248.json`, `siddha_expert_resolution_verification_50.csv`, and `siddha_expert_cancer_verification_sheet.csv`.
