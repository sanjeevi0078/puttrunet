# PuttruNet — Infrastructure for Reproducible & Safe Siddha Oncology Research (`Quantitative Results`)

> **What PuttruNet Is NOT (`Part 5.2`):** PuttruNet is **reproducibility, standardisation, and safety-auditing infrastructure** for Siddha oncology research. It **does NOT identify drug candidates**, **does NOT recommend any clinical treatment or formulary intervention**, and its ranked shortlists are **strictly a demonstration of size-invariant methodological normalisation — NOT a recommendation for laboratory selection**.
>
> **Core Framing (`Part 5.1` — Infrastructure First, Preserved Empirical Findings Second):** Every previously computed empirical result remains verbatim below. This system's primary contribution is quantifying what Classical Siddha texts actually specify versus omit for clinical trials (`14.63%` complete CONSORT-Herbal Item 4 coverage, `61.54%` `CANNOT_SUPPLY`), exposing nomenclature ambiguity (`95.95%` of formulations contain `>= 1` `AMBIGUOUS`/`UNRESOLVED` entry), auditing safety/database artifacts in both directions, and evaluating inflammation/supportive-care target mapping against degree-matched negative controls (`NEGATIVE_CONTROL_NULL`). The cytotoxicity enrichment, predictor-free chemotype signature, method-transfer normalisation benchmark, and tissue-matched null serve as quantitative supporting evidence within those explicit limits.
>
> **Supporting Empirical Outcomes (Preserved Verbatim — Original Order Retained for Audit Continuity):**
> 1. **SIGNIFICANT — Primary Endpoint (`PuttruGATv2` `in_ad_mean_prob`, Pre-Registered, With Potency-Gradient Caveat):** Across `N = 1,149` IMPPAT 3.0 Siddha species with live NCBI PubMed covariates (`90` strict organ-neoplasm plants vs. `1,059` controls), `PuttruGATv2` `in_ad_mean_prob` yields **`fold = 1.1068x`** (`B = 100,000` stratified `perm_p_one_sided = 0.005050`, `BH q = 0.007129`; covariate-controlled **`HC3 beta = +0.022161, p = 0.005906`**, `BH q = 0.008100`), replicating across `RandomForest` and `HistGradientBoosting` (`43 / 48` robustness cells pass two-sided BH FDR across both tests). Direct experimental NPACT testing (`N = 1,080`, `24.15%` achieved power) is **underpowered**, not proof of null. Ensemble known-active recall at `>= 0.50` is `37.28%` (`<= 1 uM`, `85/228`) and `24.55%` (`<= 10 uM`, `96/391`), falling steeply by potency (`54.08% <= 0.1 uM`, `24.62%` `0.1–1`, `6.75%` `1–10`, `1.73%` `10–100 uM`); while global HC3 cancer enrichment survives `alkaloid_frac + flavonoid_frac` (`p = 0.008634`) and `+ steroid_frac` (`p = 0.022997`), **`0 / 4`** discrete `>= 0.25` chemotype strata survive BH `q < 0.05` (`alkaloid-rich` `1.2563x, p = 0.021880, BH q = 0.087520` vs. `flavonoid-rich` `0.9249x, p = 0.815622`).
> 2. **COMPOSITIONAL — *Pre-Specified Secondary Analysis (Specified 2026-12-27, Before Computation; Not Part of the Original Pre-Registration)*:** Independent of any ML model predictions and thus immune to predictor blind spots, strict cancer plants (`N = 90`) contain **`+40.1%` higher total alkaloids** than controls (`N = 1,059`; `13.09%` vs. `9.34%`, contributing plants `68/90` vs. `509/1,059`, `Cohen's d = +0.1974`, `Cliff's delta = +0.2394`, two-sided `MWU p = 0.000055`, **`BH q = 0.000385`**; PubMed+size-adjusted `HC3 beta = +0.041330, p = 0.082859`), led among `>= 5`-plant sub-classes by `Alkaloid (Other N-Heterocycle)` (`58/90` vs. `402/1,059`, `1.6559x`, **`BH q = 0.000038`**, `HC3 adj p = 0.028527`) and `Triterpenoid / Non-Pentacyclic Terpenoid` (`43/90` vs. `258/1,059`, `2.0375x`, **`BH q = 0.000038`**). Sub-classes with `< 5` contributing plants (`Taxane / Taxoid Diterpenoid`, `2/90` vs. `5/1,059`) are withheld from signature claims (`Cohen's d unstable on near-zero-variance fractions`).
> 3. **METHOD-TRANSFER & RESOLUTION — Size-Invariant Ranking & Grounded Digitization (Recall Only):** Hypergeometric mid-$P$ probit scoring removes library-size bias (`Spearman rho = -0.4516` -> `-0.0103, p = 0.7269`), rescues *Catharanthus roseus* (`#752 -> #21 / 1,151`), separates expanded Tier A cytotoxic plants (`N = 5`, incl. *Colchicum luteum*) from staples (`N = 11`) at **`AUROC = 0.963636`** (`p = 0.000916`; historical `N = 4` `AUROC = 0.954545, p = 0.002930`), and pairs with bidirectional structural safety + `247 / 248` (`99.60%`) *SFI Part I* extraction achieving **`44.70%` (`982 / 2,197`)** overall recall and **`55.39%` (`982 / 1,773`, `55.4%`)** botanical-eligible recall (`no_authority_entry = 723` awaiting *SPI Vols. I–II*; precision **UNMEASURED**, `64.15% LOW_CONFIDENCE`).
> 4. **NULL & CONSTRAINTS — Tissue-Matched NCI-60 Specificity, Supportive-Care Panels (`Part 1`), & Underpowered Literature Overlap:** On CellMiner `DTP_NCI60_ZSCORE` profiles (`N = 40` organ-mapped vs. `447` controls), cross-plant stratified permutation is **`NULL` (`obs = +0.161501` vs. null `+0.0736`, `z = 0.7119`, `perm_p_one_sided = 0.240328`)** with **`0 / 7`** panels passing primary BH permutation `q < 0.05` (`LE` disagreement: `BH perm q = 0.090720` vs. `BH HC3 q = 0.018603`). On downloaded KEGG/GO supportive-care panels (Section 9), **`NEGATIVE_CONTROL_NULL` (`0 / 48` cells)** holds alongside **`0 / 144`** significant supportive-care tests (`min perm_p = 0.075219, BH q >= 0.2183`). Formulation pilot (`N = 194` evaluable / `53` not evaluable, `p = 0.3477–0.7360`) and external *Bioinformation* 2026 (`PMID 42145347`, `N = 5` evaluable, `Spearman rho = -0.3000, p = 0.6238`, Fisher 95% CI `[-0.9348, +0.7919]`) are **`insufficient data for inference (N=5)`** (`N = 29–30` required).
> 5. **STANDARDISATION & AMBIGUITY EXPOSURE (`Parts 2–4`):** Printed *SFI Part I* populates only **`14.63%`** (`578 / 3,952`) CONSORT-Herbal Item 4 cells completely (`38.46%` complete/partial; **`61.54%` explicit `CANNOT_SUPPLY`**); **`237 / 247` (`95.95%`)** formulations carry `>= 1` `AMBIGUOUS`/`UNRESOLVED` mention (**`220 / 247 = 89.07%`** botanical-only); `30 / 247` arsenicals and macromolecular/`29.63%` non-crude preparations remain explicit structural limits (`LIMITATIONS.md` §8).

All results reproduce deterministically via one command (Section 8). Structured brief: [`reports/ABSTRACT.md`](reports/ABSTRACT.md) · Plain-language overview: [`reports/ONE_PAGE_SUMMARY.md`](reports/ONE_PAGE_SUMMARY.md) · Ambiguity audit: [`reports/AMBIGUITY_CASE_STUDY.md`](reports/AMBIGUITY_CASE_STUDY.md) · Pre-registration record: [`reports/PREREGISTRATION.md`](reports/PREREGISTRATION.md).

### Corpus Status, *SFI Part I* Reconciliation (`247 / 248`), & IMPPAT Curation Baseline

| Artifact / Metric | Verified Result | Sample Size (`N`) / Test / Excluded | Computing File (`reports/` / `src/`) |
| --- | --- | --- | --- |
| Siddha medicinal plants evaluated | `1,151` (`1,151` with chemistry, `1,151` live PubMed) | `0` excluded (`1,149` with `>= 1` in-AD compound) | `kg.py`, `pipeline.py` -> `enrichment_and_validation_results.json` |
| Unique curated Siddha phytochemicals | `11,704` (`88,044` edges across `1,151` plants) | `55` culture-exclusive & `322` `plant cells/culture` edges removed (`24` plants; `118` exclusive pairs; full IMPPAT `553 / 196,220` removed; *C. roseus* `370` kept, `56` culture-only removed) | `kg.py::filter_imppat_culture_artifacts` -> `imppat_curation_audit.json` |
| *SFI Part I* OCR extraction recall (declared denominator **`248`**) | **`247 / 248 = 99.60%`** post-recovery (`0` false splits; `12 / 13` misses recovered) | Baseline pass-1 was `236` emitted (`235 / 248 = 94.76%` true + `1` wrap split); **`1`** irrecoverable (`22:11 Tiraksaik Kutinir`, p. 178, dashed rules bisect title) | `sfi_part1_parser.py::reconcile_sfi_part1_248` -> `sfi_reconciliation_248.json` |
| *SFI Part I* Single-Drug Appendix tables | **`310` printed plant lines covering all `311 / 311` serials** (`304` botanical, `6` blank/`—` kept `UNRESOLVED`), **`93 / 93`** mineral, **`48 / 48`** animal | Prior baseline `409` (`271 / 91 / 47`); combined line `46-47` (`p. 213`); recovered via `450-DPI --psm 6` (`241`) + page-image transcription (`69`) | `sfi_part1_parser.py` -> `sfi_reconciliation_248.json` |
| *Siddha Pharmacopoeia of India (SPI)* | `spi_authority_files_on_disk = []` (`0` parsed monographs) | `EBUPT181123.pdf` blocked (`HTTP 567 WAF`); searches on Archive.org, HathiTrust (`403`), Google Books (`429`/no-PDF), `nischennai.org` (`200`, `0`), CCRS (`403`/DNS), `pcimh.gov.in` (`200`, `0`) empty | `taxonomy_resolver.py` -> `name_resolution_coverage.json` |
| Quarantined legacy LLM reconstructions | `20` rows isolated in `data/unverified/` | `0` rows in processed tables/UI (`pytest` honesty gate verified) | `test_puttrunet.py::test_honesty_gate...` |

---

## 1. Primary Endpoint — Plant-Level Chemical Enrichment & Full `48`-Cell BH Robustness (`src/puttrunet/robustness.py`)

Evaluated across `N = 1,151` Siddha plants (`1,149` with in-AD predictions and live NCBI PubMed covariates; `90` strict organ-neoplasm plants, `398` broad neoplasm plants) using exact stratified Monte Carlo permutations (`B = 100,000` within `16` joint PubMed $\times$ library-size strata) and HC3 robust OLS regression (`reports/robustness_analysis.json`, full 48-cell ledger in [`reports/PREREGISTRATION.md`](reports/PREREGISTRATION.md)):

| Model Family | Endpoint (`strict cancer`, `live_pubmed_all`) | `N` (`Cancer`) | Fold | `perm_p (1s)` | **`BH q (Perm 1s)`** | `HC3 reg p (2s)` | **`BH q (HC3 2s)`** | `size_rho` (`log1p_n_phy`) | Source File |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`PuttruGATv2` [LOCKED PRIMARY]** | `in_ad_mean_prob` | `1,149 (90)` | **`1.1068x`** | **`0.005050`** | **`0.007129`** | **`0.005906`** | **`0.008100`** | `-0.3522` | `robustness.py` |
| `RandomForest_ECFP4_2D` | `in_ad_mean_prob` | `1,149 (90)` | `1.1317x` | `0.011370` | `0.014362` | `0.017806` | `0.020350` | `-0.2257` | `robustness.py` |
| `HistGradientBoosting_ECFP4_2D` | `in_ad_mean_prob` | `1,149 (90)` | `1.1723x` | `0.001080` | `0.002378` | `0.001833` | `0.003343` | `-0.3532` | `robustness.py` |
| `PuttruGATv2` | `above_thr_frac` (`P >= 0.54`) | `1,149 (90)` | `1.5898x` | `0.006380` | `0.008750` | `0.007312` | `0.009486` | `+0.2093` | `robustness.py` |
| `RandomForest_ECFP4_2D` | `above_thr_frac` (`P >= 0.46`) | `1,149 (90)` | `1.2244x` | `0.028870` | `0.030616` | `0.038034` | `0.041492` | `+0.0649` | `robustness.py` |
| `HistGradientBoosting_ECFP4_2D` | `above_thr_frac` (`P >= 0.39`) | `1,149 (90)` | `1.3020x` | `0.004350` | `0.006705` | `0.001773` | `0.003343` | `-0.0265` | `robustness.py` |
| `PuttruGATv2` | `rank_pct_mean` | `1,149 (90)` | `1.0465x` | `0.047890` | `0.048909` | **`0.067100`** | **`0.068528`** | `-0.4253` | `robustness.py` |
| `RandomForest_ECFP4_2D` | `top5_prob` | `1,149 (90)` | `1.0719x` | `0.029340` | `0.030616` | **`0.053793`** | **`0.056904`** | `+0.5882` | `robustness.py` |
| `PuttruGATv2` (superseded v1) | `top5_prob` | `1,149 (90)` | `1.1256x` | `0.000070` | `0.000480` | `0.000237` | `0.000658` | `+0.5816` | `robustness.py` |
| `measured_npact` (**UNDERPOWERED**) | `npact_hit_rate_among_measured` | `1,080 (87)` | `1.0378x` | `0.165148` | `—` | `0.229023` | `—` | `-0.4037` | `robustness.py` |

- **48-Cell BH FDR Summary (`reports/robustness_analysis.json`):** `48 / 48` cells satisfy `bh_q_perm_one_sided < 0.05`; **`43 / 48`** satisfy both `bh_q_perm_two_sided < 0.05` and `bh_q_hc3_two_sided < 0.05` (`44 / 48` nominal; `gnn_only_signal_warning = false`). Real `200`-bin (`B = 100,000`) empirical null histograms are persisted inside every cell.
- **Unscreened "Dark Space" & Measured NPACT Power Reality (`enrichment_and_validation_results.json`):** Phytochemicals never screened in NPACT (`gnn_unscreened_mean_prob`, `N = 1,112`) show `HC3 beta = +0.024284, p = 0.007373`; broad NPACT HC3 (`N = 1,151`, `398` broad plants) yields `p = 0.069390`. Because `11,061 / 11,704` (`94.51%`) curated Siddha phytochemicals lack NPACT bioassays (`643` matched, `351` active `<= 10 uM`), `npact_hit_rate_among_measured` has only **`24.15%` achieved power** (`MDE Cohen's d = 0.3132`), so `p = 0.165148` is labelled **UNDERPOWERED (achieved power 24.2%)**.

### 1.1 Predictor Sensitivity on Known Actives, Potency-Band Decay, & Single-Mechanism Explanation (`src/puttrunet/predictor_audit.py` -> `reports/predictor_sensitivity_audit.json`)

> **Plain-Language Predictor Validity Disclosure & Single-Mechanism Summary:** Recall on experimentally measured NPACT actives at `>= 0.50` is **poor overall** (`37.28%` [`85 / 228`, 95% Wilson CI `31.26%–43.72%`] at `<= 1 uM` and `24.55%` [`96 / 391`, CI `20.55%–29.05%`] at `<= 10 uM` across IMPPAT; `30.99%` and `20.88%` in curated Siddha). **The steep potency-decay gradient — falling 31-fold from `54.08%` (`<= 0.1 uM`) to `24.62%` (`0.1–1 uM`), `6.75%` (`1–10 uM`), and `1.73%` (`10–100 uM`) — is the single underlying mechanism explaining four seemingly separate anomalies:** (1) the severe **chemotype blind spot** (`0 / 45 = 0.0%` flavonoids at `99.67%` In-AD, `0 / 23 = 0.0%` sesquiterpenoids, and `0 / 2` curcuminoids, which typically show moderate `1–50 uM` rather than nanomolar NCI-60 growth inhibition vs. nanomolar Vinca alkaloids [`87.50% <= 1 uM`] and cardenolides/withanolides [`76.92% <= 1 uM`]); (2) the **`DPD-train Activity = 0` label on *Curcumin*** despite an exact training structure match (`Tc = 1.0000`) and measured NPACT activity at `9.7 uM`, leaving its ensemble probability at `0.4213`; (3) ***Taxus wallichiana* ranking `#647 / 1,151`** (`43.87th` pct) because only `7 / 151` (`4.64%`) of its mostly non-paclitaxel in-AD metabolites clear DPD-Cancer's nanomolar-skewed `0.50` threshold (`pred_z = -0.9110`), overriding its positive measured NPACT (`+1.2549`) and COSMIC target (`+6.4382`) evidence; and (4) ***Curcuma longa* sinking to `#881 / 1,151`** (`23.54th` pct, `pred_z = -2.6452`) because curcuminoids (`9.7 uM`) and volatile terpenoids fall below DPD-Cancer's high-potency boundary, leaving only `3 / 159` (`1.89%`) compounds `>= 0.50` despite strong measured literature evidence (`+1.9564`, `+4.4118`).

- **Known-Active Recall Across All IMPPAT (`N = 18,314`) and Curated Siddha (`N = 11,704`) (`>= 0.50` cutoff, 95% Wilson CI):**

| Cohort & Measured Potency Cutoff (`N`) | Stratum (`N`) | `Ensemble` (`>= 0.50`) | `PuttruGATv2` (`>= 0.50`) | `RandomForest` (`>= 0.50`) | `HGB` (`>= 0.50`) |
| --- | --- | --- | --- | --- | --- |
| **All IMPPAT `<= 1 uM`** (`N = 228`) | All (`228`) | **`37.28%`** (`[31.26, 43.72]`, `85`) | `39.04%` (`[32.93, 45.50]`) | `45.18%` (`[38.85, 51.66]`) | `39.04%` (`[32.93, 45.50]`) |
| All IMPPAT `<= 1 uM` (`in_ad` vs. `out_of_ad`) | `214` vs. `14` | `39.25%` (`[32.95, 45.93]`) / `7.14%` (`[1.27, 31.47]`) | `39.72%` / `28.57%` | `48.13%` / `0.00%` | `41.59%` / `0.00%` |
| **All IMPPAT `<= 10 uM` potency** (`N = 391`) | All (`391`) | **`24.55%`** (`[20.55, 29.05]`, `96`) | `28.13%` (`[23.91, 32.79]`) | `34.53%` (`[29.99, 39.37]`) | `28.39%` (`[24.15, 33.05]`) |
| All IMPPAT `<= 10 uM` (`in_ad` vs. `out_of_ad`) | `375` vs. `16` | `25.33%` (`[21.20, 29.97]`) / `6.25%` (`[1.11, 28.33]`) | `28.27%` / `25.00%` | `36.00%` / `0.00%` | `29.60%` / `0.00%` |
| All IMPPAT pipeline `npact_active_10um` (`N = 448`*) | All (`448`) | `22.10%` (`[18.50, 26.17]`, `99`) | `25.00%` (`[21.21, 29.21]`) | `31.03%` (`[26.92, 35.46]`) | `27.01%` (`[23.11, 31.30]`) |
| **Curated Siddha `<= 1 uM`** (`N = 171`) | All (`171`) | **`30.99%`** (`[24.54, 38.28]`, `53`) | `32.16%` (`[25.62, 39.49]`) | `39.77%` (`[32.73, 47.25]`) | `32.75%` (`[26.16, 40.09]`) |
| **Curated Siddha `<= 10 uM` potency** (`N = 297`) | All (`297`) | **`20.88%`** (`[16.64, 25.85]`, `62`) | `23.91%` (`[19.41, 29.07]`) | `31.99%` (`[26.94, 37.49]`) | `24.58%` (`[20.03, 29.78]`) |

  *\*`npact_active_10um` flag adds `57` in-vivo active rows (`54` Siddha) whose in-vitro `best_potency_um` is `> 10 uM` or `NaN`. At MCC thresholds (`HGB = 0.39`, `RF = 0.46`, `GNN = 0.54`), All-IMPPAT `<= 1 uM` recall is `HGB 55.26%`, `RF 49.12%`, `GNN 33.33%`.*

- **Recall by Measured NPACT Potency Band (`>= 0.50` Ensemble, 95% Wilson CI):**

| Disjoint NPACT Potency Band | All IMPPAT (`N = 816` Matched / `627` IC50) Recall `[95% CI]` | Hits / `N` | `GNN` / `RF` / `HGB` Recall (`>=0.50`) | Curated Siddha (`N = 643` / `485` IC50) Recall `[95% CI]` | Hits / `N` |
| --- | ---: | ---: | --- | ---: | ---: |
| **`<= 0.1 uM`** | **`54.08%`** `[44.25%, 63.61%]` | `53 / 98` | `51.02% / 62.24% / 54.08%` | **`50.00%`** `[38.44%, 61.56%]` | `34 / 68` |
| **`0.1 - 1 uM`** | **`24.62%`** `[18.01%, 32.68%]` | `32 / 130` | `30.00% / 32.31% / 27.69%` | **`18.45%`** `[12.14%, 27.02%]` | `19 / 103` |
| **`1 - 10 uM`** | **`6.75%`** `[3.81%, 11.68%]` | `11 / 163` | `12.88% / 19.63% / 13.50%` | **`7.14%`** `[3.80%, 13.02%]` | `9 / 126` |
| **`10 - 100 uM`** | **`1.73%`** `[0.59%, 4.97%]` | `3 / 173` | `4.62% / 6.94% / 12.14%` | **`2.22%`** `[0.76%, 6.33%]` | `3 / 135` |
| `> 100 uM` | `6.35%` `[2.50%, 15.22%]` | `4 / 63` | `4.76% / 11.11% / 7.94%` | `7.55%` `[2.97%, 17.86%]` | `4 / 53` |
| `Unquantified / NaN IC50` | `5.82%` `[3.28%, 10.12%]` | `11 / 189` | `7.94% / 4.23% / 5.82%` | `5.06%` `[2.59%, 9.67%]` | `8 / 158` |

- **Precision-Recall Sweep (`0.05`–`0.95` in `0.05` steps, NPACT-Measured Only) & 80%-Recall Cutoff:**
  - Quantitative IC50 (**All IMPPAT `N = 627`**): **`AP (<= 1 uM) = 0.6709`**, **`AP (<= 10 uM) = 0.8003`** (Curated Siddha `N = 485`: `AP = 0.6074` / `0.7695`). All NPACT-matched (`N = 816`): **`AP (<= 1 uM) = 0.6054`**, **`AP (<= 10 uM) = 0.7142`** (Siddha `N = 643`: `0.5412` / `0.6813`).

| Ensemble Cutoff | `<= 1 uM` Recall | `<= 1 uM` Prec. (`N=627` / `816`) | `<= 10 uM` Recall | `<= 10 uM` Prec. (`N=627` / `816`) | Siddha (`11,704`) Flagged Active |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.05` | `96.93%` | `36.71% / 30.36%` | `97.19%` | `63.12% / 52.20%` | `9,330` (`79.72%`) |
| `0.10` | `87.28%` | `36.92% / 31.54%` | `89.26%` | `64.75% / 55.31%` | `7,066` (`60.37%`) |
| `0.15` | `78.95%` | `39.13% / 33.64%` | `78.01%` | `66.30% / 57.01%` | `5,663` (`48.39%`) |
| `0.20` | `74.56%` | `43.04% / 38.12%` | `68.03%` | `67.34% / 59.64%` | `4,439` (`37.93%`) |
| `0.25` | `70.18%` | `49.08% / 43.84%` | `61.38%` | `73.62% / 65.75%` | `3,404` (`29.08%`) |
| `0.30` | `64.47%` | `53.65% / 48.04%` | `53.20%` | `75.91% / 67.97%` | `2,604` (`22.25%`) |
| `0.35` | `59.65%` | `59.39% / 53.97%` | `46.04%` | `78.60% / 71.43%` | `1,913` (`16.34%`) |
| `0.40` | `52.63%` | `63.49% / 57.42%` | `40.41%` | `83.60% / 75.60%` | `1,378` (`11.77%`) |
| `0.45` | `46.05%` | `74.47% / 68.18%` | `32.48%` | `90.07% / 82.47%` | `997` (`8.52%`) |
| **`0.50` [OPERATING]** | **`37.28%`** | **`82.52% / 74.56%`** | **`24.55%`** | **`93.20% / 84.21%`** | **`704` (`6.02%`)** |
| `0.55` | `32.89%` | `84.27% / 75.00%` | `21.74%` | `95.51% / 85.00%` | `502` (`4.29%`) |
| `0.60` | `28.07%` | `82.05% / 74.42%` | `18.93%` | `94.87% / 86.05%` | `355` (`3.03%`) |
| `0.65` | `22.37%` | `86.44% / 77.27%` | `14.58%` | `96.61% / 86.36%` | `270` (`2.31%`) |
| `0.70` | `19.30%` | `93.62% / 83.02%` | `11.76%` | `97.87% / 86.79%` | `198` (`1.69%`) |
| `0.75` | `15.35%` | `94.59% / 85.37%` | `9.46%` | `100.0% / 90.24%` | `140` (`1.20%`) |
| `0.80` | `10.53%` | `96.00% / 88.89%` | `6.39%` | `100.0% / 92.59%` | `76` (`0.65%`) |
| `0.85` | `3.51%` | `100.0% / 100.0%` | `2.05%` | `100.0% / 100.0%` | `27` (`0.23%`) |
| `0.90` | `0.44%` | `100.0% / 100.0%` | `0.26%` | `100.0% / 100.0%` | `4` (`0.03%`) |
| `0.95` | `0.00%` | `— / —` | `0.00%` | `— / —` | `0` (`0.00%`) |

- **Exact `80%`-Recall Threshold (`<= 1 uM`):** **`0.1481`** (`80.26% = 183 / 228`; `0.1294` in Siddha = `80.12%`; `0.10` on `0.05` grid = `87.28%`). At `0.1481`, precision drops to **`39.19%`** (`N = 627`; `33.52%` on `N = 816`) and **`5,709 / 11,704` (`48.78%`)** of Siddha compounds are flagged active. Operating cutoff `0.50` is **retained unchanged** ([`METHODS.md`](METHODS.md), [`reports/PREREGISTRATION.md`](reports/PREREGISTRATION.md)).
- **Paclitaxel, Curcumin, AD & Blind-Spot Specifics:** *Paclitaxel* (`Tc = 1.0000`, `DPD-train Activity = 1`, `NPACT = 0.0012 uM`): `GNN = 0.8598`, `RF = 0.9981`, `HGB = 0.9385`, `Ensemble = 0.8952`. *Curcumin* (`Tc = 1.0000`, `NPACT = 9.7 uM`, **`DPD-train Activity = 0`**): `GNN = 0.2386`, `RF = 0.4740`, `HGB = 0.6445`, **`Ensemble = 0.4213`** (`spread = 0.4059`). Twelve of 19 structural classes fall below the `20.88%` global Siddha `<= 10 uM` rate (led by `0 / 45 = 0.0%` `Flavonoids` at `99.67%` In-AD, `0 / 23` `Sesquiterpenoids`, `0 / 21` `Simple Phenolics`, `0 / 8` `Coumarins`, `0 / 7` `Aliphatic Lipids`, `0 / 2` `Anthraquinones`, `0 / 2` `Curcuminoids`, `0 / 1` `Monoterpenoids`; plus `13.64%` `Triterpenoids Non-Pentacyclic`, `14.81%` `Pentacyclic Triterpenoids`, `16.67%` `Diterpenoids`, `18.18%` `Lignans`), versus `Indole/Vinca Alkaloids` (`66.67%`) and `Steroids/Withanolides` (`57.63%`). Both *Taxus* (`wallichiana` `93.21%`, `baccata` `98.44%`) and *Curcuma longa* (`84.13%`) lie mainly inside the AD.

### 1.2 Chemotype-Stratified Sensitivity Check (`src/puttrunet/chemotype_analysis.py` -> `reports/chemotype_stratified_analysis.json`)

Within mutually exclusive dominant chemotype strata (`>= 0.25` threshold, `N = 1,149`) and continuous HC3 adjustments:

| Chemotype Stratum (`>= 0.25`) | `N` (`Cancer`) | `Fold` | `Perm p (1s)` | **`BH q (Perm 1s)`** | `HC3 beta (p)` | Power (Obs `d`) | `RF` / `HGB` Fold (`Perm p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`alkaloid-rich`** | `136 (14)` | **`1.2563x`** | `0.021880` | **`0.087520`** | `+0.049268` (`0.119915`) | `36.17%` | `1.513x (0.00123)` / `1.464x (0.00090)` |
| `steroid-rich` | `208 (11)` | `1.0480x` | `0.284717` | `0.379623` | `+0.022877` (`0.373328`) | `5.25%` | `1.035x (0.36675)` / `1.016x (0.41799)` |
| **`flavonoid-rich`** | `151 (8)` | **`0.9249x`** | `0.815622` | `0.815622` | `-0.014823` (`0.332387`) | `24.21%` *(neg)* | `0.894x (0.78001)` / `0.912x (0.73863)` |
| `mixed` | `654 (57)` | `1.0726x` | `0.059759` | `0.119518` | `+0.014164` (`0.075520`) | `9.47%` | `1.079x (0.12358)` / `1.138x (0.01759)` |

- **Continuous HC3 Models (`N = 1,149`):** Baseline `beta_cancer = +0.022161` (`p = 0.005906`, `R^2 = 0.1259`) **survives** `+ alkaloid_frac + flavonoid_frac` (**`beta = +0.020496, p = 0.008634`**, `R^2 = 0.1425`), attenuates `-26.2%` when adding `steroid_frac` (`+0.190135` slope, **`beta_cancer = +0.016352, p = 0.022997`**, `R^2 = 0.3139`), and yields `+0.021049, p = 0.002584` (`R^2 = 0.3943`) with all 5 major chemotypes. Wait-listed stratum FDR: **`0 / 4`** pass BH `q < 0.05` on GNN (`alkaloid-rich` passes BH under `RF q = 0.0049` & `HGB q = 0.0036`; `mixed` passes under `HGB q = 0.0352`).

---

## 2. Pre-Specified Secondary Analysis — Predictor-Free Chemotype Composition (`N = 90` Strict Cancer vs. `N = 1,059` Controls)

> **Formal Pre-Registration Status:** **Pre-specified secondary analysis (specified 2026-12-27, before computation; not part of the original pre-registration).** Computed strictly from RDKit SMARTS chemical structure classes ([`siddha_plant_chemotypes.parquet`](data/processed/siddha_plant_chemotypes.parquet), [`reports/chemotype_stratified_analysis.json`](reports/chemotype_stratified_analysis.json), [`fig8_chemotype_composition_comparison.png`](reports/figures/fig8_chemotype_composition_comparison.png)) with zero ML model predictions, rendering it immune to the Section 1.1 potency-gradient blind spot. This analysis supplements — and does **not** replace — Section 1's locked primary endpoint ([`reports/PREREGISTRATION.md`](reports/PREREGISTRATION.md)). Every row reports exact non-zero contributing plant counts (`n_nz`), and any sub-class with `< 5` contributing plants in either group is excluded from signature claims.

### 2.1 Major Chemotype Group Comparison (`N = 90` Strict Cancer vs. `N = 1,059` Controls)

| Aggregate Chemotype Group | Contributing Plants (`C/90` vs. `Ctrl/1,059`) | Mean Cancer vs. Ctrl | Ratio | `Cohen's d` | `Cliff's delta` | `MWU p (2s)` | **`MWU BH q`** | `HC3 Adj beta (p)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total Alkaloids** *(Indole + Heterocyclic + Acyclic N)* | **`68 / 90` vs. `509 / 1,059`** | **`13.09%` vs. `9.34%`** | **`1.4009x`** | **`+0.1974`** | **`+0.2394`** | `0.000055` | **`0.000385`** | `+0.041330` (`0.082859`) |
| `Lipids / Sugars / Miscellaneous` | `84 / 90` vs. `794 / 1,059` | `23.49%` vs. `19.72%` | `1.1907x` | `+0.1888` | `+0.1755` | `0.005341` | `0.018694` | `+0.025633` (`0.200517`) |
| `Indole / Vinca Alkaloids` *(subset)* | `21 / 90` vs. `137 / 1,059` | `0.96%` vs. `1.34%` | `0.7206x` | `-0.0534` | `+0.0942` | `0.013069` | `0.030494` | `-0.001898` (`0.633114`) |
| `All Terpenoids` | `81 / 90` vs. `807 / 1,059` | `27.74%` vs. `25.92%` | `1.0703x` | `+0.0722` | `+0.0915` | `0.146630` | `0.256603` | `-0.039338` (`0.088065`) |
| `Flavonoids / Chalcones` | `63 / 90` vs. `607 / 1,059` | `8.13%` vs. `10.71%` | `0.7591x` | `-0.1452` | `+0.0453` | `0.458755` | `0.535214` | `-0.001959` (`0.877084`) |
| `Non-Flavonoid Phenolics / Quinones / Lignans` | `74 / 90` vs. `782 / 1,059` | `15.51%` vs. `19.48%` | `0.7961x` | `-0.1885` | `-0.0520` | `0.408241` | `0.535214` | **`-0.039197` (`0.021332`)** |
| `Steroids / Withanolides / Cardenolides` | `75 / 90` vs. `758 / 1,059` | `12.05%` vs. `14.83%` | `0.8126x` | `-0.1355` | `+0.0279` | `0.656391` | `0.656391` | `+0.013531` (`0.415940`) |

### 2.2 All `19` Structural Sub-Classes With Non-Zero Contributing Plant Counts & `< 5`-Plant Exclusion Rule

Sub-classes with `min(n_nonzero_cancer, n_nonzero_control) >= 5` (`18 / 19`) appear in the signature analysis; sub-classes with `< 5` contributing plants in either group (`Taxane / Taxoid Diterpenoid`, `2 / 90` vs. `5 / 1,059`) have their ratio omitted (`—`) and carry the explicit instability caveat:

| Structural Sub-Class (`predictor_audit` taxonomy) | `nz_Cancer / 90` | `nz_Ctrl / 1,059` | Mean C vs. Ctrl | Ratio | `Cohen's d` | `MWU BH q` | `HC3 Adj beta (p)` | Notes / Safeguard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`Triterpenoid / Non-Pentacyclic`** | **`43`** | **`258`** | `3.07%` vs. `1.51%` | `2.0375x` | **`+0.3038`** | **`0.000038`** | `+0.015635 (0.0519)` | Solid signature |
| **`Alkaloid (Other N-Heterocycle)`** | **`58`** | **`402`** | `10.00%` vs. `6.04%` | `1.6559x` | **`+0.2542`** | **`0.000038`** | **`+0.044273 (0.0285)`** | Solid signature |
| `Curcuminoid / Diarylheptanoid` | `6` | `23` | `0.29%` vs. `0.08%` | `3.4671x` | `+0.2367` | `0.021406` | `+0.001979 (0.2232)` | Low-count border (`6/90`) |
| `Other Alicyclic / Miscellaneous` | `57` | `414` | `4.64%` vs. `2.96%` | `1.5700x` | `+0.2175` | `0.000874` | `+0.017006 (0.1250)` | Positive trend |
| `Acyclic Monoterpenoid / Volatile` | `49` | `365` | `4.45%` vs. `3.42%` | `1.3004x` | `+0.1710` | `0.004142` | `-0.011750 (0.0146)` | Flips under PubMed+size adj. |
| `Aliphatic Lipid / Fatty Acid / Sugar` | `81` | `746` | `18.84%` vs. `16.77%` | `1.1238x` | `+0.1120` | `0.029856` | `+0.008627 (0.6131)` | Null after adj. |
| `Sesquiterpenoid / Lactone` | `48` | `371` | `7.35%` vs. `6.34%` | `1.1586x` | `+0.0822` | `0.017032` | `-0.024836 (0.0236)` | Flips under adj. |
| `Diterpenoid (Non-Taxane)` | `42` | `277` | `2.92%` vs. `2.34%` | `1.2483x` | `+0.0635` | `0.000735` | `+0.012409 (0.0919)` | — |
| `Monoterpenoid (Cyclic)` | `47` | `373` | `5.79%` vs. `5.32%` | `1.0886x` | `+0.0452` | `0.025920` | `-0.024727 (0.0061)` | Flips under adj. |
| `Anthraquinone / Naphthoquinone` | `8` | `73` | `1.30%` vs. `1.10%` | `1.1854x` | `+0.0300` | `0.576499` | `+0.004774 (0.5215)` | Null |
| `Alkaloid / Amide (Acyclic N)` | `40` | `268` | `2.13%` vs. `1.97%` | `1.0816x` | `+0.0253` | `0.006527` | `-0.001046 (0.8998)` | Null after adj. |
| `Simple Phenolic / Aryl` | `66` | `627` | `9.14%` vs. `9.85%` | `0.9285x` | `-0.0525` | `0.384579` | `-0.022615 (0.0368)` | Lower after adj. |
| `Indole / Vinca Alkaloid` | `21` | `137` | `0.96%` vs. `1.34%` | `0.7206x` | `-0.0534` | `0.025920` | `-0.001898 (0.6331)` | Zero-inflated MWU vs. lower mean |
| `Steroid / Withanolide` | `75` | `758` | `12.05%` vs. `14.83%` | `0.8126x` | `-0.1355` | `0.733613` | `+0.013531 (0.4159)` | Null |
| `Flavonoid / Chalcone` | `63` | `607` | `8.13%` vs. `10.71%` | `0.7591x` | `-0.1452` | `0.576499` | `-0.001959 (0.8771)` | Null |
| `Lignan / Polyphenol` | `50` | `477` | `3.63%` vs. `5.62%` | `0.6447x` | `-0.1562` | `0.576499` | `-0.009795 (0.1912)` | Null |
| `Coumarin / Chromone / Xanthone` | `27` | `277` | `1.14%` vs. `2.82%` | `0.4055x` | `-0.2001` | `0.841673` | **`-0.013541 (0.000091)`** | Lower in cancer (`BH q=0.0017`) |
| `Pentacyclic Triterpenoid / Saponin` | `47` | `468` | `4.01%` vs. `6.98%` | `0.5749x` | `-0.2165` | `0.841673` | `-0.007345 (0.3539)` | Lower mean |
| *`Taxane / Taxoid Diterpenoid` (<5)* | **`2`** | `5` | `0.15%` vs. `0.007%` | *omitted* | *unstable* | `0.062610` | `+0.001276 (0.2358)` | **Driven by 2 cancer and 5 control plants; Cohen's d unstable on near-zero-variance fractions** |

- **Interpretation of Compositional Findings:** Across `68 / 90` vs. `509 / 1,059` plants, elevated total alkaloids (`+40.1%`, `BH q = 0.000385`), heterocyclic N-alkaloids (`58/90` vs. `402/1,059`, `BH q = 0.000038`, `HC3 p = 0.028527`), and non-pentacyclic triterpenoids (`43/90` vs. `258/1,059`, `BH q = 0.000038`) establish a genuine non-model-dependent compositional shift. By contrast, small-plant-count tail classes (`Taxane`, `2/90` vs. `5/1,059`) are withheld from signature claims, and degree-sensitive MWU tests on terpenoid subclasses (`Acyclic Monoterpenoid`, `Sesquiterpenoid`, `Cyclic Monoterpenoid`, `Indole/Vinca`) invert sign when library size and citations are controlled (`HC3 adj p = 0.006–0.024` negative or null `0.633`).

---

## 3. Method-Transfer Benchmark — Size-Invariant Ranking & Positive/Negative Controls (`src/puttrunet/ranking.py`, `src/puttrunet/controls.py`)

Replacing naive unweighted means (`Spearman rho = -0.451637`, `p = 6.27e-59` vs. `log1p(n_phy)`) with exact finite-population Hypergeometric mid-$P$ probit normalization (`expit(Z / 2)`, `11,704` total / `10,457` in-AD background) eliminates size correlation across `N = 1,151` Siddha plants (`Spearman rho = -0.010306`, `p = 0.7269`; composite `rho = +0.029270`, `p = 0.3211`) and across `200` synthetic `1..15`-herb mixtures (`old rho = +0.7413` -> `new rho = +0.0121`, `p = 0.8647`):

### 3.1 Positive/Negative Control Contrasts (`N` + Stratified `2,000`-Bootstrap 95% CIs)

| Contrast (`src/puttrunet/controls.py` -> `positive_negative_controls.json`) | `N_pos` vs. `N_neg` | AUROC | Bootstrap 95% CI (`B = 2,000`) | Cliff's `delta` | Mann-Whitney `p` (`>`) |
| --- | ---: | ---: | --- | ---: | ---: |
| **Expanded Clinical Tier A (`N = 5`, incl. *Colchicum luteum*) vs. Staples** | `5` vs. `11` | **`0.963636`** | `[0.836364, 1.000000]` | `+0.927273` | `0.000916` |
| **Historical Tier A (`N = 4`) vs. Negative Staples** | `4` vs. `11` | **`0.954545`** | `[0.818182, 1.000000]` | `+0.909091` | `0.002930` |
| All In-Corpus Positives (`N = 10`) vs. Negative Staples (`N = 11`) | `10` vs. `11` | `0.918182` | `[0.754545, 1.000000]` | `+0.836364` | `0.000678` |
| Clinical Tier A (`N = 5`) vs. Non-Cancer Background (`N = 753`) | `5` vs. `753` | `0.840239` | `[0.645807, 0.970027]` | `+0.680478` | `0.004345` |
| *Legacy naive mean proportion* (`N = 5` Tier A vs. `N = 11` Staples) | `5` vs. `11` | `0.763636` | `[0.418182, 1.000000]` | `+0.527273` | `0.057463` |

- ***Catharanthus roseus* (`IMPPAT3_PLTID000625`, `370` curated compounds, `24` NPACT hits):** Ranks **`#21 / 1,151` (`98.26th` percentile**, `efficacy = 0.8337`), jumping **`+731` places** from raw unweighted `#752`. *Taxus baccata* ranks `#112` (`90.36th`), *Gloriosa superba* `#26` efficacy (`#1073` composite via colchicine), and *Colchicum luteum* `#227` (`80.36th`, `7/10` predicted active).
- **Below-Median Positive Controls Explained by Section 1.1 Potency Mechanism (`positive_negative_controls.json`):**
  - ***Taxus wallichiana* (`#647 / 1,151`, `43.87th` pct, `efficacy = 0.5928`):** Passes on measured NPACT (`8 / 162 <= 10 uM`, `meas_z = +1.2549`, `meas_score_norm = 0.6519`) and COSMIC targets (`22` genes, `tgt_z = +6.4382`, `target_score_norm = 0.9615`), but fails on the predicted term (`7 / 151 = 4.64% >= 0.50` vs. `6.48%` Siddha background -> `pred_enrichment_z = -0.9110`, `pred_score_norm = 0.3881`).
  - ***Curcuma longa* (`#881 / 1,151`, `23.54th` pct, `efficacy = 0.5463`):** Passes on measured NPACT (`11 / 189 <= 10 uM`, `meas_z = +1.9564`, `meas_score_norm = 0.7268`) and COSMIC targets (`19` genes, `tgt_z = +4.4118`, `target_score_norm = 0.9008`), yet collapses on predictions (`3 / 159 = 1.89% >= 0.50` -> `pred_enrichment_z = -2.6452`, `pred_score_norm = 0.2104`).

---

## 4. Named Result — Machine Botanical Resolution Coverage in *SFI Part I* (`44.70%` Overall Recall; `55.39%` / `55.4%` Botanical-Eligible Recall; Precision UNMEASURED)

> **Upper-Bound Precision Honesty Statement (`Resolver Precision Audit Item 2.4`):** Botanical **resolution precision is UNMEASURED** pending human Siddha expert annotation (`cohens_kappa = null` on the stratified `50`-row verification sheet, `seed = 42`). Prior to remediation, automated prefix and fuzzy matching produced verified false resolutions — **`17` `Vellai*/Vellatiu* -> Cucumis sativus` collisions** (including `7` white-arsenic *Vellaip pāṣāṇam* safety-path bypasses and `1` goat milk entry), **`16` `Venkaram -> Allium cepa` borax bypasses**, and **`1` `Mafical meluku -> Rubia tinctorum` beeswax bypass** — proving empirically that rule-based heuristics generate false positives (`0` mineral/animal bypasses remain post-fix). Because **`630 / 982` (`64.15%`)** post-fix `RESOLVED` mentions still depend on `LOW_CONFIDENCE` fuzzy, prefix, morphological, orthographic, space-collapsed, OCR, or synonym routes, **all reported percentages (`44.70%` overall, `55.39%` botanical-eligible) measure coverage/RECALL against parsed SFI Part I tables and MUST NOT be read as taxonomic accuracy**.

With *SPI Part I Vols. I–II* unobtainable online (`DATA_ACQUISITION_GUIDE.md`) and synthetic fallbacks prohibited, strictly grounded Tamil-name lookup against parsed `SFI Part I` Single-Drug Tables (`Parsed_SFI_Part1_Table`) measures botanical coverage (recall) under both denominators:

| Resolution Metric & Explicit Denominator (`taxonomy_resolver.py` -> `name_resolution_coverage.json`) | Resolved / Numerator | Denominator | Recall (%) | Unique Names (%) | Scope Definition |
| --- | ---: | ---: | ---: | ---: | --- |
| **Overall Mention Coverage (Baseline Pass-1, 236 forms)** | `583` | `2,102` | `27.74%` | `25.94%` (`1,299`) | Includes minerals & animals in denominator |
| **Overall Mention Recall (Post-Part 2 `310 / 93 / 48`, Post-Fix `Vellai`/`Venkaram` Gate, 247 forms)** | **`982`** | **`2,197`** | **`44.70%`** | **`37.59%`** (`500 / 1,330`) | `RESOLVED` botanical mentions divided by all SFI ingredient mentions (`323` mineral + `101` animal included) |
| **Botanical-Eligible Recall (Excl. Correct Non-Botanicals)** | **`982`** | **`1,773`** | **`55.39%` (`55.4%`)** | **`44.40%`** (`500 / 1,126`) | Potentially botanical SFI mentions (`2,197 - 323 - 101 = 1,773`); `+ 9 AMBIGUOUS` = `55.89%` (`991 / 1,773`) |
| **SPI-Shaped Residual Gap (`no_authority_entry`)** | **`723`** | **`1,773` bot.-elig.** | **`40.78%` gap** | `566` unique names | Botanical-looking names absent from SFI Single-Drug tables directly awaiting *SPI Vols. I–II* |

### 4.1 Mutually Exclusive Non-Resolved Root-Cause Breakdown (`N = 1,215` Non-`RESOLVED` Mentions; `830` Unique Names) & Top 20 Unresolved

| Cause Category (`name_resolution_coverage.json`) | Mentions (`N`) | % of Non-`RESOLVED` | % of Botanical-Eligible (`1,773`) | % of All `2,197` Mentions | Unique Names (`N`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`no_authority_entry` (SPI-Shaped Residual Gap)** | **`723`** | `59.51%` | **`40.78%`** | `32.91%` | `566` (`68.19%`) |
| **Metal / Mineral / Salt** *(correct non-botanical classification; excluded from botanical-eligible)* | `323` | `26.58%` | *excluded* | `14.70%` | `153` (`18.43%`) |
| **Animal / Zoological / Dairy origin** *(correct non-botanical classification; excluded from botanical-eligible)* | `101` | `8.31%` | *excluded* | `4.60%` | `51` (`6.14%`) |
| **OCR-illegible / digit-contaminated / fragment token** | `59` | `4.86%` | `3.33%` | `2.69%` | `58` (`6.99%`) |
| **Ambiguous (multiple botanical candidate species)** (*Karuñcīrakam* p. 215 `Carum carvi \| Nigella sativa`) | `9` | `0.74%` | `0.51%` | `0.41%` | `2` (`0.24%`) |

Top 20 remaining non-`RESOLVED` Tamil targets: `1. Kantakam` (`29`, `mineral`), `2. Intuppu` (`19`, `no_authority_entry`), `3. Tannir` (`19`, `no_authority_entry`), `4. Tracam` (`15`, `mineral`), `5. Venkaram` (`15`, `mineral`), `6. Viram` (`14`, `mineral`), `7. Vetiyuppu` (`13`, `mineral`), `8. Iracam` (`12`, `mineral`), `9. Kottam` (`12`, `no_authority_entry`), `10. Ney` (`12`, `animal`), `11. Pacumpal` (`10`, `animal`), `12. Talakam` (`10`, `mineral`), `13. Tén` (`10`, `animal`), `14. Nellikkay` (`9`, `no_authority_entry`), `15. Kantam` (`8`, `mineral`), `16. Karuficirakam` (`8`, `ambiguous`), `17. Pacuvin pal` (`8`, `no_authority_entry`), `18. Ctrakam` (`7`, `no_authority_entry`), `19. Tlinkam` (`7`, `mineral`), `20. Pal tuttam` (`6`, `mineral`).

### 4.2 Resolution Route Distribution, `LOW_CONFIDENCE` Stratification & Safety-Gate Audit (`reports/resolver_precision_audit.json`)

| Resolution Route (`RESOLVED`, post-fix `N = 982` vs. pre-fix `N = 1,029`) | Post-Fix `N` (`%`) | Pre-Fix `N` (`%`) | Confidence Tier | Risk & Remediation Status (`resolver_precision_audit.json`) |
| --- | ---: | ---: | --- | --- |
| `exact_sfi_table` *(352 `exact_imppat_canonical`, 15 syn/fuzzy/unmapped)* | **`367`** (`37.37%`) | `361` (`35.08%`) | **`352` `HIGH_CONFIDENCE`** / `15` `LOW` | Trailing `_` noise fixed; IMPPAT syn/fuzzy flagged `LOW_CONFIDENCE` |
| `fuzzy_sequence_matcher` (`SequenceMatcher >= 0.86`, `len >= 6`) | `231` (`23.52%`) | `204` (`19.83%`) | `LOW_CONFIDENCE` | Preceded by Step 0+2 Mineral/Animal Gate (*Venkaram* 16x blocked) |
| `prefix_first_word` *(right-hand part/dosage strip only)* | `167` (`17.01%`) | `183` (`17.78%`) | `LOW_CONFIDENCE` | Unconstrained `toks[0]` eliminated; `_TAMIL_MODIFIER_PREFIXES` blocked |
| `prefix_plus_fuzzy` *(guarded part strip + fuzzy stem)* | `71` (`7.23%`) | `128` (`12.44%`) | `LOW_CONFIDENCE` | **`17` `Vellai* -> Cucumis sativus` collisions reduced to `0`** |
| `orthographic_ai_ay_ey` (`-ai / -ay / -ey` normalization) | `60` (`6.11%`) | `58` (`5.64%`) | `LOW_CONFIDENCE` | Shortest `Enney -> ennai` (`len=5`); flagged `LOW_CONFIDENCE` |
| `morphological_part_strip` *(glued suffixes / internal infixes)* | `59` (`6.01%`) | `68` (`6.61%`) | `LOW_CONFIDENCE` | *pala iracam* & *Nīraṭi muttu* homographs masked vs `Hg` |
| `space_collapsed` *(spacing drift in SFI lookup)* | `24` (`2.44%`) | `23` (`2.24%`) | `LOW_CONFIDENCE` | Shortest `Na pi -> napi` (`len=4`); flagged `LOW_CONFIDENCE` |
| `ocr_leading_bl_hl_to_el` (`len >= 4`, e.g. `Blam -> elam`) | `3` (`0.31%`) | `4` (`0.39%`) | `LOW_CONFIDENCE` | `len=2 'Bl' -> 'el'` disabled; `len >= 4` only |

- **Confidence Split & IMPPAT Hops:** Across `N = 982` post-fix `RESOLVED` mentions, **`352 / 982` (`35.85%`)** are **`HIGH_CONFIDENCE`** (`exact_sfi_table` AND `exact_imppat_canonical`, vs. `346 / 1,029 = 33.62%` pre-fix) and **`630 / 982` (`64.15%`)** are **`LOW_CONFIDENCE`** (`683 / 1,029 = 66.38%` pre-fix), with IMPPAT hops comprising `943` (`96.03%`) `exact_imppat_canonical`, `23` (`2.34%`) `imppat_synonym`, `10` (`1.02%`) `imppat_fuzzy_binomial_092`, and `6` (`0.61%`) `no_imppat_id`. Stratified expert sampling (`reports/siddha_expert_resolution_verification_50.csv`, `seed = 42`) allocates `34` `LOW_CONFIDENCE`, `8` `HIGH_CONFIDENCE`, and `8` `UNRESOLVED` rows (`cohens_kappa = null`).

---

## 5. Part B — Tissue-Matched NCI-60 Panel Specificity (`src/puttrunet/tissue_nci60.py`)

**Overall Verdict (`tissue_matched_nci60.json`):** **NULL** across `N = 40` organ-mapped Siddha plants vs. `N = 447` non-cancer controls (`primary_test`: Double-Centered Cross-Plant PubMed $\times$ Degree Stratified Permutation, `B = 100,000`, `obs = +0.161501`, `null_mean = +0.073600`, `null_sd = 0.123467`, `z = 0.7119`, **`perm_p_one_sided = 0.240328`**, `perm_p_two_sided = 0.476745`). Parsed CellMiner `DTP_NCI60_ZSCORE` (`26,573` rows $\times$ `68` cols, `351` Siddha compounds matched, `11 / 38` neoplasm terms mapped).

| Panel (`N_ctrl = 447`) | Panel Label | `N_ind` | Effect (`Ind - Ctrl` SD) | `perm_p (1s)` | **`BH perm q` [PRIMARY]** | `HC3 p (2s)` | **`BH HC3 q`** | Power | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`LE`** | **Leukemia** | `26` | `+0.557975` | `0.012960` | **`0.090720`** | `0.002658` | **`0.018603`** | `0.7180` | `TESTED` *(Disagreement)* |
| `BR` | Breast | `10` | `-0.234173` | `0.917681` | `0.917681` | `0.027715` | `0.097002` | `0.1281` | `TESTED` |
| `CO` | Colon | `7` | `-0.078516` | `0.695503` | `0.811420` | `0.423410` | `0.592774` | `0.0634` | `TESTED` |
| `LC` | Non-Small Cell Lung | `7` | `-0.182809` | `0.634744` | `0.811420` | `0.705057` | `0.795180` | `0.1222` | `TESTED` |
| `ME` | Melanoma | `3` | `+0.374322` | `0.112239` | `0.289378` | `0.298095` | `0.521667` | `0.2465` | `TESTED` |
| `CNS` | Central Nervous System | `2` | `+0.694429` | `0.124019` | `0.289378` | `0.244764` | `0.521667` | `0.2184` | `TESTED` |
| `PR` | Prostate | `2` | `-0.014827` | `0.485545` | `0.811420` | `0.795180` | `0.795180` | `0.0501` | `TESTED` |
| `OV` | Ovarian | `1` | `-0.285738` | `—` | `—` | `—` | `—` | `—` | `UNDERPOWERED_N1` |
| `RE` | Renal | `0` | `—` | `—` | `—` | `—` | `—` | `—` | `NO_INDICATED_PLANTS` |

---

## 6. Bidirectional Structural Safety Screen & Model Benchmarks (`src/puttrunet/safety.py`, `src/puttrunet/pipeline.py`)

- **Plant Safety Tiers (`N = 1,151`, `safety_structural_audit.json`):** `SAFE_CANDIDATE: 1,089`, `CAUTION_MONITOR: 55`, `HIGH_RISK_RESTRICTED: 4`, `CONTRAINDICATED: 3` (*Aristolochia indica*, *A. bracteolata*, *Asarum europaeum*). `40` plants gained SMARTS flags beyond name lexicons; `8 / 8` *Piper longum* aristolactams caught (`0.800 CAUTION_MONITOR`, expert review); *Vicia faba* single-edge IMPPAT artifact gated (`0.880 CAUTION_MONITOR`, absent in OECD 2026 & USDA).
- **Retrained Checkpoints (`nci60_benchmark_metrics.json`, `safety_benchmark_metrics.json`):** Held-out NCI-60 Test (`N = 4,827`, `53.12%` unseen Murcko scaffolds): `RF = 0.8304`, `Ensemble = 0.8267`, `HGB = 0.8108`, `PuttruGATv2 = 0.8058` (`T = 1.3121`). Inter-model spread `> 0.25`: `2,040 / 11,704` (`17.43%`) Siddha compounds. Safety AUROCs: `cyp3a4 = 0.8963`, `ames = 0.8405`, `dili = 0.9248`, `herg = 0.8158`, `tox21_sr_mmp = 0.8854`, `tox21_sr_p53 = 0.7997`.

---

## 7. *SFI Part I* Underpowered Formulation Pilot (`194` Evaluable / `53` Not Evaluable) & External Validation (`N = 5` Evaluable)

- **Formulation Pilot (`UNDERPOWERED PILOT`, `N = 194` `EVALUATED`; `N = 53` `NOT_EVALUABLE_NO_RESOLVED_PLANTS` rendered as `—` and excluded; `8` Tier-1 strict cancer leaves):** Zero tests pass (`p = 0.3477–0.7360`); `20` `+/-25%` weight perturbations give median `Spearman rho = 0.9990`; `9` ambiguous *Karuñcīrakam* edges (`rho = 0.9991`).
- **External Validation (*Balasubramani et al.*, *Bioinformation* 22(3):1582-1592, 2026; `PMID 42145347`):** Across **`N = 5`** evaluable non-critical-metal herbal formulations with numeric IC50 after excluding `NOT_EVALUABLE_NO_RESOLVED_PLANTS`: **`Spearman rho = -0.3000` (`p = 0.6238`, Fisher 95% CI `[-0.9348, +0.7919]`, bootstrap CI `[-1.0000, +1.0000]`)**, labelled **`insufficient data for inference (N=5)`** (`N = 29–30` required for `80%` power at `rho = 0.50`).

---

## 8. One-Command Reproducibility & `300-DPI` Figures (`src/puttrunet/figures.py`)

```bash
MPLCONFIGDIR=/tmp/matplotlib-puttrunet "../.venv/bin/python" -m puttrunet.cli refresh-kg-and-enrichment --require-sfi
```

1. [`reports/figures/fig1_ranking_normalization_and_controls.png`](reports/figures/fig1_ranking_normalization_and_controls.png)
2. [`reports/figures/fig2_robustness_and_primary_null.png`](reports/figures/fig2_robustness_and_primary_null.png)
3. [`reports/figures/fig3_tissue_matched_nci60_specificity.png`](reports/figures/fig3_tissue_matched_nci60_specificity.png)
4. [`reports/figures/fig4_safety_structural_vs_lexicon.png`](reports/figures/fig4_safety_structural_vs_lexicon.png)
5. [`reports/figures/fig5_model_benchmarks_and_disagreement.png`](reports/figures/fig5_model_benchmarks_and_disagreement.png)
6. [`reports/figures/fig6_sfi_resolution_coverage.png`](reports/figures/fig6_sfi_resolution_coverage.png): Route-by-confidence breakdown (`35.85%` `HIGH_CONFIDENCE` vs. `64.15%` `LOW_CONFIDENCE`, precision UNMEASURED) & Pre-Fix (`46.84%`) vs. Post-Fix (`44.70%` Overall; `55.39%` Botanical-Eligible) denominators.
7. [`reports/figures/fig7_chemotype_and_potency_sweep.png`](reports/figures/fig7_chemotype_and_potency_sweep.png)
8. [`reports/figures/fig8_chemotype_composition_comparison.png`](reports/figures/fig8_chemotype_composition_comparison.png): Predictor-free chemotype composition (cancer `N=90` vs. controls `N=1,059`) with per-class effect sizes (`Cohen's d`, `MWU BH q`), exact contributing plant counts (`n_C/90`, `n_Ctrl/1,059`), and explicit omission of `< 5`-plant sub-classes (*Taxane* `2/90, 5/1,059`).
9. [`reports/figures/fig9_supportive_care_panels.png`](reports/figures/fig9_supportive_care_panels.png): Part 1 supportive-care target panels (`MUCOSITIS`, `NEUROPATHY`, `MYELOSUPPRESSION`) vs. 1:1 size- and degree-matched clean negative control (`N = 315`, `median deg = 7`, `mean = 24.72`) and biological negative control (`N = 135`).
10. [`reports/figures/fig10_consort_compliance_coverage.png`](reports/figures/fig10_consort_compliance_coverage.png): Part 2 per-field and corpus CONSORT-Herbal Item 4 populatability (`14.63%` complete, `23.84%` partial, `61.54%` explicit `CANNOT_SUPPLY`).

---

## 9. Supportive-Care Target Mapping & Promiscuity Negative-Control Check (`Part 1` · `src/puttrunet/supportive_care.py`)

Across PuttruNet's `33,195` curated IMPPAT Siddha compound–target edges spanning `1,791` human proteins (`degree median = 3.0, mean = 18.54`), supportive-care pathway sets were pulled verbatim from live KEGG (`Last update 2026/12/25`: `hsa04064`, `hsa04668`, `hsa04657`, `hsa04010`, `hsa04750`, `hsa04640`, `hsa05200`, plus `8` non-cancer KEGG pathways) and EMBL-EBI QuickGO (`2026-07-28`: `GO:0006954`, `GO:0006979`, `GO:0001935`, `GO:0030097`, plus `4` non-cancer GO terms) and audited in `data/raw/PROVENANCE_MANIFEST.json`.

### 9.1 Part 1.5 Negative-Control Honesty Verdict: `NEGATIVE_CONTROL_NULL`

> **Part 1.5 Honesty Outcome:** **`NEGATIVE_CONTROL_NULL`** (`n_enriched_midp_cells = 0`, `n_enriched_any_cells = 0` across all `48` negative-control tests). Neither `NEG_CTRL_DEGREE_MATCHED` (`N = 315` non-supportive/non-cancer IMPPAT proteins 1:1 greedily matched on compound-degree distribution to `MUCOSITIS`: `median degree = 7.0 vs. 7.0`, **`mean = 24.72 vs. 24.72`**, `0` overlap with `OncoKB45` or `hsa05200`) nor `NEG_CTRL_NONCANCER_KEGG_GO` (`N = 135` targets from sensory/digestion/cardiac/circadian KEGG+GO sets, `0` cancer overlap) enriched in any supportive-care or oncology plant cohort.

### 9.2 Panel Definitions, Pairwise Overlaps, & SFI Indication Cohorts

| Target Panel (`supportive_care_target_mapping.json`) | Biological Source Rule (`Downloaded KEGG + QuickGO`) | `IMPPAT` Targets (`of 1,791`) | Degree `[Med, Mean]` | Overlap `OncoKB45` (`43`) | Overlap `hsa05200` (`196`) | Key Cross-Panel Overlaps |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`MUCOSITIS`** | `hsa04064 \| hsa04668 \| GO:0006954 \| GO:0006979` *(Sonis 5-phase model)* | **`315`** | `[7.0, 24.72]` | `22` | `73` | `290` w/ Neuropathy (`Jaccard 0.8382`); `77` w/ Myelo (`0.1897`) |
| **`NEUROPATHY`** | `hsa04750 \| GO:0006979 \| GO:0006954` | **`321`** | `[7.0, 24.48]` | `20` | `82` | `290` w/ Mucositis (`0.8382`); `74` w/ Myelo (`0.1783`) |
| **`MYELOSUPPRESSION`** | `hsa04640 \| GO:0030097` | **`168`** | `[6.0, 20.18]` | `14` | `41` | `77` w/ Mucositis; `74` w/ Neuropathy (`0.1783`) |
| `MUCOSITIS_EXTENDED_SENSITIVITY` | `MUCOSITIS \| hsa04657 \| hsa04010 \| GO:0001935` | `430` | `[6.0, 21.51]` | `29` | `108` | Superset of `MUCOSITIS` (`0.7326`) |
| `NEG_CTRL_DEGREE_MATCHED` | Clean non-cancer/non-inflammation IMPPAT matched 1:1 to `MUCOSITIS` degree | **`315`** | **`[7.0, 24.72]`** | **`0`** | **`0`** | `0` overlap w/ all supportive panels |
| `NEG_CTRL_NONCANCER_KEGG_GO` | Non-cancer sensory/digestion/cardiac/circadian KEGG+GO excluding supportive+cancer | `135` | `[4.0, 16.93]` | **`0`** | **`0`** | `39` overlap w/ `NEG_CTRL_DEGREE_MATCHED` (`0.0949`) |

- **Coherence of Derived SFI Supportive Cohorts (`indications_verbatim`):** `sfi_mucositis_oral_strict` matched only **`3` formulations (`9` plants; exact term `['vaippun']`) and was declared `UNDERPOWERED_N_FORMS_3` rather than tested**; testable cohorts were `sfi_mucositis_terms` (`43` forms / `83` plants, `82` targeted, `['ericcal', 'erikunmam', 'eriva', 'erivu', 'kantal', 'koppulam', 'mouth', 'oral', 'pun', 'punkal', 'ulcer', 'ulcers', 'vaippun']`), `sfi_neuropathy_terms` (`58` / `89`, `88` targeted), `sfi_neuropathy_strict_nerve` (`18` / `38`, `37` targeted), `sfi_myelosuppression_terms` (`23` / `68`, `67` targeted, `['trattak kuraivu', 'veluppu']`), `sfi_supportive_any` (`96` / `116`, `115` targeted), and `cancer_indicated_strict` (`90`, `89` targeted).

### 9.3 Primary Supportive-Care & Control Grid (`144` Tests Total: `0 / 144` Enriched)

Across all `144` cells (`4` score models [`targeted_midp_probit`, `hypergeom_midp_probit`, `targeted_hit_fraction`, `raw_hit_fraction`] $\times$ `6` panels $\times$ `6` testable cohorts), **`0 / 144` satisfy positive `perm_p_one_sided < 0.05`** (`min perm_p = 0.075219` for `MYELOSUPPRESSION` on `cancer_indicated_strict` under `targeted_hit_fraction`, `BH q_3p = 0.2257`, `BH q_full = 0.9990`), and `0 / 144` survive any BH threshold (`min BH q_3p = 0.218258`):

| Panel | Cohort (`Targeted Mid-P Probit`) | `N_ind` | Fold | `perm_p (1s)` | `BH q (3p)` | `HC3 reg p (2s)` | Power (Obs) | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MUCOSITIS` | `sfi_mucositis_terms` | `82` | `1.0026x` | `0.441776` | `0.4418` | `0.752300` | `0.0630` | Null |
| `NEUROPATHY` | `sfi_neuropathy_terms` | `88` | `1.0050x` | `0.357986` | `0.4368` | `0.948094` | `0.0505` | Null |
| `NEUROPATHY` | `sfi_neuropathy_strict_nerve` | `37` | `1.0179x` | `0.189348` | `0.2840` | `0.400749` | `0.1157` | Null |
| `MYELOSUPPRESSION` | `sfi_myelosuppression_terms` | `67` | `0.9901x` | `0.697023` | `0.6970` | `0.375267` | `0.1292` | Null |
| `MUCOSITIS` | `cancer_indicated_strict` | `89` | `1.0110x` | `0.239968` | `0.3600` | `0.518505` | `0.0969` | Null |
| `NEUROPATHY` | `cancer_indicated_strict` | `89` | `0.9987x` | `0.542985` | `0.5430` | `0.783265` | `0.0580` | Null |
| `MYELOSUPPRESSION` | `cancer_indicated_strict` | `89` | `1.0200x` | `0.127439` | `0.3600` | `0.245791` | `0.1887` | Null |
| `MUCOSITIS` | `sfi_supportive_any` | `115` | `1.0103x` | `0.218258` | `0.2183` | `0.678420` | `0.0722` | Null |
| `NEUROPATHY` | `sfi_supportive_any` | `115` | `1.0103x` | `0.191678` | `0.2183` | `0.646670` | `0.0749` | Null |
| `MYELOSUPPRESSION` | `sfi_supportive_any` | `115` | `1.0182x` | `0.110279` | `0.2183` | `0.335465` | `0.1560` | Null |
| `NEG_CTRL_DEGREE_MATCHED` | `cancer_indicated_strict` | `89` | `1.0254x` | `0.153308` | `—` | `0.266394` | `0.2326` | **Null (Control)** |
| `NEG_CTRL_DEGREE_MATCHED` | `sfi_supportive_any` | `115` | `0.9832x` | `0.777212` | `—` | `0.445365` | `0.1478` | **Null (Control)** |
| `NEG_CTRL_NONCANCER_KEGG_GO` | `cancer_indicated_strict` / `sfi_supportive_any` | `89` / `115` | `1.0061x` / `1.0016x` | `0.382296` / `0.465365` | `—` | `0.721149` / `0.915280` | `0.0662` / `0.0516` | **Null (Control)** |

---

## 10. CONSORT-Herbal Item 4 Corpus Compliance (`Part 2` · `src/puttrunet/consort.py`)

Using all `16` published Item 4 (`4A`–`4F`) criteria from *Gagnier et al.*, *Ann Intern Med* 2006 (`PMID 16520478`, verified on disk via `PMC4310614` Table 1 & `PMC6304613` Tables 4–5; publisher URL `HTTP 403` recorded in `PROVENANCE_MANIFEST.json`), `puttrunet consort-report <formulation_id>` and `#standards` audit all `247` extracted *SFI Part I* formulations (`3,952` checklist cells):

- **Headline Corpus Coverage:** **`14.63%` (`578 / 3,952`, mean `2.34 / 16` fields/formulation) completely supplied**, `23.84%` (`942 / 3,952`) partially supplied, **`38.46%` (`1,520 / 3,952`, mean `6.15 / 16`) complete or partial**, and **`61.54%` (`2,432 / 3,952`) explicit `CANNOT_SUPPLY`** with formulary-specific reasons.

| CONSORT Item | Criterion (`Gagnier et al. 2006`) | Complete (`%`) | Partial (`%`) | Complete + Partial (`%`) | Explicit `CANNOT_SUPPLY` (`%`) | Primary Cause Recorded |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `4A.1.1` | Latin binomial name | `18` (`7.29%`) | `177` (`71.66%`) | `195` (`78.95%`) | `52` (`21.05%`) | Unresolved/ambiguous botanicals or inorganic recipes |
| `4A.1.2` | Common / Tamil name | `247` (`100.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | `0` (`0.00%`) | Supplied verbatim (`PRIMARY_SOURCE_VERIFIED`) |
| `4A.2.1` | Proprietary / brand / extract name | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Pharmacopoeia monograph, not commercial batch product |
| `4A.2.2` | Manufacturer name | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Trialist must supply GMP/hospital manufacturer |
| `4A.3` | Country product license / registration | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Pharmacopoeia inclusion is not trial-product license |
| `4B.1` | Plant part(s) used | `12` (`4.86%`) | `163` (`65.99%`) | `175` (`70.85%`) | `72` (`29.15%`) | Part stated for some ingredients, omitted/non-botanical for others |
| `4B.2` | Type of product / dosage form | `247` (`100.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | `0` (`0.00%`) | Explicit classical dosage category & page |
| `4B.3` | Type & concentration of extraction solvent | `0` (`0.00%`) | `222` (`89.88%`) | `222` (`89.88%`) | `25` (`10.12%`) | Vehicle named (water/ghee/oil/milk), solvent ratio/polarity unstated |
| `4B.4` | Method of authentication of raw material | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | No botanist certificate or herbarium voucher ID in print |
| `4C.1` | Dosage regimen & duration | `54` (`21.86%`) | `136` (`55.06%`) | `190` (`76.92%`) | `57` (`23.08%`) | Dose often printed; treatment duration mostly trial-defined |
| `4C.2` | Quantified constituents per dosage unit | `0` (`0.00%`) | `244` (`98.79%`) | `244` (`98.79%`) | `3` (`1.21%`) | Ingredient raw weights given; active chemical assays absent |
| `4D.1` | Chemical fingerprint & laboratory | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Requires experimental `HPTLC`/`HPLC`/`LC-MS` & testing lab |
| `4D.2` | Purity / special testing | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Requires heavy-metal, microbial, aflatoxin, pesticide COA |
| `4D.3` | Standardization marker content | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | No marker assay percentage in *SFI Part I* print |
| `4E` | Rationale for placebo / control | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Trial-design choice, not formulary data |
| `4F` | Practitioner qualifications | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `247` (`100.00%`) | Investigator-site clinician credentials |

> **What This Tool Does and Does NOT Do (`Part 2.6`):** `puttrunet consort-report` **reports solely what the printed *SFI Part I* formulary specifies** (and `IMPPAT 3.0` chemical links where resolved), annotating every field with its exact provenance tag and printed SFI page number while explicitly marking gaps (`CANNOT_SUPPLY`). It **does NOT authenticate any physical raw material, extract, or clinical trial batch**, and **no substitute for physical herbarium voucher specimens or laboratory chemical fingerprinting (`HPTLC`/`HPLC`/`LC-MS`) is claimed**.

---

## 11. Vernacular Ambiguity Exposure (`Part 3`) & Structural Limits (`Part 4`)

- **Ambiguity Case Study & Corpus Risk (`reports/AMBIGUITY_CASE_STUDY.md`, `reports/ambiguity_case_study.json`):** Across `N = 247` formulations (`2,197` ingredient mentions), **`237 / 247` (`95.95%`)** carry `>= 1` `AMBIGUOUS` or `UNRESOLVED` mention across all origins (**`1,215 / 2,197 = 55.30%`**), and **`220 / 247` (`89.07%`)** carry `>= 1` `AMBIGUOUS` or botanical-eligible `UNRESOLVED` gap (**`791 / 2,197 = 36.00%`**, `44.61%` of `1,773` botanical-eligible mentions). Case studies document *Karuñcīrakam* (`Carum carvi | Nigella sativa`, p. `215`; `9` `AMBIGUOUS` + `6` OCR misses) and *Kuṅkiliyam* (`Shorea robusta` p. `222`, `Pistacia lentiscus` p. `220`, `7` formulations; historical `17`-mention `Vellai* -> Cucumis sativus` collision now remediated with `0` remaining bypasses; clinical context `CTRI/2025/12/098832` cited once neutrally without asserting any study error).
- **Structural Blind Spots (`LIMITATIONS.md` §8, `reports/structural_blind_spots.json`):** Two of three clinically established traditional-medicine-to-oncology classes fail by construction: (1) **`30 / 247` (`12.15%`) `As`-containing SFI formulations** are all classified `HIGH_RISK_RESTRICTED` (`11` at priority `0.0000`, max `#142 / 194` *VAN MELUKU* at `0.2164`), even though `As2O3` (*Pishuang*) achieves ~`80%` remission in APL; (2) **`0`** unparsable IMPPAT SMILES and a `6,179.37 Da` hard MW ceiling exclude `~100 kDa` macromolecular polysaccharides (*Polysaccharide-K*), alongside `222 / 247` (`89.88%`) vehicle-extracted, `65 / 247` (`26.32%`) calcined, and `651 / 2,197` (`29.63%`) non-crude ingredient lines whose reactive species lie outside monomer databases.
