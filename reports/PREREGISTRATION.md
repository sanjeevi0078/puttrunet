# PuttruNet — Pre-Registration & Endpoint Evolution Record (LOCKED)

> **LOCK NOTICE (Locked 2026-12-27):** This pre-registration record is append-only. All `48` multi-model robustness cells and `12` measured/coverage baselines are reported regardless of outcome. Any future change to the primary endpoint, covariate subset, or multiple-testing rule **must append a new dated amendment section at the bottom** and must never rewrite or delete earlier entries.

---

## 1. Locked Primary Endpoint & Decision Rule

| Component | Locked Specification |
| --- | --- |
| **Primary Hypothesis Cohort** | IMPPAT 3.0 Siddha medicinal plants (`N = 1,151` total; `N = 1,149` with non-null in-AD predictions and live NCBI PubMed counts; `N = 90` `cancer_indicated_strict` organ-specific/histologic neoplasm plants vs `N = 1,059` controls), evaluated on biologically curated non-culture phytochemicals (`11,704` unique compounds after removing `322` `plant cells/culture` artifact edges). |
| **Locked Primary Endpoint** | `PuttruGATv2` in-applicability-domain (`Tc >= 0.28`) plant mean predicted NCI-60 activity (`in_ad_mean_prob`) on `cancer_indicated_strict` under `live_pubmed_all` (`N = 1,149`). |
| **Primary Decision Rule** | Positive chemical signal is claimed **only if** (1) exact stratified Monte Carlo permutation one-sided `perm_p_one_sided < 0.05` (`B = 100,000` within `16` joint `4 x 4` strata of `log1p(PubMed)` $\times$ `log1p(n_phytochemicals)`), **and** (2) multivariable OLS with HC3 robust standard errors adjusting for `log1p_pubmed_total` and `log1p_n_phytochemicals` satisfies `reg_p_value_two_sided < 0.05` with positive adjusted slope (`reg_beta_cancer_adjusted > 0`), **and** (3) the signal replicates across independent fingerprint families (`RandomForest_ECFP4_2D`, `HistGradientBoosting_ECFP4_2D`) and survives size-bias audit (`above_thr_frac`) and `48`-cell Benjamini-Hochberg FDR (`q < 0.05`). |
| **Secondary Endpoint — Tissue Specificity (Part B)** | Primary overall test = **Double-Centered Cross-Plant PubMed $\times$ Degree Stratified Permutation (`B = 100,000`)** across `N = 40` organ-mapped plants vs `N = 447` non-cancer controls (`reports/tissue_matched_nci60.json`). Multiple-testing adjustment across testable NCI-60 panels (`n_indicated >= 2`, `7` panels) = **Benjamini-Hochberg permutation FDR (`bh_adjusted_perm_p < 0.05`)** (primary), with `bh_adjusted_hc3_p` reported alongside in full regardless of disagreement. |
| **Secondary Endpoint — Experimental NPACT Validation** | Pre-classified as power-limited whenever NPACT compound coverage leaves achieved two-sample power `< 0.80`; labelled **`UNDERPOWERED (achieved power 24.2%)`** rather than negative evidence of zero effect (`npact_hit_rate_among_measured`, `N = 1,080`, `power = 24.15%`). |
| **Secondary Endpoint — External *In-Vitro* Literature Correlation** | Spearman correlation between ranked formulation scores and published whole-extract IC50 (`Balasubramani et al., Bioinformation 22(3):1582-1592, 2026`, `PMID 42145347`) requires **`N >= 29`** non-critical-metal pairs for `80%` power to detect `rho = 0.50` at two-sided `alpha = 0.05`. Any overlap with `N < 29` (observed `N = 6`) is pre-designated **`insufficient data for inference`** and must report Fisher `z` 95% confidence intervals beside `rho`. |

---

## 2. Dated Endpoint Supersession Log (Preserved in Full)

1. **2026-10-17 / 2026-11-02 — Endpoint v1 (`gnn_top5_prob`, Superseded as Headline):**
   - *Initial metric:* Top-5 in-AD GNN mean probability (`top5_prob`) per plant (`PuttruGATv2`, `cancer_indicated_strict`).
   - *Observed result:* `perm_p_one_sided = 0.00007`, `reg_p_value_two_sided = 0.000237`.
   - *Dated reason for supersession:* Library-size audit exposed severe positive order-statistic inflation against phytochemical count (`Spearman rho = +0.5818` pre-curation / `+0.5816` post-curation with `log1p_n_phytochemicals`; `RandomForest top5_prob` reached `+0.5882`, and `HGB top5_prob` reached `+0.5376`). Because taking the top-5 maximum mechanically rewards larger, better-studied species regardless of rate, `gnn_top5_prob` was retired as the primary headline and retained transparently in the `48`-cell robustness grid.

2. **2026-11-09 / 2026-11-16 — Endpoint v2 (`npact_hit_fraction` / `npact_hit_rate_among_measured`, Superseded as Primary):**
   - *Initial metric:* Experimental NPACT (`<= 10 uM`) hit rate per Siddha plant (`measured_npact`). Note also that completing live NCBI PubMed covariates on 2026-11-09 shifted the broad NPACT HC3 regression from nominal `p = 0.045` to `p = 0.06939`, and that unfavorable shift was preserved without post-hoc covariate dropping.
   - *Observed strict result (curated `11,704` corpus):* `npact_hit_rate_among_measured` (`N = 1,080` plants, `87` strict cancer) gives `fold = 1.0378x`, `perm_p_one_sided = 0.165148`, `reg_p_value_two_sided = 0.229023`.
   - *Dated reason for supersession:* Compound-level coverage audit revealed that `11,061 / 11,704` (`94.51%`) curated Siddha phytochemicals have zero measured bioassay records in NPACT (`643 / 11,704` matched = `5.49%`). Formal power analysis yielded **achieved two-sample power = `24.15%`** (requiring `MDE Cohen's d = 0.3132` for `80%` power at `alpha = 0.05`). Under-covered `24.2%`-power experimental overlap cannot distinguish absence of effect from assay sparsity, so measured NPACT was moved to a clearly labelled underpowered ledger row while `#signal` defaults to the full-coverage predicted endpoint (`10,457 / 11,704` in-AD compounds).

3. **2026-11-17 — Endpoint v3 (`in_ad_mean_prob`, Promoted & Locked Primary Endpoint):**
   - *Locked primary result (`reports/robustness_analysis.json`, row 2):* `PuttruGATv2 · in_ad_mean_prob · cancer_indicated_strict · live_pubmed_all` (`N = 1,149`, `90` strict cancer vs `1,059` controls):
     - `mean_cancer = 0.183643` vs `null_mean_stratified = 0.165920` (`fold_enrichment = 1.1068x`)
     - Stratified `perm_p_one_sided = 0.00505` (**`BH q = 0.007129`**), `perm_p_two_sided = 0.00725` (**`BH q = 0.010545`**)
     - HC3 OLS `reg_beta = +0.02216`, `reg_p_value_two_sided = 0.005906` (**`BH q = 0.008100`**)
     - Independent model replication on `in_ad_mean_prob`: `RandomForest_ECFP4_2D` (`perm_p_1s = 0.01137`, `BH q = 0.014362`; `hc3_p = 0.017806`, `BH q = 0.020350`) and `HistGradientBoosting_ECFP4_2D` (`perm_p_1s = 0.00108`, `BH q = 0.002378`; `hc3_p = 0.001833`, `BH q = 0.003343`).
     - Near-zero size correlation check (`above_thr_frac`, strict): `RandomForest` (`size_rho = +0.0649`, `perm_p_1s = 0.02887`, `hc3_p = 0.038034`, `BH HC3 q = 0.041492`) and `HistGradientBoosting` (`size_rho = -0.0265`, `perm_p_1s = 0.00435`, `hc3_p = 0.001773`, `BH HC3 q = 0.003343`), confirming enrichment is not an artifact of positive `top5_prob` size inflation (`rho = +0.5816`) or negative unweighted mean dilution (`size_rho = -0.3522`).

4. **2026-12-26 / 2026-12-27 — Consolidation Amendments (BH 48-Cell FDR, Tissue-Matched Null, SFI `247 / 248`, Record Lock):**
   - Enforced `plant cells/culture` artifact removal (`322` Siddha edges, `55` culture-exclusive phytochemicals), finite-population Hypergeometric mid-$P$ plant scoring, Part B double-centered cross-plant primary null (`perm_p = 0.240328`, NULL), pre-specified external power threshold (`N >= 29`), and **Benjamini-Hochberg FDR control across all `48` model robustness cells**.

---

## 3. Commitment to Full `48`-Cell Reporting & Benjamini-Hochberg FDR Control

All `48` model grid combinations (`3` model families $\times$ `4` score definitions $\times$ `2` indication cohorts $\times$ `2` covariate subsets) are reported in `reports/robustness_analysis.json` regardless of whether a cell passes or fails (`44 / 48` pass nominal two-sided `perm` + `HC3` `< 0.05`; **`48 / 48`** pass one-sided `BH q < 0.05`; **`43 / 48`** pass both two-sided `BH perm q < 0.05` and two-sided `BH HC3 q < 0.05`; **`gnn_only_signal_warning = false`**). Failures (such as `PuttruGATv2 · rank_pct_mean · strict · live_pubmed_all`, `hc3_p = 0.067100`, `BH HC3 q = 0.068528`, and `RandomForest · top5_prob · strict`, `hc3_p = 0.053793`, `BH HC3 q = 0.056904`) are retained visibly in both this ledger and the UI.

| # | Model | Score | Indication | Covariate Subset | N (Cancer) | Fold | Perm p (1s) | BH q (Perm 1s) | Perm p (2s) | BH q (Perm 2s) | HC3 p (2s) | BH q (HC3 2s) | Size rho |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `PuttruGATv2` | `top5_prob` | `strict` | `live_pubmed_all` | 1149 (90) | 1.1256 | 0.00007 | 0.000480 | 0.00008 | 0.000617 | 0.000237 | 0.000658 | +0.5816 |
| **2** | **`PuttruGATv2` [PRIMARY]** | **`in_ad_mean_prob`** | **`strict`** | **`live_pubmed_all`** | **1149 (90)** | **1.1068** | **0.00505** | **0.007129** | **0.00725** | **0.010545** | **0.005906** | **0.008100** | **-0.3522** |
| 3 | `PuttruGATv2` | `above_thr_frac` | `strict` | `live_pubmed_all` | 1149 (90) | 1.5898 | 0.00638 | 0.008750 | 0.00650 | 0.009930 | 0.007312 | 0.009486 | +0.2093 |
| 4 | `PuttruGATv2` | `rank_pct_mean` | `strict` | `live_pubmed_all` | 1149 (90) | 1.0465 | 0.04789 | 0.048909 | 0.09728 | 0.097899 | 0.067100 | 0.068528 | -0.4253 |
| 5 | `RandomForest_ECFP4_2D` | `top5_prob` | `strict` | `live_pubmed_all` | 1149 (90) | 1.0719 | 0.02934 | 0.030616 | 0.05926 | 0.061835 | 0.053793 | 0.056904 | +0.5882 |
| 6 | `RandomForest_ECFP4_2D` | `in_ad_mean_prob` | `strict` | `live_pubmed_all` | 1149 (90) | 1.1317 | 0.01137 | 0.014362 | 0.01823 | 0.023027 | 0.017806 | 0.020350 | -0.2257 |
| 7 | `RandomForest_ECFP4_2D` | `above_thr_frac` | `strict` | `live_pubmed_all` | 1149 (90) | 1.2244 | 0.02887 | 0.030616 | 0.04678 | 0.051033 | 0.038034 | 0.041492 | +0.0649 |
| 8 | `RandomForest_ECFP4_2D` | `rank_pct_mean` | `strict` | `live_pubmed_all` | 1149 (90) | 1.0736 | 0.00815 | 0.010573 | 0.01491 | 0.019343 | 0.014074 | 0.016889 | -0.3707 |
| 9 | `HistGradientBoosting_ECFP4_2D` | `top5_prob` | `strict` | `live_pubmed_all` | 1149 (90) | 1.1310 | 0.00009 | 0.000528 | 0.00015 | 0.000800 | 0.000281 | 0.000658 | +0.5376 |
| 10 | `HistGradientBoosting_ECFP4_2D` | `in_ad_mean_prob` | `strict` | `live_pubmed_all` | 1149 (90) | 1.1723 | 0.00108 | 0.002378 | 0.00125 | 0.003208 | 0.001833 | 0.003343 | -0.3532 |
| 11 | `HistGradientBoosting_ECFP4_2D` | `above_thr_frac` | `strict` | `live_pubmed_all` | 1149 (90) | 1.3020 | 0.00435 | 0.006705 | 0.00509 | 0.008726 | 0.001773 | 0.003343 | -0.0265 |
| 12 | `HistGradientBoosting_ECFP4_2D` | `rank_pct_mean` | `strict` | `live_pubmed_all` | 1149 (90) | 1.0808 | 0.00291 | 0.004989 | 0.00583 | 0.009440 | 0.005509 | 0.008013 | -0.4645 |
| 13 | `PuttruGATv2` | `top5_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0708 | 0.00001 | 0.000120 | 0.00001 | 0.000120 | 0.000000 | 0.000000 | +0.5816 |
| 14 | `PuttruGATv2` | `in_ad_mean_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0632 | 0.00006 | 0.000480 | 0.00009 | 0.000617 | 0.000003 | 0.000024 | -0.3522 |
| 15 | `PuttruGATv2` | `above_thr_frac` | `broad` | `live_pubmed_all` | 1149 (398) | 1.3230 | 0.00032 | 0.001056 | 0.00035 | 0.001292 | 0.000053 | 0.000231 | +0.2093 |
| 16 | `PuttruGATv2` | `rank_pct_mean` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0322 | 0.00288 | 0.004989 | 0.00590 | 0.009440 | 0.000237 | 0.000658 | -0.4253 |
| 17 | `RandomForest_ECFP4_2D` | `top5_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0521 | 0.00033 | 0.001056 | 0.00066 | 0.001980 | 0.000264 | 0.000658 | +0.5882 |
| 18 | `RandomForest_ECFP4_2D` | `in_ad_mean_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0597 | 0.00474 | 0.006895 | 0.00831 | 0.011561 | 0.000874 | 0.001824 | -0.2257 |
| 19 | `RandomForest_ECFP4_2D` | `above_thr_frac` | `broad` | `live_pubmed_all` | 1149 (398) | 1.1029 | 0.01591 | 0.018626 | 0.02936 | 0.034373 | 0.003634 | 0.005627 | +0.0649 |
| 20 | `RandomForest_ECFP4_2D` | `rank_pct_mean` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0350 | 0.00221 | 0.004420 | 0.00472 | 0.008391 | 0.000247 | 0.000658 | -0.3707 |
| 21 | `HistGradientBoosting_ECFP4_2D` | `top5_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0731 | 0.00001 | 0.000120 | 0.00001 | 0.000120 | 0.000000 | 0.000000 | +0.5376 |
| 22 | `HistGradientBoosting_ECFP4_2D` | `in_ad_mean_prob` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0713 | 0.00040 | 0.001200 | 0.00072 | 0.002033 | 0.000028 | 0.000134 | -0.3532 |
| 23 | `HistGradientBoosting_ECFP4_2D` | `above_thr_frac` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0934 | 0.02053 | 0.022917 | 0.03721 | 0.041537 | 0.003338 | 0.005525 | -0.0265 |
| 24 | `HistGradientBoosting_ECFP4_2D` | `rank_pct_mean` | `broad` | `live_pubmed_all` | 1149 (398) | 1.0373 | 0.00077 | 0.001945 | 0.00155 | 0.003720 | 0.000026 | 0.000134 | -0.4645 |
| 25 | `PuttruGATv2` | `top5_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.1212 | 0.00010 | 0.000528 | 0.00014 | 0.000800 | 0.000238 | 0.000658 | +0.5827 |
| 26 | `PuttruGATv2` | `in_ad_mean_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.1165 | 0.00244 | 0.004685 | 0.00311 | 0.005971 | 0.006174 | 0.008232 | -0.3498 |
| 27 | `PuttruGATv2` | `above_thr_frac` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.6232 | 0.00424 | 0.006705 | 0.00424 | 0.007828 | 0.008770 | 0.011078 | +0.2021 |
| 28 | `PuttruGATv2` | `rank_pct_mean` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.0551 | 0.02426 | 0.026465 | 0.04837 | 0.051595 | 0.068801 | 0.068801 | -0.4154 |
| 29 | `RandomForest_ECFP4_2D` | `top5_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.0615 | 0.04919 | 0.049190 | 0.09790 | 0.097899 | 0.054533 | 0.056904 | +0.5894 |
| 30 | `RandomForest_ECFP4_2D` | `in_ad_mean_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.1425 | 0.00668 | 0.008907 | 0.00966 | 0.012880 | 0.017062 | 0.019975 | -0.2393 |
| 31 | `RandomForest_ECFP4_2D` | `above_thr_frac` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.2398 | 0.01987 | 0.022709 | 0.03096 | 0.035383 | 0.037989 | 0.041492 | +0.0648 |
| 32 | `RandomForest_ECFP4_2D` | `rank_pct_mean` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.0808 | 0.00447 | 0.006705 | 0.00843 | 0.011561 | 0.012820 | 0.015778 | -0.3804 |
| 33 | `HistGradientBoosting_ECFP4_2D` | `top5_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.1268 | 0.00011 | 0.000528 | 0.00019 | 0.000912 | 0.000288 | 0.000658 | +0.5422 |
| 34 | `HistGradientBoosting_ECFP4_2D` | `in_ad_mean_prob` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.1859 | 0.00043 | 0.001214 | 0.00051 | 0.001749 | 0.001923 | 0.003343 | -0.3590 |
| 35 | `HistGradientBoosting_ECFP4_2D` | `above_thr_frac` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.3212 | 0.00256 | 0.004726 | 0.00283 | 0.005660 | 0.001950 | 0.003343 | -0.0322 |
| 36 | `HistGradientBoosting_ECFP4_2D` | `rank_pct_mean` | `strict` | `live_pubmed_gt0` | 1075 (90) | 1.0905 | 0.00119 | 0.002483 | 0.00217 | 0.004735 | 0.005455 | 0.008013 | -0.4625 |
| 37 | `PuttruGATv2` | `top5_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0707 | 0.00001 | 0.000120 | 0.00001 | 0.000120 | 0.000000 | 0.000000 | +0.5827 |
| 38 | `PuttruGATv2` | `in_ad_mean_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0683 | 0.00003 | 0.000288 | 0.00003 | 0.000288 | 0.000002 | 0.000019 | -0.3498 |
| 39 | `PuttruGATv2` | `above_thr_frac` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.3231 | 0.00019 | 0.000760 | 0.00021 | 0.000916 | 0.000084 | 0.000336 | +0.2021 |
| 40 | `PuttruGATv2` | `rank_pct_mean` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0367 | 0.00085 | 0.002040 | 0.00176 | 0.004023 | 0.000150 | 0.000554 | -0.4154 |
| 41 | `RandomForest_ECFP4_2D` | `top5_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0487 | 0.00069 | 0.001840 | 0.00127 | 0.003208 | 0.000386 | 0.000842 | +0.5894 |
| 42 | `RandomForest_ECFP4_2D` | `in_ad_mean_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0617 | 0.00368 | 0.006091 | 0.00662 | 0.009930 | 0.001087 | 0.002174 | -0.2393 |
| 43 | `RandomForest_ECFP4_2D` | `above_thr_frac` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.1048 | 0.01503 | 0.018492 | 0.02725 | 0.033538 | 0.005683 | 0.008023 | +0.0648 |
| 44 | `RandomForest_ECFP4_2D` | `rank_pct_mean` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0380 | 0.00109 | 0.002378 | 0.00243 | 0.005071 | 0.000245 | 0.000658 | -0.3804 |
| 45 | `HistGradientBoosting_ECFP4_2D` | `top5_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0721 | 0.00001 | 0.000120 | 0.00001 | 0.000120 | 0.000000 | 0.000000 | +0.5422 |
| 46 | `HistGradientBoosting_ECFP4_2D` | `in_ad_mean_prob` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0762 | 0.00019 | 0.000760 | 0.00026 | 0.001040 | 0.000024 | 0.000134 | -0.3590 |
| 47 | `HistGradientBoosting_ECFP4_2D` | `above_thr_frac` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0986 | 0.01541 | 0.018492 | 0.02797 | 0.033564 | 0.003539 | 0.005627 | -0.0322 |
| 48 | `HistGradientBoosting_ECFP4_2D` | `rank_pct_mean` | `broad` | `live_pubmed_gt0` | 1075 (390) | 1.0411 | 0.00030 | 0.001056 | 0.00055 | 0.001760 | 0.000022 | 0.000134 | -0.4625 |

---

## 4. Append-Only Amendment Log

* **Status:** **LOCKED (`2026-12-27`)**. No amendments appended after lock date. Future changes must be added below as dated sections (`### Amendment YYYY-MM-DD`) leaving Sections 1–3 intact.

### Amendment 2026-12-27 — Predictor Sensitivity & Compound-Class Calibration Scope (`Part 1` & `Part 3`)

1. **Pre-Registered Primary Endpoint Unchanged (`PuttruGATv2` `in_ad_mean_prob`, `cancer_indicated_strict`):** The mathematical definition and decision rule in Sections 1–2 remain locked without modification.
2. **Interpretive Scope Boundary Following Known-Active Audit (`reports/predictor_sensitivity_audit.json`):** Quantitative recall against experimentally measured NPACT actives across all `18,314` IMPPAT compounds is **`37.28%` (`85 / 228`, 95% Wilson CI `[31.26%, 43.72%]`)** at `<= 1 uM` and **`24.55%` (`96 / 391`, CI `[20.55%, 29.05%]`)** at `<= 10 uM` (`30.99%` and `20.88%` in curated Siddha, `N = 11,704`) at the fixed `0.50` cutoff, with stark scaffold heterogeneity (`Indole / Vinca Alkaloids = 66.67%` and `Steroids / Withanolides = 57.63%`, versus `0 / 45 = 0.0%` for `Flavonoids` and `0 / 23 = 0.0%` for `Sesquiterpenoids` at `<= 10 uM` despite `> 99%` in-AD similarity; and `DPD-train Activity = 0` for *Curcumin* yielding `ens = 0.4213` at `Tc = 1.0`). Consequently:
   - Statistically significant enrichment on `in_ad_mean_prob` (`fold = 1.1068x, perm_p = 0.005050, HC3 p = 0.005906`) **must be interpreted as elevated NCI-60 cytotoxic probability concentrated in scaffolds aligned with DPD-Cancer positives**, rather than uniform detection of all anticancer phytochemical classes (specifically not flavonoids, sesquiterpenoids, simple phenolics, or curcuminoids).
3. **Formulation Evaluation Discipline (`Part 3.1`):** Formulations lacking resolved botanical links (`evaluation_status = "NOT_EVALUABLE_NO_RESOLVED_PLANTS"`) render `—` (`NaN`/`None` in Parquet/API; `—` in UI/CSV/TSV) and are strictly excluded from formulation rankings, cohort means, weight-sensitivity Spearman checks, and *Bioinformation* external correlations.

### Amendment 2026-12-27b — Chemotype-Stratified Endpoint Stability & Operating Threshold Retention (`Final Analysis Pass`)

1. **Operating Decision Thresholds Retained Unchanged (`0.50` Ensemble; MCC Cutoffs `0.54` / `0.46` / `0.39`):** Potency-band and threshold-sweep analysis (`reports/predictor_sensitivity_audit.json`, NPACT quantitative `N = 627` and all-matched `N = 816`) shows ensemble recall at `>= 0.50` drops monotonically with potency (`54.08%` [`<= 0.1 uM`] -> `24.62%` [`0.1–1 uM`] -> `6.75%` [`1–10 uM`] -> `1.73%` [`10–100 uM`]), with `Average Precision = 0.6709` (`<= 1 uM`) and `0.8003` (`<= 10 uM`) on `N = 627` (`0.6054` / `0.7142` on `N = 816`). Achieving **`>= 80%` recall on `<= 1 uM` actives** (`80.26% = 183 / 228`; `0.05`-grid step `0.10` at `87.28%`, vs `0.15` at `78.95%`) requires lowering the ensemble threshold to **`0.1481`** (empirical Siddha subset threshold `0.1294`), where precision falls to **`39.19%` (`N = 627`) / `33.52%` (`N = 816`)** and **`5,709 / 11,704` (`48.78%`)** of all Siddha phytochemicals would be classified active. **Pre-registered decision:** DO NOT lower the operating threshold (`>= 0.50` / validation-MCC cutoffs remain locked) to prevent mass false-positive inflation across plant mean/threshold aggregation.
2. **Chemotype-Stratified Sensitivity Check (`reports/chemotype_stratified_analysis.json`):** Controlling the primary `N = 1,149` HC3 regression for `alkaloid_frac` + `flavonoid_frac` preserves a statistically significant `cancer_indicated` slope (`beta: +0.022161 -> +0.020496, p = 0.008634`), and adding `steroid_frac` attenuates `beta` by `26.2%` (`beta = +0.016352, p = 0.022997`). Within discrete `>= 0.25` chemotype strata (`B = 100,000`), **`0 / 4` strata pass BH `q < 0.05` on `PuttruGATv2`**, with nominal enrichment concentrated in `alkaloid-rich` (`1.2563x, perm_p = 0.021880, BH q = 0.087520`; `RF 1.5131x BH q = 0.00492`; `HGB 1.4643x BH q = 0.00360`) and absent/inverted in `flavonoid-rich` (`0.9249x, perm_p = 0.815622`), confirming that primary model-based plant enrichment reflects detectable cytotoxic chemotypes (`alkaloids`/`mixed`) rather than pan-phytochemical visibility.

### Amendment 2026-12-27c — Pre-Specified Secondary Compositional Analysis Labelling (Promote Compositional Result)

1. **Formal Provenance & Hypothesis Label:** The predictor-free plant chemotype composition comparison (`N = 90` strict cancer plants vs `N = 1,059` non-cancer controls, `reports/chemotype_stratified_analysis.json`, promoted to Section 2 of `RESULTS.md`) is formally recorded as a **"pre-specified secondary analysis (specified 2026-12-27, before computation; not part of the original pre-registration)"**.
2. **Primary Endpoint Preserved Unchanged:** Promoting the compositional comparison in `RESULTS.md` does **not** alter, replace, or supersede the locked pre-registered primary endpoint (`PuttruGATv2 in_ad_mean_prob`, `cancer_indicated_strict`, `live_pubmed_all`, `N = 1,149`) in Sections 1–3.
3. **Minimum Contributing-Plant Guard (`n_nonzero >= 5` per group):** Every compositional sub-class reports its exact non-zero contributing plant count in both groups (`n_nonzero_cancer` / `90`, `n_nonzero_control` / `1,059`). Any sub-class with `< 5` contributing plants in either group (`Taxane / Taxoid Diterpenoid`, `2 / 90` vs `5 / 1,059`) has its relative ratio suppressed (`null`) and carries the explicit caveat `"driven by 2 cancer and 5 control plants; Cohen's d unstable on near-zero-variance fractions"`, never claimed as a corpus signature.
