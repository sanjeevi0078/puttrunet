# Siddha Vernacular Ambiguity Case Study & Corpus Exposure Audit

> **Scope & Provenance Notice:** Every count, page number, spelling variant, botanical binomial, and resolution status below is extracted strictly from PuttruNet's parsed outputs of *The Siddha Formulary of India, Part I* (`Siddha_Formulary_of_India_Part_1.pdf`, `PRIMARY_SOURCE_VERIFIED`) and computed artifacts ([`ambiguity_case_study.json`](ambiguity_case_study.json), [`edges_formulation_ingredient.parquet`](../data/processed/edges_formulation_ingredient.parquet), [`sfi_part1_single_drugs_appendix.tsv`](../data/processed/sfi_part1_single_drugs_appendix.tsv)).
>
> **Clinical Context:** Botanical identity of classical resin and seed names carries direct translational relevance: an active clinical trial registered on India's Clinical Trials Registry (`CTRI/2025/12/098832`; Shanmugapriya et al., *Front Med* 2026, National Institute of Siddha with Cancer Institute (WIA) Adyar) is investigating *Gungiliya vennai* alongside *Thiripala chooranam* for radiotherapy-induced oral mucositis. This report describes only what the printed formulary states and what the PuttruNet automated extraction pipeline produced; it makes no claim regarding the physical materials or species sourced in any clinical study.

---

## 1. *Kungiliyam* in *The Siddha Formulary of India, Part I* (`Part 3.1`)

### 1.1 Printed Single-Drug Appendix Entries
The parsed Single-Drugs of Vegetable Origin Appendix (`pp. 211–224`) records **two distinct botanical drugs** carrying *kuṅkiliyam* in their printed Tamil names:

| Sl. No. | Printed Tamil Name | Printed Botanical Name | Family / English Note in Print | Printed Page | Authority Source | Provenance |
| ---: | --- | --- | --- | ---: | --- | --- |
| `250` | `Pinaikkan kufikiliyam` (*Pūnaikkaṇ kuṅkiliyam*) | ***Pistacia lentiscus*** | Anacardiaceae · *Mastiche* · Resin | `220` | `Parsed_SFI_Part1_Table` (`450dpi --psm 6`) | `PRIMARY_SOURCE_VERIFIED` |
| `298` | `Venkunkiliyam` (*Veṇkuṅkiliyam*) | ***Shorea robusta*** | Dipterocarpaceae · *Sal resin* · Resin | `222` | `Parsed_SFI_Part1_Table` (`450dpi --psm 6`) | `PRIMARY_SOURCE_VERIFIED` |

*(No bare single-drug entry titled simply `Kuṅkiliyam`, `Vateria indica`, or `Canarium strictum` appears under those printed binomials in the `311`-row *SFI Part I* Single-Drug Plant Table.)*

### 1.2 SFI Formulations, Spelling Variants & Current Resolution Tier
Across all `247` extracted formulations, **`7` formulations** mention *kuṅkiliyam* in their title, recipe ingredients, or preparation notes (spanning **`5` extracted OCR spelling variants** on formulation ingredient lines):

| Formulation ID | Formulation Name | Dosage Form | Recipe / Notes Page | Extracted Ingredient Spelling | Current Resolution Tier | Current Mapped Species (`authority_source_page`) | Audit Finding |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `SFIVOL1_P0041_001` | `KUNKILIYA PARPAM` | `Parpam` | `41` | `Venkunkiliyam` *(also "kunkiliyam" in p. 41 note)* | `RESOLVED` | *Shorea robusta* (`p. 222`) | Matches Appendix Sl. No. `298` |
| `SFIVOL1_P0120_003` | `CUKKUT .TAILAM` | `Tailam` | `120` | `Vellai kufkiliyam` | `UNRESOLVED` *(post-fix; was RESOLVED)* | `None` *(pre-fix: Cucumis sativus)* | **Pre-fix color-prefix collision FIXED** *(see Note below)* |
| `SFIVOL1_P0124_003` | `KUNTARIKA TAILAM oye` | `Tailam` | `124` | `Pinaikkan kuakiliyam` | `RESOLVED` | *Pistacia lentiscus* (`p. 220`) | Matches Appendix Sl. No. `250` |
| `SFIVOL1_P0137_002` | `NELLIKKAI ILAKAM` | `Ilakam` | `137` | `Venkunkiliyam` | `RESOLVED` | *Shorea robusta* (`p. 222`) | Matches Appendix Sl. No. `298` |
| `SFIVOL1_P0158_002` | `KUNKILIYA VENNEY` | `Venney` | `158` | `Vellaik kuakiliyam` | `UNRESOLVED` *(post-fix; was RESOLVED)* | `None` *(pre-fix: Cucumis sativus)* | **Pre-fix color-prefix collision FIXED** *(see Note below)* |
| `SFIVOL1_P0182_004` | `OTTU-ERUVAI` | `Pura Maruntukal` | `182` | `Venkuikiliyam` | `RESOLVED` | *Shorea robusta* (`p. 222`) | Matches Appendix Sl. No. `298` |
| `SFIVOL1_P0182_005` | `PACCAI ERUVAT E` | `Pura Maruntukal` | `182` | `Venkuikiliyam` | `RESOLVED` | *Shorea robusta* (`p. 222`) | Matches Appendix Sl. No. `298` |

- **Audited Color-Prefix Collision (`Vellai* -> Cucumis sativus` — Now FIXED):** Prior to the Resolver Precision Audit fix, two *Kuṅkiliyam* formulations — **`KUNKILIYA VENNEY` (`SFIVOL1_P0158_002`, p. 158)** and **`CUKKUT .TAILAM` (`SFIVOL1_P0120_003`, p. 120)** — had *Veḷḷaik kuṅkiliyam* (`Vellaik kuakiliyam` / `Vellai kufkiliyam`) falsely resolved to *Cucumis sativus* because unconstrained first-word fallback stripped `"kuṅkiliyam"` and fuzzy-matched `"vellai"` to `"vellati"` (`0.9231`). Corpus-wide auditing caught **`17` such *Vellai\*/Vellatiu\** mentions (`7` *Vellaip pāṣāṇam* arsenic salts, `1` *Vellāṭṭup pāl* goat's milk, `3` white onions, `3` *Zaleya*, `2` white dammar resin, `1` *Calotropis procera*) plus `16` *Venkaram* (borax) -> *Allium cepa* and `1` beeswax -> *Rubia tinctorum* collisions. All of these are now **FIXED** via Step 0 Pre-Plant Mineral/Animal Gating and `_TAMIL_MODIFIER_PREFIXES` blocking (`0` remaining post-fix collisions; `Vellaik kuakiliyam` stays `UNRESOLVED`, `Vellaip pāṣāṇam` x7 resolves to `Arsenic Trioxide`, `Venkaram` x16 resolves to `Sodium Biborate / Borax`; see [`resolver_precision_audit.json`](resolver_precision_audit.json)).

---

## 2. *Karuñcīrakam* & All `AMBIGUOUS` Entries (`Part 3.2`)

Across all `310` printed Single-Drug Plant lines (`311` serials) in `sfi_part1_single_drugs_appendix.tsv` and all `2,197` ingredient edges in `edges_formulation_ingredient.parquet`, **`Karuñcīrakam` (`Sl. No. 119`, printed page `215`) is the sole `AMBIGUOUS` Tier-2 entry** (`n_distinct_ambiguous_names_in_appendix = 1`). SFI `p. 215` lists **two distinct botanical species** (`Nigella sativa | Carum carvi`), generating **`9` `AMBIGUOUS` ingredient mentions across `9` formulations** (`Karuficirakam`, `Karuficirakam a`):

| Formulation ID | Formulation Name | Dosage Form | Recipe Page | Extracted Spelling | Resolution Tier | Candidate Species Recorded | Authority Page |
| --- | --- | --- | ---: | --- | --- | --- | ---: |
| `SFIVOL1_P0079_001` | `VISAK KULAMPU (KARUNKULAMPU)` | `Kulampu` | `79` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0085_001` | `ITI VALLATI` | `Meluku` | `85` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0086_003` | `NANTI MELUKU (NANTI MAI)` | `Meluku` | `86` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0118_002` | `ARAKKUT TALLAM` | `Tailam` | `118` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0125_001` | `MANTA ENNEY (NO. 2)` | `Tailam` | `125` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0136_003` | `MAKA VALLATI ILAKAM` | `Ilakam` | `136` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0142_003` | `PARANKIP PATTAI IRACAYANAM` | `Iracayanam` | `143` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0168_002` | `ATTATIC CURANAM` | `Curanam` | `168` | `Karuficirakam a` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |
| `SFIVOL1_P0171_002` | `TALICATIC .CORANAM` | `Curanam` | `171` | `Karuficirakam` | `AMBIGUOUS` | `Carum carvi \| Nigella sativa` | `215` |

- **Additional OCR-Missed *Karuñcīrakam* Mentions (`UNRESOLVED`):** `6` further occurrences across `5` formulations dropped into `UNRESOLVED` because OCR misread `ī` (`cīrakam`) as `t`/`f`: `SFIVOL1_P0076_001` (`Karuificirakam`, p. `76`), `SFIVOL1_P0084_002` (`Karufictrakam _`, p. `84`), `SFIVOL1_P0120_001` (`Karufictrakam`, p. `120`), `SFIVOL1_P0124_001` (`Karufictrakam`, p. `124`), `SFIVOL1_P0124_004` (`Karufictrakam`, p. `124`), and `SFIVOL1_P0134_001` (`Karufictrakam`, p. `134`).

---

## 3. Corpus-Wide Reproducibility-Risk Exposure (`Part 3.3`)

| Corpus Exposure Metric (`N = 247` Formulations; `2,197` Mentions; Post-Fix) | Exposed Count / Total | Percentage | Definition & Scope |
| --- | ---: | ---: | --- |
| **Formulations with `>= 1` `AMBIGUOUS` ingredient** | `9 / 247` | `3.64%` | Formulations containing multi-species *Karuñcīrakam* (`p. 215`) |
| **Formulations with `>= 1` `AMBIGUOUS` or `UNRESOLVED` (all origins)** | **`237 / 247`** | **`95.95%`** | **Headline reproducibility exposure including `323` mineral, `101` animal, & unmapped botanical gaps** |
| **Formulations with `>= 1` `AMBIGUOUS` or botanical-eligible `UNRESOLVED`** | **`220 / 247`** | **`89.07%`** | Formulations containing at least one unresolved/ambiguous potentially botanical ingredient (excluding metals/animals) |
| **Ingredient mentions `AMBIGUOUS` or `UNRESOLVED` (all origins)** | **`1,215 / 2,197`** | **`55.30%`** | `9` `AMBIGUOUS` + `1,206` `UNRESOLVED` (`723` `no_authority_entry`, `323` `mineral`, `101` `animal`, `59` OCR-illegible) |
| **Ingredient mentions `AMBIGUOUS` or botanical-eligible `UNRESOLVED`** | **`791 / 2,197`** *(of all)* · **`791 / 1,773`** *(bot.-elig.)* | **`36.00%`** *(all)* · **`44.61%`** *(bot.-elig.)* | Non-mineral/non-animal unresolved + ambiguous herbal mentions lacking authoritative single-species assignment |
