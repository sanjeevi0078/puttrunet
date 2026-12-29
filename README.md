<img src="https://raw.githubusercontent.com/sanjeevi0078/puttrunet/main/docs/assets/hero.svg" width="100%" alt="3,952 questions. This medicine book fully answers 578. Sixteen bars, one per checklist item: 578 answers complete, 942 partial, 2,432 missing.">

# PuttruNet

**Turns a 1992 book of Siddha medicine recipes into data that can be checked, and says what is missing.**

[![Tests](https://github.com/sanjeevi0078/puttrunet/actions/workflows/tests.yml/badge.svg)](https://github.com/sanjeevi0078/puttrunet/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-7a2e20)](pyproject.toml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-7a2e20)](LICENSE)

> **Research software, not medical advice.** Nothing here recommends a treatment, a supplement or a preparation.

## 3,952 questions

Siddha is a traditional medicine of Tamil Nadu. To test one of its recipes in a modern trial, you first have to say exactly what is in it: which plant, which part, how it was extracted, who made it. The CONSORT-Herbal checklist lists 16 such details.

PuttruNet read 247 of the 248 recipes in *The Siddha Formulary of India, Part I* and asked all 16 questions of each one:

| 247 recipes × 16 checklist items | Answers | Share |
|---|---:|---:|
| Fully answered by the book | **578** | 14.63% |
| Partly answered | 942 | 23.84% |
| Not in the book at all | **2,432** | 61.54% |

The book was never written for clinical trials, so this isn't a criticism of it. It is a list of what a researcher still has to find out before a trial can be repeated.

## The AI made up 20 recipes

Early on, a language model wrote 20 recipes from memory. They looked real. A test that checks where every record came from caught them.

They now sit in [`data/unverified/`](data/unverified/llm_reconstructed_formulations.jsonl) as evidence, marked `UNVERIFIED_LLM` and kept out of every result. The same rule holds for plant names: if the book doesn't settle which plant a Tamil name means, PuttruNet leaves it unresolved and never lets a language model guess. That leaves **55%** of plant mentions matched (982 of 1,773).

## Do the cancer plants look different?

A little, on a computer. No lab result here confirms it.

| Question | Answer |
|---|---|
| **PRIMARY ANALYSIS:** do models predict more cell-killing chemistry in the 90 plants recorded for cancer than in 1,059 others? | Yes, slightly: 1.107×, p = 0.005 |
| Do those plants contain more alkaloids? | Yes: 13.09% of compounds against 9.34% |
| Do real lab measurements agree? | Can't tell. Too few compounds have been tested (24% statistical power) |
| Do plants used for one organ's cancer act on that organ's cells? | No sign of it: 0 of 7 panels |
| Can whole recipes be ranked? | No. That part is an **UNDERPOWERED PILOT** of 194 recipes |

The models also miss most weaker compounds, including curcumin from turmeric. Full numbers are in [RESULTS.md](RESULTS.md).

## How it works

```mermaid
flowchart LR
    B["1992 formulary<br/>(scanned PDF)"] --> O["OCR and<br/>table checks"]
    O --> N["Match Tamil names<br/>to plants, or say<br/>unresolved"]
    N --> C["16-item<br/>checklist"]
    N --> K["Plant compounds<br/>(IMPPAT 3.0)"]
    K --> S["Safety flags"]
    K --> M["Cell-killing<br/>predictions"]
    M --> T["Permutation tests<br/>and controls"]
```

The safety screen flags 30 of the 247 recipes for arsenic.

## Run it

```bash
git clone https://github.com/sanjeevi0078/puttrunet && cd puttrunet
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m puttrunet.cli status
python -m puttrunet.cli consort-report SFIVOL1_P0158_002 --format text   # one recipe against the checklist
pytest tests/test_puttrunet.py
```

The formulary PDF and the chemistry databases aren't stored here, because they belong to their publishers. On a fresh clone, 6 tests run and 17 skip, each naming the file it needs. To get the data, rebuild everything (`extract-sfi`, `run-all`) and open the web workspace, follow [DATA_ACQUISITION_GUIDE.md](DATA_ACQUISITION_GUIDE.md) and the [full summary](docs/FULL_SUMMARY.md#how-to-run-verified-against-a-clean-clone).

## What PuttruNet Is NOT

- **Not a way to find drugs.** The ranked plant list shows a method. It isn't a shortlist for the lab or the clinic.
- **Not checked by a Siddha expert.** The accuracy of the plant matching is unmeasured (`expert verification: not yet performed`). 64% of matches rely on low-confidence rules.
- **Not able to identify a real sample.** That needs a herbarium specimen and lab chemistry.
- **Not complete.** *The Siddha Pharmacopoeia of India* wasn't available digitally, so 723 plant mentions have no authority to check against.

Every limit is in [LIMITATIONS.md](LIMITATIONS.md).

## More

[Methods](METHODS.md) · [Results](RESULTS.md) · [Analysis plan](reports/PREREGISTRATION.md) · [One Tamil name, several plants](reports/AMBIGUITY_CASE_STUDY.md) · [Data statement](DATA_STATEMENT.md) · [Full technical summary](docs/FULL_SUMMARY.md)

**Main sources:** the Formulary (Government of India, 1992) · CONSORT-Herbal checklist, Gagnier et al. 2006 (PMID 16520478) · IMPPAT 3.0 · NPACT · DPD-Cancer (arXiv:2603.26114) · Balasubramani et al. 2026 (PMID 42145347)

```
Sanjeevi Uthchav S and PuttruNet contributors. PuttruNet. 2026.
https://github.com/sanjeevi0078/puttrunet
```

Final-year team project, B.Tech AI and Data Science, PSNA College of Engineering and Technology. Code under the MIT licence; the data keeps its owners' terms.
