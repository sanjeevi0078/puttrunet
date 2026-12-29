"""
Siddha Formulary of India (SFI Part I/II) OCR Digitisation, Page-Anchored Schema Extraction,
SPI Index Parsing, and Expert Verification + Cohen's Kappa Module (Part 5).
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageOps
from pypdf import PdfReader
from sklearn.metrics import cohen_kappa_score

from puttrunet.config import SIDDHA_CANCER_TIER1_TERMS, SIDDHA_CANCER_TIER2_TERMS
from puttrunet.schemas import (
    CancerIndicationTier,
    FormulationMethodTags,
    Provenance,
    SFIFormulationExtract,
    SFIIngredientExtract,
)


class MissingPrimarySourceError(FileNotFoundError):
    """Raised whenever required primary SFI/SPI books are absent on disk (Hard Rule R1)."""


class MissingOCREngineError(RuntimeError):
    """Raised when Tamil-capable OCR engine (`tesseract` + `tam` traineddata) is unavailable."""


SFI_DOSAGE_CATEGORIES: tuple[str, ...] = (
    "Chooranam", "Curanam", "Kudineer", "Mezhugu", "Chendooram", "Chenduram",
    "Parpam", "Chunnam", "Pathangam", "Karpam", "Nei", "Thailam", "Legiyam",
    "Ilagam", "Rasayanam", "Mathirai", "Kuligai", "Urundai", "Vadagam",
    "Manapagu", "Theeneer", "Vennai", "Kalimbu", "Podi",
    "சூரணம்", "குடிநீர்", "மெழுகு", "செந்தூரம்", "பற்பம்",
    "நெய்", "தைலம்", "லேகியம்", "மாத்திரை", "குளிகை",
)

# Printed vehicle / extraction medium patterns (descriptive metadata only, Part 5.4)
_VEHICLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:\b(?:cow['’]?s?\s+ghee|ghee|pasu\s+nei|nei)\b|நெய்)", "ghee"),
    (r"(?:\b(?:gingelly\s+oil|sesame\s+oil|castor\s+oil|coconut\s+oil|nallenai|thailam)\b|தைலம்|நல்லெண்ணெய்)", "oil"),
    (r"(?:\b(?:cow['’]?s?\s+milk|goat\s+milk|milk|paal)\b|பால்)", "milk"),
    (r"(?:\b(?:honey|then|thaen)\b|தேன்)", "honey"),
    (r"(?:\b(?:buttermilk|moru)\b|மோர்)", "buttermilk"),
    (r"(?:\b(?:hot\s+water|warm\s+water|decoction|kudineer|water|neer)\b|தண்ணீர்|குடிநீர்)", "water_decoction"),
    (r"(?:\b(?:lime\s+juice|lemon\s+juice|ginger\s+juice|leaf\s+juice|saaru)\b|சாறு)", "plant_juice"),
    (r"(?:\b(?:palm\s+jaggery|jaggery|sugar|panankarkandu|vellam)\b|வெல்லம்)", "sugar_jaggery"),
)

# Printed thermal / calcination process cues (descriptive metadata only, Part 5.4)
_HEAT_TRUE_PATTERNS: tuple[str, ...] = (
    r"\b(?:boil|decoct|simmer|reduce\s+to|heat|warm\s+gently|calcine|incinerat|pudam|pudan|sublim|"
    r"roast|fry|melt|distil|steam|erikka|kothikka|kaacha|vathakka|pudamid|eric|burn)[a-z]*\b",
    r"(?:புடம்|கொதிக்க|காய்ச்ச|வறுக்க|எரிக்க|உருக்க|வதக்க|சுட)",
)
_HEAT_FALSE_PATTERNS: tuple[str, ...] = (
    r"\b(?:without\s+heat|no\s+heat|cold\s+infusion|soak\s+in\s+cold|sieve\s+through\s+cloth|"
    r"sun[\s\-]?dr(?:y|ied)|shade[\s\-]?dr(?:y|ied)|grind\s+raw|triturate\s+cold|"
    r"powder(?:ed)?\s+and\s+sieve)\b",
    r"(?:சூடின்றி|நிழலில்\s*உலர்த்தி|நன்றாக\s*அரைத்து|இடித்து\s*சலிக்க)",
)

METHOD_LIMITATION_NOTE: str = (
    "Preparation method tags (dosage form, base/vehicle, and whether heat/calcination is involved) "
    "are stored strictly as descriptive metadata extracted from printed text (Part 5.4). They do NOT "
    "modify efficacy, safety, or priority scores even though aqueous vs. lipid extraction, heavy-metal "
    "calcination, and heating strongly alter constituent recovery and degradation in Siddha pharmacy."
)


def classify_indication_text(indications_text: str) -> tuple[CancerIndicationTier, list[str]]:
    """
    Deterministically classify verbatim indication text against Tier-1 (strict neoplastic:
    Puttru, Vippuruthi, Kazhalai, Carcinoma) and Tier-2 (broader proliferative masses:
    Pilavai, Silandhi, Arbuda, Granthi, Gulma).
    """
    if not indications_text:
        return CancerIndicationTier.NON_CANCER, []
    low = indications_text.lower()
    _suffix_ok = {"purru", "putru", "puttru", "vippuruti", "vippuruthi", "kalalai", "pilavai", "cilanti"}

    def _hit(term: str) -> bool:
        if term in _suffix_ok:
            return bool(re.search(rf"(?:\b|[a-z\-]+){re.escape(term)}", low))
        return bool(re.search(rf"\b{re.escape(term)}", low))

    t1_hits = [term for term in SIDDHA_CANCER_TIER1_TERMS if _hit(term)]
    t2_hits = [term for term in SIDDHA_CANCER_TIER2_TERMS if _hit(term)]

    if t1_hits:
        return CancerIndicationTier.TIER1_STRICT, sorted(set(t1_hits + t2_hits))
    if t2_hits:
        return CancerIndicationTier.TIER2_BROAD, sorted(set(t2_hits))
    return CancerIndicationTier.NON_CANCER, []


def check_ocr_backend(ocr_lang: str = "tam+eng") -> dict[str, Any]:
    """Verify native Tesseract binary and all requested traineddata languages (including `tam`) are available."""
    tess_bin = shutil.which("tesseract") or next(
        (p for p in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract") if Path(p).exists()),
        None,
    )
    if not tess_bin:
        raise MissingOCREngineError(
            "Missing native OCR binary `tesseract`. Install Tesseract with Tamil language data "
            "(e.g., on macOS: `sudo xcodebuild -license accept && brew install tesseract tesseract-lang`; "
            "on Linux: `apt-get install tesseract-ocr tesseract-ocr-tam`)."
        )
    pytesseract.pytesseract.tesseract_cmd = tess_bin
    langs = set(pytesseract.get_languages(config=""))
    needed = [l.strip() for l in ocr_lang.split("+") if l.strip()]
    missing_langs = [l for l in needed if l not in langs]
    if missing_langs:
        raise MissingOCREngineError(
            f"Tesseract at '{tess_bin}' is missing required language model(s): {missing_langs} "
            f"(available: {sorted(langs)}). Install `tesseract-lang` so Tamil (`tam`) OCR is available."
        )
    return {"tesseract_bin": tess_bin, "available_languages": sorted(langs), "requested_lang": ocr_lang}


def _preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Convert scan image to crisp grayscale + Otsu thresholded bitmap for Tamil/English Tesseract."""
    gray = ImageOps.grayscale(image)
    arr = np.asarray(gray, dtype=np.uint8)
    _, thresh = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresh)


def ocr_image_tamil_eng(
    image_or_path: Image.Image | Path,
    ocr_lang: str = "tam+eng",
    psm: int = 6,
) -> str:
    """Run Tamil + English Tesseract OCR on a single image or image path."""
    check_ocr_backend(ocr_lang=ocr_lang)
    img = Image.open(image_or_path) if isinstance(image_or_path, (str, Path)) else image_or_path
    proc = _preprocess_image_for_ocr(img)
    txt = pytesseract.image_to_string(proc, lang=ocr_lang, config=f"--oem 3 --psm {psm}")
    return re.sub(r"[\u200b-\u200f\ufeff]", "", txt)


def _resolve_poppler_path() -> str | None:
    """Locate poppler binaries (`pdftoppm`) even when launched from stripped GUI PATHs."""
    pdftoppm = shutil.which("pdftoppm") or next(
        (p for p in ("/opt/homebrew/bin/pdftoppm", "/usr/local/bin/pdftoppm", "/usr/bin/pdftoppm") if Path(p).exists()),
        None,
    )
    return str(Path(pdftoppm).parent) if pdftoppm else None


def extract_pdf_pages_with_ocr(
    pdf_path: Path,
    dpi: int = 300,
    ocr_lang: str = "tam+eng",
    force_ocr: bool = False,
    min_native_chars: int = 80,
) -> list[tuple[int, str, str]]:
    """
    Extract 1-indexed `(page_no, text, method)` tuples from an SFI or SPI PDF volume.
    Pages with sparse or scanned content automatically invoke Tamil+English OCR (`tam+eng`) via `pdftoppm` + Tesseract.
    """
    if not pdf_path.exists():
        raise MissingPrimarySourceError(
            f"Missing primary source PDF file: '{pdf_path}'. Drop the official PDF into '{pdf_path.parent}'."
        )

    reader = PdfReader(str(pdf_path))
    if len(reader.pages) == 0:
        raise MissingPrimarySourceError(f"Primary PDF '{pdf_path}' has 0 pages.")

    results: list[tuple[int, str, str]] = []
    ocr_verified = False
    poppler_dir = _resolve_poppler_path()

    for page_no, page in enumerate(reader.pages, start=1):
        native_txt = (page.extract_text() or "").strip()
        if not force_ocr and len(native_txt) >= min_native_chars:
            results.append((page_no, native_txt, "pdf_text"))
            continue

        if not ocr_verified:
            check_ocr_backend(ocr_lang=ocr_lang)
            ocr_verified = True

        images = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            first_page=page_no,
            last_page=page_no,
            fmt="png",
            poppler_path=poppler_dir,
        )
        if not images:
            results.append((page_no, native_txt, "tesseract_tam_eng"))
            continue
        ocr_txt = ocr_image_tamil_eng(images[0], ocr_lang=ocr_lang)
        method = "tesseract_tam_eng" if not native_txt else "hybrid_pdf_ocr"
        merged_txt = ocr_txt.strip() if len(ocr_txt.strip()) >= len(native_txt) else native_txt
        results.append((page_no, merged_txt, method))

    return results


def extract_pdf_pages_text(pdf_path: Path, ocr_lang: str = "tam+eng", force_ocr: bool = False) -> list[tuple[int, str]]:
    """Backward-compatible wrapper returning `(page_no, text)` pairs."""
    return [(p, t) for p, t, _ in extract_pdf_pages_with_ocr(pdf_path, ocr_lang=ocr_lang, force_ocr=force_ocr)]


def _extract_method_tags_from_lines(
    dosage_cat: str,
    header_page: int,
    block_lines: list[tuple[int, str]],
) -> FormulationMethodTags:
    """
    Extract descriptive preparation method metadata strictly from printed monograph text (Part 5.4).
    Each populated attribute carries the exact page number of the printed line where it appeared.
    """
    base_vehicle: str | None = None
    base_page: int | None = None
    heat_involved: bool | None = None
    heat_evidence: str | None = None
    heat_page: int | None = None

    body_lines = block_lines[1:] if len(block_lines) > 1 else block_lines
    search_order = body_lines + ([block_lines[0]] if len(block_lines) > 1 else [])

    for pno, line in search_order:
        low = line.lower()
        if base_vehicle is None:
            for pat, label in _VEHICLE_PATTERNS:
                if re.search(pat, low):
                    base_vehicle = label
                    base_page = pno
                    break
        if heat_involved is None:
            for pat in _HEAT_TRUE_PATTERNS:
                if re.search(pat, low):
                    heat_involved = True
                    heat_evidence = line.strip()[:120]
                    heat_page = pno
                    break
        if base_vehicle is not None and heat_involved is not None:
            break

    if heat_involved is None:
        for pno, line in body_lines:
            low = line.lower()
            for pat in _HEAT_FALSE_PATTERNS:
                if re.search(pat, low):
                    heat_involved = False
                    heat_evidence = line.strip()[:120]
                    heat_page = pno
                    break
            if heat_involved is not None:
                break

    field_pages: dict[str, int] = {"dosage_form": header_page}
    if base_vehicle is not None and base_page is not None:
        field_pages["base_vehicle"] = base_page
    if heat_involved is not None and heat_page is not None:
        field_pages["heat_involved"] = heat_page
        if heat_evidence is not None:
            field_pages["heat_evidence_verbatim"] = heat_page

    return FormulationMethodTags(
        dosage_form=dosage_cat,
        base_vehicle=base_vehicle,
        heat_involved=heat_involved,
        heat_evidence_verbatim=heat_evidence,
        source_page=header_page,
        field_pages=field_pages,
    )


def _parse_ingredient_line(line: str, page_no: int) -> SFIIngredientExtract | None:
    """
    Parse a single numbered or delimited SFI ingredient line into a page-anchored `SFIIngredientExtract`.
    Supports:
      `1. Kadukkai (Terminalia chebula) - Fr. - 10 g`
      `1. கொடிவேலி / Kodiveli | Rt. | 1 palam`
      `2) Milagu  Sd.  20 g`
    """
    cleaned = line.strip()
    if not cleaned:
        return None

    m_num = re.match(r"^\s*(?:[\d௧-௯]+[\.\)]\s+)(.+)$", cleaned)
    if not m_num:
        return None
    body = m_num.group(1).strip()

    # Pipe-delimited or hyphen-delimited table row vs space-delimited row
    part_raw: str | None = None
    qty_raw: str | None = None
    name_chunk: str = body

    if "|" in body:
        cols = [c.strip() for c in body.split("|") if c.strip()]
        name_chunk = cols[0]
        if len(cols) >= 3:
            part_raw = cols[1]
            qty_raw = cols[2]
        elif len(cols) == 2:
            if re.search(r"\d|q\.?s\.?|part|palam|gram|ml", cols[1], re.IGNORECASE):
                qty_raw = cols[1]
            else:
                part_raw = cols[1]
    else:
        m_row = re.match(
            r"^(.+?)\s+(?:[-–—]\s+)?([A-Za-z\.]{1,12}|வேர்|இலை|பட்டை|காய்|பூ|பழம்|விதை|கிழங்கு|சமூலம்)?\s*(?:[-–—]\s+)?(\d+[\d\s/\.\-\w]*|Q\.?S\.?)$",
            body,
            re.IGNORECASE,
        )
        if m_row:
            name_chunk = m_row.group(1).strip(" -–—")
            part_raw = m_row.group(2).strip() if m_row.group(2) else None
            qty_raw = m_row.group(3).strip() if m_row.group(3) else None
        else:
            return None

    # Extract optional parenthetical botanical binomial AS PRINTED (stored for audit, never used to short-circuit resolution)
    botanical_printed: str | None = None
    m_bot = re.search(r"\(([A-Z][a-z]{2,}\s+[a-z]{2,}(?:\s+[a-z\.]+)?)\)", name_chunk)
    if m_bot:
        botanical_printed = m_bot.group(1).strip()
        name_chunk = (name_chunk[: m_bot.start()] + name_chunk[m_bot.end() :]).strip(" -/,")

    # Separate Tamil script and transliteration if slash-separated on one line
    tamil_script: str | None = None
    tamil_name_verbatim = name_chunk.strip()
    if "/" in tamil_name_verbatim:
        halves = [h.strip() for h in tamil_name_verbatim.split("/", 1)]
        if any("\u0b80" <= ch <= "\u0bff" for ch in halves[0]) and not any("\u0b80" <= ch <= "\u0bff" for ch in halves[1]):
            tamil_script = halves[0]
            tamil_name_verbatim = halves[1] or halves[0]
        elif any("\u0b80" <= ch <= "\u0bff" for ch in halves[1]):
            tamil_script = halves[1]
            tamil_name_verbatim = halves[0] or halves[1]
    elif any("\u0b80" <= ch <= "\u0bff" for ch in tamil_name_verbatim):
        tamil_script = tamil_name_verbatim

    if len(tamil_name_verbatim) < 2:
        return None

    field_pages: dict[str, int] = {"tamil_name_verbatim": page_no}
    if tamil_script:
        field_pages["tamil_script_verbatim"] = page_no
    if botanical_printed:
        field_pages["botanical_name_printed"] = page_no
    if part_raw:
        field_pages["part_used_verbatim"] = page_no
    if qty_raw:
        field_pages["quantity_verbatim"] = page_no

    return SFIIngredientExtract(
        tamil_name_verbatim=tamil_name_verbatim,
        tamil_script_verbatim=tamil_script,
        botanical_name_printed=botanical_printed,
        part_used_verbatim=part_raw or None,
        quantity_verbatim=qty_raw or None,
        suddhi_purified_mentioned=("suddhi" in body.lower() or "purified" in body.lower()),
        source_page=page_no,
        field_pages=field_pages,
    )


def parse_sfi_text_blocks(
    pages: list[tuple[int, str]] | list[tuple[int, str, str]],
    part_num: int = 1,
    source_file: str = "Siddha_Formulary_of_India.pdf",
) -> list[SFIFormulationExtract]:
    """
    Structural line-by-line page-anchored parser for SFI monographs (digital PDF or Tamil+English OCR).
    Every extracted formulation and every field stores its exact source page number.
    """
    cat_regex = "|".join(re.escape(c) for c in SFI_DOSAGE_CATEGORIES)
    header_pat = re.compile(
        rf"^\s*(?:(\d{{1,3}})[\.\)]\s+)?([^\n]+?(?:{cat_regex}))\s*$",
        re.IGNORECASE,
    )

    lines_with_page: list[tuple[int, str]] = []
    methods_seen: set[str] = set()
    for item in pages:
        page_no = int(item[0])
        txt = str(item[1])
        method = str(item[2]) if len(item) >= 3 else "pdf_text"
        if txt.strip():
            methods_seen.add(method)
            for raw_line in txt.splitlines():
                if raw_line.strip():
                    lines_with_page.append((page_no, raw_line))

    if not lines_with_page:
        return []

    if len(methods_seen) > 1:
        extraction_method: Any = "hybrid_pdf_ocr"
    elif "tesseract_tam_eng" in methods_seen:
        extraction_method = "tesseract_tam_eng"
    elif "surya_ocr" in methods_seen:
        extraction_method = "surya_ocr"
    else:
        extraction_method = "pdf_text"

    header_indices: list[tuple[int, str, str]] = []
    for li, (pno, line) in enumerate(lines_with_page):
        st_line = line.strip()
        m = header_pat.match(st_line)
        if m:
            # Skip unnumbered Tamil-script subtitle immediately below a transliterated header on the same page
            if (
                header_indices
                and m.group(1) is None
                and (li - header_indices[-1][0]) == 1
                and lines_with_page[header_indices[-1][0]][0] == pno
                and any("\u0b80" <= ch <= "\u0bff" for ch in st_line)
                and not any("\u0b80" <= ch <= "\u0bff" for ch in header_indices[-1][1])
            ):
                continue
            fname = m.group(2).strip()
            dosage_cat = next((c for c in SFI_DOSAGE_CATEGORIES if c.lower() in fname.lower()), "Formulation")
            header_indices.append((li, fname, dosage_cat))

    extracted: list[SFIFormulationExtract] = []
    seq = 0

    for h_pos, (start_li, fname, dosage_cat) in enumerate(header_indices):
        end_li = header_indices[h_pos + 1][0] if h_pos + 1 < len(header_indices) else len(lines_with_page)
        block_lines = lines_with_page[start_li:end_li]
        header_page = block_lines[0][0]

        tamil_script_title: str | None = None
        tamil_script_page: int | None = None
        classical_ref: str | None = None
        classical_ref_page: int | None = None
        ind_lines: list[tuple[int, str]] = []
        adj_lines: list[tuple[int, str]] = []
        ing_candidates: list[SFIIngredientExtract] = []

        mode = "header_or_ing"
        for offset, (pno, raw_line) in enumerate(block_lines[1:], start=1):
            st = raw_line.strip()
            if not st:
                continue

            if offset <= 2 and tamil_script_title is None and any("\u0b80" <= ch <= "\u0bff" for ch in st):
                if not re.match(r"^\d+[\.\)]\s", st) and ":" not in st:
                    tamil_script_title = st
                    tamil_script_page = pno
                    continue

            m_ref = re.match(r"^(?:Ref(?:erence)?|Classical\s+Source)\s*[:\-]\s*(.+)$", st, re.IGNORECASE)
            if m_ref:
                classical_ref = m_ref.group(1).strip()
                classical_ref_page = pno
                continue

            m_ind = re.match(
                r"^(?:Important\s+therapeutic\s+uses|Therapeutic\s+uses|Indications|தீரும்\s*நோய்கள்)\s*[:\-]\s*(.*)$",
                st,
                re.IGNORECASE,
            )
            if m_ind:
                mode = "indication"
                if m_ind.group(1).strip():
                    ind_lines.append((pno, m_ind.group(1).strip()))
                continue

            m_adj = re.match(r"^(?:Dosage(?:\s+and\s+Adjuvant)?|Anupanam|Adjuvant|அளவும்\s*துணைமருந்தும்)\s*[:\-]\s*(.*)$", st, re.IGNORECASE)
            if m_adj:
                mode = "adjuvant"
                if m_adj.group(1).strip():
                    adj_lines.append((pno, m_adj.group(1).strip()))
                continue

            if re.match(r"^(?:Method\s+of\s+Preparation|Preparation|Process|செய்முறை)\s*[:\-]", st, re.IGNORECASE):
                mode = "preparation"
                continue

            if mode == "indication":
                ind_lines.append((pno, st))
                continue
            if mode == "adjuvant":
                adj_lines.append((pno, st))
                continue
            if mode == "header_or_ing":
                parsed_ing = _parse_ingredient_line(st, pno)
                if parsed_ing is not None:
                    ing_candidates.append(parsed_ing)

        if not ing_candidates or not ind_lines:
            continue

        seq += 1
        indications_text = re.sub(r"\s+", " ", " ".join(txt for _, txt in ind_lines)).strip()
        ind_page = ind_lines[0][0]
        dosage_adj_text = re.sub(r"\s+", " ", " ".join(txt for _, txt in adj_lines)).strip() if adj_lines else None
        dosage_adj_page = adj_lines[0][0] if adj_lines else None

        method_tags = _extract_method_tags_from_lines(dosage_cat, header_page, block_lines)
        tier, matched_terms = classify_indication_text(indications_text)

        form_field_pages: dict[str, int] = {
            "formulation_name_tamil_translit": header_page,
            "dosage_category": header_page,
            "indications_verbatim": ind_page,
            "method_tags": method_tags.source_page,
        }
        if tamil_script_title and tamil_script_page:
            form_field_pages["formulation_name_tamil_script"] = tamil_script_page
        if classical_ref and classical_ref_page:
            form_field_pages["classical_source_text"] = classical_ref_page
        if dosage_adj_text and dosage_adj_page:
            form_field_pages["dosage_and_adjuvant"] = dosage_adj_page

        extracted.append(
            SFIFormulationExtract(
                sfi_id=f"SFIVOL{part_num}_P{header_page:04d}_{seq:03d}",
                formulation_name_tamil_translit=fname,
                formulation_name_tamil_script=tamil_script_title,
                dosage_category=dosage_cat,
                classical_source_text=classical_ref,
                indications_verbatim=indications_text,
                dosage_and_adjuvant=dosage_adj_text,
                method_tags=method_tags,
                ingredients=ing_candidates,
                indication_tier=tier,
                matched_indication_terms=matched_terms,
                source_file=source_file,
                source_page=header_page,
                extraction_method=extraction_method,
                field_pages=form_field_pages,
                provenance=Provenance.PRIMARY_SOURCE_VERIFIED,
            )
        )

    return extracted


def load_validated_sfi_jsonl(jsonl_path: Path) -> list[SFIFormulationExtract]:
    """Load and strictly schema-validate page-anchored primary SFI formulations from JSONL."""
    if not jsonl_path.exists():
        raise MissingPrimarySourceError(f"Missing validated SFI JSONL file: '{jsonl_path}'.")
    records: list[SFIFormulationExtract] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            tier, terms = classify_indication_text(payload.get("indications_verbatim", ""))
            payload["indication_tier"] = tier
            payload["matched_indication_terms"] = terms
            records.append(SFIFormulationExtract.model_validate(payload))
    return records


def ingest_sfi_directory(
    sfi_dir: Path,
    part_num: int = 1,
    ocr_lang: str = "tam+eng",
    force_ocr: bool = False,
) -> list[SFIFormulationExtract]:
    """
    Ingest all real Siddha Formulary of India PDFs or verified JSONLs in `sfi_dir`.
    HARD-FAILS (`MissingPrimarySourceError`) whenever `sfi_dir` is absent or empty.
    Never falls back to synthetic or LLM-generated records.
    """
    if not sfi_dir.exists():
        raise MissingPrimarySourceError(
            f"Missing primary source directory '{sfi_dir}'. Place official Siddha Formulary of India "
            f"PDF volumes (e.g., '{sfi_dir}/Siddha_Formulary_of_India_Part_1.pdf') in this directory. "
            "PuttruNet never substitutes remembered or synthetic formulations."
        )

    jsonl_files = sorted(p for p in sfi_dir.glob("*.jsonl") if not p.name.startswith("."))
    pdf_files = sorted(p for p in sfi_dir.glob("*.pdf") if not p.name.startswith("."))
    img_suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    image_files = sorted(
        p for p in sfi_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in img_suffixes
    )
    if not jsonl_files and not pdf_files and not image_files:
        raise MissingPrimarySourceError(
            f"Missing primary source document: '{sfi_dir}' is empty (0 PDF, page image, or verified JSONL files found; "
            f"expected e.g. '{sfi_dir}/Siddha_Formulary_of_India_Part_1.pdf'). "
            "PuttruNet hard-fails rather than falling back to unverified content."
        )

    all_extracts: list[SFIFormulationExtract] = []
    for jpath in jsonl_files:
        all_extracts.extend(load_validated_sfi_jsonl(jpath))
    for pdf_path in pdf_files:
        from puttrunet.sfi_part1_parser import ingest_sfi_part1_book, is_sfi_1992_multipage_pdf

        if is_sfi_1992_multipage_pdf(pdf_path):
            all_extracts.extend(ingest_sfi_part1_book(pdf_path, part_num=part_num, force_ocr=force_ocr))
        else:
            pages = extract_pdf_pages_with_ocr(pdf_path, ocr_lang=ocr_lang, force_ocr=force_ocr)
            all_extracts.extend(parse_sfi_text_blocks(pages, part_num=part_num, source_file=pdf_path.name))
    if image_files:
        check_ocr_backend(ocr_lang=ocr_lang)
        img_pages: list[tuple[int, str, str]] = [
            (page_idx, ocr_image_tamil_eng(img_p, ocr_lang=ocr_lang), "tesseract_tam_eng")
            for page_idx, img_p in enumerate(image_files, start=1)
        ]
        all_extracts.extend(
            parse_sfi_text_blocks(
                img_pages,
                part_num=part_num,
                source_file=f"{sfi_dir.name}_page_images",
            )
        )

    if not all_extracts:
        raise MissingPrimarySourceError(
            f"Primary SFI files {[p.name for p in jsonl_files + pdf_files + image_files]} in '{sfi_dir}' yielded 0 "
            "schema-valid page-anchored formulations. Inspect OCR quality or monograph headers."
        )
    return all_extracts


@dataclass
class ExpertVerificationResult:
    status: str
    expert_verification_performed: bool
    n_sampled: int
    n_reviewed: int
    cohens_kappa: float | None
    percent_agreement: float | None
    disagreement_count: int
    sheet_path: str


def export_resolution_expert_verification_sheet(
    df_form_ing: pd.DataFrame,
    out_csv_path: Path,
    n_sample: int = 50,
    seed: int = 42,
) -> int:
    """
    Generate the N=50 fixed-seed expert verification worksheet (`Part 5.3` / Precision Audit `2.3`)
    stratified across resolution routes and over-sampling LOW_CONFIDENCE routes so returned
    Cohen's kappa measures precision where automated matching is most at risk.
    """
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "sample_index", "sampling_stratum", "formulation_id", "source_page", "tamil_name_query",
        "resolution_tier", "resolution_route", "imppat_match_route", "resolution_confidence_tier",
        "resolved_scientific_name", "candidate_species",
        "standardised_part", "authority_source", "authority_file",
        "predicted_review_bucket", "expert_agreed_label",
        "expert_corrected_scientific_name", "expert_reviewer_id", "expert_notes",
    ]
    if df_form_ing.empty:
        pd.DataFrame(columns=cols).to_csv(out_csv_path, index=False)
        return 0

    work = df_form_ing.reset_index(drop=True).copy()
    k = min(n_sample, len(work))
    rng = np.random.default_rng(seed)

    has_route_cols = (
        "resolution_confidence_tier" in work.columns
        and "resolution_route" in work.columns
        and len(set(work["resolution_confidence_tier"].astype(str))) > 1
    )
    if has_route_cols:
        # Stratified N=50 design over-sampling LOW_CONFIDENCE routes so precision is stressed where error risk lives:
        # Target allocation (scaled down proportionally if corpus < 50 or a stratum is smaller):
        #   - HIGH_CONFIDENCE exact printed matches: 8
        #   - AMBIGUOUS (Tier 2 multi-species): up to 3
        #   - LOW_CONFIDENCE fuzzy / prefix / morphological / ortho / bl_hl / IMPPAT-hop: 31 (allocated proportionally across sub-routes with >=1 floor per present sub-route)
        #   - UNRESOLVED (botanical gap + mineral/animal spot-check): 8
        strata_picked: list[tuple[int, str]] = []
        used_idx: set[int] = set()

        def _pick_from(mask_ser: pd.Series, quota: int, stratum_label: str) -> None:
            pool = [int(i) for i in work.index[mask_ser] if int(i) not in used_idx]
            if not pool or quota <= 0:
                return
            take = min(quota, len(pool))
            chosen = rng.choice(np.array(pool, dtype=int), size=take, replace=False)
            for c_i in chosen.tolist():
                used_idx.add(int(c_i))
                strata_picked.append((int(c_i), stratum_label))

        is_ambig = work["resolution_tier"].astype(str) == "AMBIGUOUS"
        is_high = (work["resolution_tier"].astype(str) == "RESOLVED") & (
            work["resolution_confidence_tier"].astype(str) == "HIGH_CONFIDENCE"
        )
        is_low = (work["resolution_tier"].astype(str) == "RESOLVED") & (
            work["resolution_confidence_tier"].astype(str) == "LOW_CONFIDENCE"
        )
        is_unres_nb = (work["resolution_tier"].astype(str) == "UNRESOLVED") & (
            work["origin_category"].astype(str).isin(["metal_or_mineral", "animal"])
        )
        is_unres_bot = (work["resolution_tier"].astype(str) == "UNRESOLVED") & (~is_unres_nb)

        # Allocate LOW_CONFIDENCE budget (~31 of 50 = 62%) evenly + proportionally across every sub-route present
        low_budget = min(int(round(0.62 * k)), int(is_low.sum()))
        low_routes = sorted(work.loc[is_low, "resolution_route"].astype(str).unique().tolist())
        if low_routes and low_budget > 0:
            per_route_base = max(1, low_budget // len(low_routes))
            for lr in low_routes:
                _pick_from(is_low & (work["resolution_route"].astype(str) == lr), min(per_route_base, low_budget - sum(1 for _, sl in strata_picked if sl.startswith("LOW_"))), f"LOW_{lr}")
            # Top up any remaining low_budget proportionally from fuzzy & morphological routes
            rem_low = low_budget - sum(1 for _, sl in strata_picked if sl.startswith("LOW_"))
            if rem_low > 0:
                _pick_from(is_low, rem_low, "LOW_oversample_pool")

        _pick_from(is_ambig, min(3, max(1, k // 15)), "AMBIGUOUS_multi_species")
        _pick_from(is_high, min(8, max(2, round(0.16 * k))), "HIGH_CONFIDENCE_exact")
        _pick_from(is_unres_nb, min(4, max(1, round(0.08 * k))), "UNRESOLVED_mineral_animal_check")
        _pick_from(is_unres_bot, max(0, k - len(strata_picked)), "UNRESOLVED_botanical_gap")
        # Final fallback fill if any stratum was sparse
        if len(strata_picked) < k:
            _pick_from(pd.Series(True, index=work.index), k - len(strata_picked), "RESIDUAL_fill")

        strata_picked.sort(key=lambda x: x[0])
        idx_pick = np.array([x[0] for x in strata_picked[:k]], dtype=int)
        stratum_labels = [x[1] for x in strata_picked[:k]]
    else:
        idx_pick = np.sort(rng.choice(len(work), size=k, replace=False))
        stratum_labels = [f"UNIFORM_{t}" for t in work.iloc[idx_pick]["resolution_tier"].astype(str)]

    sampled = work.iloc[idx_pick].copy()

    sheet = pd.DataFrame(
        {
            "sample_index": np.arange(1, k + 1),
            "sampling_stratum": stratum_labels,
            "formulation_id": sampled["formulation_id"].tolist(),
            "source_page": sampled["source_page"].fillna("").tolist() if "source_page" in sampled.columns else [""] * k,
            "tamil_name_query": sampled["tamil_name_query"].tolist(),
            "resolution_tier": sampled["resolution_tier"].tolist(),
            "resolution_route": sampled["resolution_route"].fillna("").tolist() if "resolution_route" in sampled.columns else [""] * k,
            "imppat_match_route": sampled["imppat_match_route"].fillna("").tolist() if "imppat_match_route" in sampled.columns else [""] * k,
            "resolution_confidence_tier": sampled["resolution_confidence_tier"].fillna("").tolist() if "resolution_confidence_tier" in sampled.columns else [""] * k,
            "resolved_scientific_name": sampled["resolved_scientific_name"].fillna("").tolist() if "resolved_scientific_name" in sampled.columns else [""] * k,
            "candidate_species": sampled["candidate_species"].fillna("").tolist() if "candidate_species" in sampled.columns else [""] * k,
            "standardised_part": sampled["standardised_part"].fillna("").tolist() if "standardised_part" in sampled.columns else [""] * k,
            "authority_source": sampled["authority_source"].fillna("").tolist() if "authority_source" in sampled.columns else [""] * k,
            "authority_file": sampled["authority_file"].fillna("").tolist() if "authority_file" in sampled.columns else [""] * k,
            "predicted_review_bucket": [
                "MATCHED" if str(t) in {"RESOLVED", "AMBIGUOUS"} else "UNRESOLVED"
                for t in sampled["resolution_tier"]
            ],
            "expert_agreed_label": "",
            "expert_corrected_scientific_name": "",
            "expert_reviewer_id": "",
            "expert_notes": "",
        }
    )
    sheet.to_csv(out_csv_path, index=False)
    return k


def compute_expert_verification_kappa(sheet_csv_path: Path) -> dict[str, Any]:
    """
    Compute real Cohen's kappa (`sklearn.metrics.cohen_kappa_score`) on a completed practitioner sheet.
    Until human expert labels exist on disk, returns `"expert verification: not yet performed"`.
    """
    if not sheet_csv_path.exists():
        return {
            "status": "expert verification: not yet performed",
            "expert_verification_performed": False,
            "n_sampled": 0,
            "n_reviewed": 0,
            "cohens_kappa": None,
            "percent_agreement": None,
            "disagreement_count": 0,
            "sheet_path": sheet_csv_path.name,
        }

    df = pd.read_csv(sheet_csv_path, dtype=str).fillna("")
    if df.empty or "expert_agreed_label" not in df.columns:
        return {
            "status": "expert verification: not yet performed",
            "expert_verification_performed": False,
            "n_sampled": int(len(df)),
            "n_reviewed": 0,
            "cohens_kappa": None,
            "percent_agreement": None,
            "disagreement_count": 0,
            "sheet_path": sheet_csv_path.name,
        }

    reviewed = df[df["expert_agreed_label"].str.strip() != ""].copy()
    if len(reviewed) == 0:
        return {
            "status": "expert verification: not yet performed",
            "expert_verification_performed": False,
            "n_sampled": int(len(df)),
            "n_reviewed": 0,
            "cohens_kappa": None,
            "percent_agreement": None,
            "disagreement_count": 0,
            "sheet_path": sheet_csv_path.name,
        }

    # Normalize practitioner judgements to binary {"MATCHED", "UNRESOLVED"} / exact match vs predicted bucket
    # Accepted practitioner tokens:
    #   "agree" / "matched" / "correct" / "yes" -> agrees with pipeline predicted bucket
    #   "disagree" / "incorrect" / "no" / "wrong" -> disagrees with pipeline predicted bucket
    #   or explicit label "MATCHED" / "UNRESOLVED"
    y_pred = reviewed["predicted_review_bucket"].str.strip().str.upper().tolist()
    y_exp: list[str] = []
    for pred_lbl, raw_exp in zip(y_pred, reviewed["expert_agreed_label"].str.strip().str.upper()):
        if raw_exp in {"AGREE", "CORRECT", "YES", "1"}:
            y_exp.append(pred_lbl)
        elif raw_exp in {"DISAGREE", "INCORRECT", "NO", "WRONG", "0"}:
            y_exp.append("UNRESOLVED" if pred_lbl == "MATCHED" else "MATCHED")
        else:
            y_exp.append(raw_exp)

    agree_count = sum(1 for a, b in zip(y_pred, y_exp) if a == b)
    pct_agree = round(agree_count / len(y_pred), 4)
    kappa = (
        round(float(cohen_kappa_score(y_pred, y_exp)), 4)
        if len(set(y_pred) | set(y_exp)) >= 2
        else 1.0
    )

    return {
        "status": "COMPLETED",
        "expert_verification_performed": True,
        "n_sampled": int(len(df)),
        "n_reviewed": int(len(reviewed)),
        "cohens_kappa": kappa,
        "percent_agreement": pct_agree,
        "disagreement_count": int(len(y_pred) - agree_count),
        "sheet_path": sheet_csv_path.name,
    }


def export_expert_verification_sheet(
    formulations: list[SFIFormulationExtract],
    expert_csv_path: Path,
) -> int:
    """
    Generate the Siddha Expert Cancer-Indication Verification Sheet (`expert_csv_path`)
    for primary-source extracted SFI formulations.
    """
    expert_csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sfi_id": f.sfi_id,
            "formulation_name": f.formulation_name_tamil_translit,
            "dosage_category": f.dosage_category,
            "source_file": f.source_file,
            "source_page": f.source_page,
            "ingredient_count": len(f.ingredients),
            "ingredients_summary": "; ".join(i.tamil_name_verbatim for i in f.ingredients),
            "indications_verbatim": f.indications_verbatim,
            "auto_indication_tier": f.indication_tier.value,
            "matched_terms": "|".join(f.matched_indication_terms),
            "method_base_vehicle": f.method_tags.base_vehicle or "",
            "method_heat_involved": "" if f.method_tags.heat_involved is None else str(f.method_tags.heat_involved),
            "provenance": f.provenance.value,
        }
        for f in formulations
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return 0

    expert_df = df.sort_values(
        by=["auto_indication_tier", "sfi_id"],
        ascending=[True, True],
    ).copy()
    expert_df["siddha_expert_cancer_label"] = ""
    expert_df["siddha_expert_comments"] = ""
    expert_df.to_csv(expert_csv_path, index=False)
    return len(expert_df)


_BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[a-z-]{3,}(?:\s+(?:var\.|subsp\.)\s+[a-z-]{2,})?)\b")
_SPI_FIELD_BINOMIAL_RE = re.compile(
    r"^(?:Botanical\s*(?:Name|Source|Identity)|Latin\s*Name|Biological\s*Source)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_SPI_TAMIL_FIELD_RE = re.compile(
    r"^(?:Tamil(?:\s*Name)?|Tam\.?|Vernacular(?:\s*Names?)?)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)


def parse_spi_text_blocks(pages: list[tuple[int, str]], source_file: str) -> list[dict[str, Any]]:
    """
    Parse Siddha Pharmacopoeia of India (SPI) monograph/index text blocks into
    page-anchored `PRIMARY_SOURCE_VERIFIED` records consumable by `SiddhaTaxonomyResolver`.
    Every emitted record has `source_file` and `source_page >= 1`.
    """
    if not source_file or not source_file.strip():
        raise ValueError("source_file is required for SPI extraction.")

    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()

    def _emit(tamil_candidates: list[str], sci: str, page_no: int) -> None:
        if page_no < 1:
            return
        sci_clean = " ".join(sci.strip().split())
        # Reject common false-positive capitalized Latin section headings
        first_word = sci_clean.split()[0].lower() if sci_clean else ""
        if first_word in {"table", "part", "volume", "siddha", "appendix", "chapter", "page", "index", "note", "figure"}:
            return
        cleaned_names: list[str] = []
        tamil_scripts: list[str] = []
        for raw_n in tamil_candidates:
            part = re.sub(r"\([^)]*\)", "", raw_n).strip(" \t-:;.,•*")
            if not part or len(part) < 2:
                continue
            if re.search(r"[\u0B80-\u0BFF]", part):
                tamil_scripts.append(part)
            cleaned_names.append(part)
        if not cleaned_names:
            return
        primary = cleaned_names[0]
        script = tamil_scripts[0] if tamil_scripts else ""
        aliases = "|".join(cleaned_names[1:])
        dedup = (primary.lower(), sci_clean.lower(), page_no)
        if dedup in seen_keys:
            return
        seen_keys.add(dedup)
        entries.append(
            {
                "tamil_name": primary,
                "tamil_script": script,
                "tamil_aliases": aliases,
                "scientific_name": sci_clean,
                "source_file": source_file,
                "source_page": int(page_no),
                "provenance": Provenance.PRIMARY_SOURCE_VERIFIED.value,
            }
        )

    for page_no, raw_text in pages:
        if page_no < 1:
            raise ValueError(f"Invalid SPI source_page={page_no}; must be >= 1.")
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        current_tamil: list[str] = []
        current_sci: str | None = None

        for idx, line in enumerate(lines):
            # 1. Explicit monograph field labels
            m_tam = _SPI_TAMIL_FIELD_RE.match(line)
            if m_tam:
                raw_vals = re.split(r"[,;/|]", m_tam.group(1))
                current_tamil.extend(v.strip() for v in raw_vals if v.strip())
                if current_sci and current_tamil:
                    _emit(current_tamil, current_sci, page_no)
                continue

            m_bot = _SPI_FIELD_BINOMIAL_RE.match(line)
            if m_bot:
                mb = _BINOMIAL_RE.search(m_bot.group(1))
                if mb:
                    current_sci = mb.group(1)
                    if not current_tamil and idx > 0:
                        prev = lines[idx - 1]
                        if not _BINOMIAL_RE.search(prev) and len(prev) <= 80:
                            current_tamil = [prev]
                    if current_tamil:
                        _emit(current_tamil, current_sci, page_no)
                        current_tamil = []
                        current_sci = None
                continue

            # 2. Inline index / glossary patterns: "Kadukkai - Terminalia chebula" or "கடுக்காய் (Terminalia chebula)"
            m_paren = re.match(r"^(.{2,70}?)\s*\(([A-Z][a-z]{2,}\s+[a-z-]{3,}(?:\s+(?:var\.|subsp\.)\s+[a-z-]{2,})?)\)", line)
            if m_paren:
                names = [v.strip() for v in re.split(r"[,;/|]", m_paren.group(1)) if v.strip()]
                _emit(names, m_paren.group(2), page_no)
                continue

            m_dash = re.match(r"^(.{2,70}?)\s*(?:—|–|-|:|\t|\|)\s*([A-Z][a-z]{2,}\s+[a-z-]{3,}(?:\s+(?:var\.|subsp\.)\s+[a-z-]{2,})?)\b", line)
            if m_dash:
                names = [v.strip() for v in re.split(r"[,;/|]", m_dash.group(1)) if v.strip()]
                _emit(names, m_dash.group(2), page_no)
                continue

            # 3. Reset monograph heading state on all-caps / numeric header
            if len(line) <= 60 and not _BINOMIAL_RE.search(line) and (line.isupper() or re.search(r"[\u0B80-\u0BFF]", line)):
                current_tamil = [line]
                current_sci = None

    return entries


def ingest_spi_pdfs(
    spi_dir: Path,
    ocr_lang: str = "tam+eng",
    force_ocr: bool = False,
    write_parsed_tsv: bool = True,
    require_pdfs: bool = False,
) -> list[dict[str, Any]]:
    """
    Parse all on-disk Siddha Pharmacopoeia of India (SPI) PDFs in `spi_dir`.
    Writes `spi_parsed_monographs.tsv` with explicit `source_file`, `source_page`,
    and `provenance=PRIMARY_SOURCE_VERIFIED` if PDFs are present.
    """
    if not spi_dir.exists():
        if require_pdfs:
            raise MissingPrimarySourceError(
                f"SPI directory does not exist: {spi_dir}. Place SPI Volume PDFs under {spi_dir}."
            )
        return []

    pdf_files = sorted(spi_dir.glob("*.pdf"))
    if not pdf_files:
        if require_pdfs:
            raise MissingPrimarySourceError(
                f"No SPI PDF files found in {spi_dir}. Place SPI Volume PDFs in {spi_dir} before running SPI extraction."
            )
        return []

    all_entries: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        pages = extract_pdf_pages_text(pdf_path, ocr_lang=ocr_lang, force_ocr=force_ocr)
        all_entries.extend(parse_spi_text_blocks(pages, source_file=pdf_path.name))

    if write_parsed_tsv and all_entries:
        out_tsv = spi_dir / "spi_parsed_monographs.tsv"
        pd.DataFrame(all_entries)[
            ["tamil_name", "tamil_script", "tamil_aliases", "scientific_name", "source_file", "source_page", "provenance"]
        ].to_csv(out_tsv, sep="\t", index=False)

    return all_entries

