"""Part 2 (Golden Path Reframe): CONSORT-Herbal Item 4 Compliance Generator.

Parses verified CONSORT-Herbal Item 4 sub-items (4A-4F, Gagnier et al., Ann Intern Med
2006;144(5):364-367, PMID 16520478) strictly from downloaded open-access XML files on disk
(`data/raw/standards/pmc_gagnier_efetch.xml`, PMC4310614 Table 1) and audits what SFI Part I
formularies can and CANNOT supply per formulation and across all 247 formulations.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from puttrunet.config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from puttrunet.schemas import Provenance
from puttrunet.sfi_part1_parser import parse_sfi_part1_formulations

STANDARDS_DIR = RAW_DIR / "standards"
PMC_CONSORT_XML = STANDARDS_DIR / "pmc_gagnier_efetch.xml"
SFI_OCR_JSONL = PROCESSED_DIR / "sfi_part1_300dpi_ocr.jsonl"

_DURATION_PAT = re.compile(
    r"\b(?:\d+(?:\s*[-–to]+\s*\d+)?\s*(?:days?|weeks?|months?|hours?|mandalam)|daily)\b",
    re.I,
)
_TAMIL_PART_PAT = re.compile(
    r"(?:v[eē]r|ilai|pa[tṭ]{1,2}ai|vitai|vittu|ki[lḻ]a[nṅ]ku|kizhangu|"
    r"cam[uū]lam|p[uū]|pa[lḻ]am|k[aā]y|c[aā][rṟ]u|e[nṇ]{1,2}ey|t[oō]l|paruppu|varral)\b",
    re.I,
)


def load_verified_consort_herbal_item4_spec(
    xml_path: Path = PMC_CONSORT_XML,
) -> dict[str, Any]:
    """
    Parse all 16 sub-items of CONSORT-Herbal Item 4 (4A-4F) strictly from downloaded
    `pmc_gagnier_efetch.xml` (PMC4310614 Table 1). Hard-fails if missing.
    """
    if not xml_path.exists() or xml_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"CONSORT-Herbal checklist source XML missing or empty: {xml_path}. "
            "Never reconstruct checklist items from memory."
        )

    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    sub_items: list[dict[str, str]] = []
    target_tw = None
    for tw in root.iter("table-wrap"):
        txt = "".join(tw.itertext())
        if "4A:" in txt and "4B:" in txt and "4F:" in txt:
            target_tw = tw
            break
    if target_tw is None:
        raise ValueError(f"Could not find CONSORT-Herbal Item 4A-4F table in {xml_path}.")

    in_item4 = False
    cur_heading = ""
    cur_code = ""
    seq_in_sec = 0

    for row in target_tw.iter("tr"):
        cells = [" ".join("".join(c.itertext()).split()) for c in row]
        non_empty = [c for c in cells if c]
        if not non_empty:
            continue
        first = cells[0] if len(cells) > 0 else ""
        second = cells[1] if len(cells) > 1 else ""
        third = cells[2] if len(cells) > 2 else ""

        if first == "Interventions" and second == "4":
            in_item4 = True
            continue
        if in_item4 and first == "Objectives" and second == "5":
            break
        if not in_item4:
            continue

        if second and re.match(r"^4[A-F]:", second):
            cur_heading = second
            cur_code = second.split(":", 1)[0].strip()
            seq_in_sec = 0

        if third and cur_code:
            m_num = re.match(r"^(\d+(?:\.\d+)?)\.\s*(.+)$", third)
            m_dot = re.match(r"^(\d+\.\d+)\s+(.+)$", third)
            if m_dot:
                item_id = f"{cur_code}.{m_dot.group(1)}"
                desc = m_dot.group(2).strip()
            elif m_num:
                item_id = f"{cur_code}.{m_num.group(1)}"
                desc = m_num.group(2).strip()
            else:
                seq_in_sec += 1
                item_id = cur_code if cur_code in {"4E", "4F"} and seq_in_sec == 1 else f"{cur_code}.{seq_in_sec}"
                desc = third.strip()
            sub_items.append(
                {
                    "item_id": item_id,
                    "section": cur_heading,
                    "section_code": cur_code,
                    "criterion": desc,
                }
            )

    if len(sub_items) != 16:
        raise ValueError(f"Expected 16 CONSORT-Herbal Item 4 sub-items from {xml_path}, found {len(sub_items)}.")

    return {
        "primary_reference": "Gagnier JJ, Boon H, Rochon P, Moher D, Barnes J, Bombardier C; CONSORT Group. Ann Intern Med. 2006;144(5):364-367 (PMID 16520478).",
        "source_access_disclosure": (
            "Publisher full-text HTML at acpjournals.org/doi/10.7326/0003-4819-144-5-200603070-00013 returned HTTP 403. "
            "Sub-item headings (4A-4F) and all 16 sub-item descriptions are verified on disk via downloaded PubMed XML (PMID 16520478), "
            "open-access PMC4310614 Table 1 (pmc_gagnier_efetch.xml), and open-access PMC6304613 Tables 4-5."
        ),
        "n_sub_items": len(sub_items),
        "sub_items": sub_items,
    }


def _load_rich_sfi_extract_map() -> dict[str, dict[str, Any]]:
    """Load extracted per-formulation text fields (`dosage_and_adjuvant`, `classical_source_text`, `ingredients`)."""
    if not SFI_OCR_JSONL.exists():
        return {}
    ocr_rows = [json.loads(ln) for ln in SFI_OCR_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    extracts = parse_sfi_part1_formulations(ocr_rows, pdf_path=None)
    rich: dict[str, dict[str, Any]] = {}
    for rec in extracts:
        rich[rec.sfi_id] = {
            "classical_source_text": rec.classical_source_text,
            "classical_source_page": rec.field_pages.get("classical_source_text"),
            "dosage_and_adjuvant": rec.dosage_and_adjuvant,
            "dosage_and_adjuvant_page": rec.field_pages.get("dosage_and_adjuvant"),
            "indications_verbatim": rec.indications_verbatim,
            "indications_page": rec.field_pages.get("indications_verbatim"),
            "ingredients": [
                {
                    "tamil_name_verbatim": ing.tamil_name_verbatim,
                    "quantity_verbatim": ing.quantity_verbatim,
                    "suddhi_purified_mentioned": ing.suddhi_purified_mentioned,
                    "source_page": ing.source_page,
                }
                for ing in rec.ingredients
            ],
        }
    return rich


def _build_single_consort_report(
    form_row: dict[str, Any],
    ing_rows: list[dict[str, Any]],
    ranked_row: dict[str, Any] | None,
    rich_rec: dict[str, Any] | None,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Assemble full CONSORT-Herbal Item 4 compliance payload for one formulation."""
    fid = str(form_row["formulation_id"])
    cname = str(form_row["canonical_name"])
    f_page = int(form_row["source_page"])
    dosage_cat = str(form_row["dosage_category"])
    source_file = str(form_row.get("source_file") or "Siddha_Formulary_of_India_Part_1.pdf")
    ind_txt = str(form_row.get("classical_indication") or "")

    dose_txt = (rich_rec or {}).get("dosage_and_adjuvant")
    dose_page = (rich_rec or {}).get("dosage_and_adjuvant_page")
    classical_src = (rich_rec or {}).get("classical_source_text")
    classical_page = (rich_rec or {}).get("classical_source_page")
    rich_ings = (rich_rec or {}).get("ingredients") or []

    # Resolution & ingredient provenance classification
    resolved_bot = [r for r in ing_rows if r.get("resolution_tier") == "RESOLVED"]
    ambig_bot = [r for r in ing_rows if r.get("resolution_tier") == "AMBIGUOUS"]
    mineral_or_animal = [
        r for r in ing_rows
        if r.get("origin_category") in {"metal_or_mineral", "animal"}
    ]
    bot_unresolved = [
        r for r in ing_rows
        if r.get("resolution_tier") == "UNRESOLVED"
        and r.get("origin_category") not in {"metal_or_mineral", "animal"}
    ]

    botanical_species_parts: list[str] = []
    binomial_pages: set[int] = set()
    for r in resolved_bot:
        sci = str(r.get("resolved_scientific_name") or "").strip()
        sp = r.get("source_page")
        sp_int = int(sp) if sp is not None and pd.notna(sp) else None
        q = str(r.get("tamil_name_query") or "").strip()
        if sci:
            if sp_int:
                binomial_pages.add(sp_int)
            botanical_species_parts.append(f"{q} -> {sci} (Appendix p.{sp_int})" if sp_int else f"{q} -> {sci}")

    for r in ambig_bot:
        sp = r.get("source_page")
        sp_int = int(sp) if sp is not None and pd.notna(sp) else None
        cands = str(r.get("candidate_species") or "").replace("|", " | ")
        q = str(r.get("tamil_name_query") or "").strip()
        if sp_int:
            binomial_pages.add(sp_int)
        botanical_species_parts.append(f"{q} -> AMBIGUOUS [{cands}] (Appendix p.{sp_int})")

    all_ing_names = [f"{r.get('tamil_name_query')} (p.{int(r['ingredient_page'])})" for r in ing_rows]
    ing_pages = sorted({int(r["ingredient_page"]) for r in ing_rows if r.get("ingredient_page") is not None})

    # Tamil part mentions from verbatim ingredient names (only where explicitly stated in ingredient line)
    part_hits: list[str] = []
    part_pages: set[int] = set()
    for r in ing_rows:
        q = str(r.get("tamil_name_query") or "").strip()
        if _TAMIL_PART_PAT.search(q):
            ip = int(r["ingredient_page"])
            part_hits.append(f"{q} (p.{ip})")
            part_pages.add(ip)

    # Quantities extracted on raw monograph lines
    qty_items = [
        f"{ri['tamil_name_verbatim']}: {ri['quantity_verbatim']} (p.{ri['source_page']})"
        for ri in rich_ings
        if ri.get("quantity_verbatim")
    ]
    suddhi_items = [
        f"{ri['tamil_name_verbatim']} (p.{ri['source_page']})"
        for ri in rich_ings
        if ri.get("suddhi_purified_mentioned")
    ]
    dur_match = _DURATION_PAT.search(f"{dose_txt or ''} {ind_txt}")

    # Vehicle / dosage method
    vehicle = form_row.get("method_base_vehicle")
    vehicle_str = str(vehicle).strip() if vehicle is not None and pd.notna(vehicle) and str(vehicle).strip() else None
    heat_inv = form_row.get("method_heat_involved")
    heat_note = form_row.get("method_heat_evidence")
    m_page = int(form_row.get("method_source_page") or f_page)

    # Determine status & value for every one of the 16 CONSORT-Herbal Item 4 sub-items
    rows_checklist: list[dict[str, Any]] = []

    def _add(
        item_id: str,
        status: str,
        value: str,
        prov: str,
        pages: list[int],
        reason: str = "",
    ) -> None:
        meta = next(x for x in spec["sub_items"] if x["item_id"] == item_id)
        rows_checklist.append(
            {
                "item_id": item_id,
                "section": meta["section"],
                "criterion": meta["criterion"],
                "status": status,  # SUPPLIED_COMPLETE | PARTIAL | CANNOT_SUPPLY
                "supplied_complete": status == "SUPPLIED_COMPLETE",
                "supplied_or_partial": status in {"SUPPLIED_COMPLETE", "PARTIAL"},
                "value": value,
                "provenance": prov,
                "sfi_pages": sorted({int(p) for p in pages if p and int(p) >= 1}),
                "cannot_supply_reason": reason,
            }
        )

    # 4A.1.1 Latin binomial name
    low_conf_bot = [
        str(r.get("tamil_name_query") or "")
        for r in resolved_bot
        if str(r.get("resolution_confidence_tier") or "") == "LOW_CONFIDENCE"
    ]
    low_conf_note = (
        f" ({len(low_conf_bot)} resolved via LOW_CONFIDENCE rule/fuzzy/prefix matching rather than exact printed match)."
        if low_conf_bot
        else ""
    )
    if resolved_bot and not ambig_bot and not bot_unresolved:
        _add(
            "4A.1.1",
            "SUPPLIED_COMPLETE",
            "; ".join(botanical_species_parts),
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            sorted(binomial_pages | {f_page}),
            "Supplied from resolved SFI Part I Single-Drug Table links (all non-mineral/animal ingredients resolved; botanical authority & family must be confirmed from vouchered specimen)."
            + low_conf_note,
        )
    elif resolved_bot or ambig_bot:
        missing_n = len(bot_unresolved) + len(ambig_bot)
        _add(
            "4A.1.1",
            "PARTIAL",
            "; ".join(botanical_species_parts) if botanical_species_parts else "Partial candidate species only",
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            sorted(binomial_pages | {f_page}),
            (
                f"Partial botanical binomials: {len(resolved_bot)} resolved, {len(ambig_bot)} AMBIGUOUS, "
                f"{len(bot_unresolved)} unresolved herbal mention(s) lacking SPI authority entry "
                f"({missing_n} ingredient identity gap(s) must be resolved by taxonomist/voucher specimen)."
                + low_conf_note
            ),
        )
    else:
        why_0 = (
            "Formulation contains only metal/mineral/animal ingredients in extracted SFI table."
            if mineral_or_animal and not bot_unresolved
            else "Zero ingredients resolved to Latin binomials (`NOT_EVALUABLE_NO_RESOLVED_PLANTS`; awaits SPI & physical authentication)."
        )
        _add("4A.1.1", "CANNOT_SUPPLY", "CANNOT_SUPPLY", Provenance.COMPUTED.value, [f_page], why_0)

    # 4A.1.2 Common name
    _add(
        "4A.1.2",
        "SUPPLIED_COMPLETE",
        f"Formulation: {cname} (SFI p.{f_page}); Ingredients: " + ", ".join(all_ing_names[:10]) + (" ..." if len(all_ing_names) > 10 else ""),
        Provenance.PRIMARY_SOURCE_VERIFIED.value,
        sorted({f_page} | set(ing_pages)),
        "",
    )

    # 4A.2.1 Proprietary / brand / extract name
    _add(
        "4A.2.1",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "SFI Part I is a public national pharmacopoeial formulary; trial-specific commercial brand or proprietary extract name must be supplied by the investigator.",
    )

    # 4A.2.2 Name of manufacturer
    _add(
        "4A.2.2",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "Formulary prescribes traditional formulation method only; trial drug manufacturer, GMP facility, and batch number do not appear in SFI Part I.",
    )

    # 4A.3 Authorized / licensed / registered status of trial product
    _add(
        "4A.3",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [f_page],
        (
            f"Formulary is an official AYUSH compendium entry (SFI Part I, p.{f_page}"
            + (f"; classical source: {classical_src}, p.{classical_page}" if classical_src else "")
            + "), NOT a product-specific batch regulatory license; trial IMP manufacturing license (Drugs & Cosmetics Rules) must be supplied by trialists."
        ),
    )

    # 4B.1 Part(s) of plant used
    n_non_min = len(resolved_bot) + len(ambig_bot) + len(bot_unresolved)
    if n_non_min > 0 and len(part_hits) == n_non_min:
        _add(
            "4B.1",
            "SUPPLIED_COMPLETE",
            "; ".join(part_hits),
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            sorted(part_pages),
            "",
        )
    elif part_hits:
        _add(
            "4B.1",
            "PARTIAL",
            "; ".join(part_hits),
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            sorted(part_pages),
            (
                f"Tamil part tokens embedded in {len(part_hits)}/{n_non_min} herbal ingredient line(s); "
                "explicit standalone `part_used` columns for remaining ingredients are not parsed from SFI body text (`CANNOT_SUPPLY` for remaining items)."
            ),
        )
    else:
        _add(
            "4B.1",
            "CANNOT_SUPPLY",
            "CANNOT_SUPPLY",
            "NOT_IN_FORMULARY",
            ing_pages,
            "Printed formulation ingredient lines do not specify plant organ/part cleanly (`part_used_verbatim = None`); supply raw botanical part specification.",
        )

    # 4B.2 Type of product used (dosage form / preparation type)
    prep_bits = [f"Dosage category: {dosage_cat} (SFI p.{f_page})"]
    if vehicle_str:
        prep_bits.append(f"Base vehicle: {vehicle_str} (p.{m_page})")
    if heat_inv is True and heat_note:
        prep_bits.append(f"Thermal processing: '{str(heat_note)[:80]}' (p.{m_page})")
    _add(
        "4B.2",
        "SUPPLIED_COMPLETE",
        "; ".join(prep_bits),
        Provenance.PRIMARY_SOURCE_VERIFIED.value,
        sorted({f_page, m_page}),
        "",
    )

    # 4B.3 Extraction solvent type and concentration
    if vehicle_str:
        _add(
            "4B.3",
            "PARTIAL",
            f"Qualitative preparation vehicle: {vehicle_str} (SFI p.{m_page})",
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            [m_page],
            "Formulary specifies qualitative processing medium/vehicle only; quantitative extraction solvent concentration (% v/v or w/w) and drug-to-extract ratio CANNOT_SUPPLY.",
        )
    else:
        _add(
            "4B.3",
            "CANNOT_SUPPLY",
            "CANNOT_SUPPLY",
            "NOT_IN_FORMULARY",
            [],
            "No extraction solvent, solvent concentration, or drug-to-extract ratio was extracted or stated for this preparation.",
        )

    # 4B.4 Method of authentication of raw material
    _add(
        "4B.4",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "Botanical authentication methods (macroscopy, microscopy, DNA barcoding) and deposited herbarium voucher specimen IDs are absent from SFI Part I and must be recorded per trial batch.",
    )

    # 4C.1 Dosage and duration of administration
    if dose_txt and dur_match:
        _add(
            "4C.1",
            "SUPPLIED_COMPLETE",
            f"{dose_txt} [Duration matched: '{dur_match.group(0)}'] (SFI p.{dose_page or f_page})",
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            [int(dose_page or f_page)],
            "",
        )
    elif dose_txt:
        _add(
            "4C.1",
            "PARTIAL",
            f"{dose_txt} (SFI p.{dose_page or f_page})",
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            [int(dose_page or f_page)],
            "Formulary prints traditional dose & adjuvant only; trial-specific administration duration, schedule, and frequency CANNOT_SUPPLY unless explicitly specified in therapeutic notes.",
        )
    elif dur_match:
        _add(
            "4C.1",
            "PARTIAL",
            f"Duration text in indication: '{dur_match.group(0)}' (SFI p.{f_page})",
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            [f_page],
            "Explicit `Dose:` block missing/garbled in OCR scan; dose amount per administration CANNOT_SUPPLY.",
        )
    else:
        _add(
            "4C.1",
            "CANNOT_SUPPLY",
            "CANNOT_SUPPLY",
            "NOT_IN_FORMULARY",
            [],
            "Neither standardized regimen dose nor treatment duration was extracted cleanly from the SFI scan.",
        )

    # 4C.2 Quantified herbal product constituents per dosage unit form
    if qty_items:
        _add(
            "4C.2",
            "PARTIAL",
            "Raw batch preparation ingredient weights: " + "; ".join(qty_items[:8]) + (" ..." if len(qty_items) > 8 else ""),
            Provenance.PRIMARY_SOURCE_VERIFIED.value,
            ing_pages,
            "SFI states raw input ingredient weights per preparative batch only; quantified active/marker constituent content per final administered dosage unit CANNOT_SUPPLY.",
        )
    else:
        _add(
            "4C.2",
            "CANNOT_SUPPLY",
            "CANNOT_SUPPLY",
            "NOT_IN_FORMULARY",
            [],
            "No quantitative ingredient weights or constituent concentrations per dosage unit were extracted.",
        )

    # 4D.1 Chemical fingerprint, equipment, standards & lab
    _add(
        "4D.1",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "PuttruNet links resolved species to IMPPAT computational compound lists only; physical HPLC/HPTLC/GC-MS/LC-MS chemical fingerprinting, reference standards, instrument settings, and analytical laboratory identity must be supplied from batch QC.",
    )

    # 4D.2 Special testing / purity testing
    safety_note = ""
    if ranked_row:
        hm = str(ranked_row.get("heavy_metals") or "").strip()
        st = str(ranked_row.get("safety_tier") or "").strip()
        if hm:
            safety_note = f" (Computational lexicon flags mineral/metal element(s): {hm}; safety_tier={st})"
    sud_note = f" Classical *Suddhi* noted on: {', '.join(suddhi_items)}." if suddhi_items else ""
    _add(
        "4D.2",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        Provenance.COMPUTED.value if safety_note else "NOT_IN_FORMULARY",
        sorted(ing_pages) if suddhi_items else [],
        f"Wet-lab heavy-metal (ICP-MS/AAS), microbial load, pesticide residue, and aflatoxin purity certificates CANNOT_SUPPLY from the formulary.{sud_note}{safety_note}",
    )

    # 4D.3 Standardization
    _add(
        "4D.3",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "SFI Part I preparations are non-standardized classical recipes; marker compound assay (% w/w) or quantitative standardization specs do not exist in the formulary.",
    )

    # 4E Placebo / control group rationale
    _add(
        "4E",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "Control-arm selection, placebo matching (taste/odour/colour), and comparator rationale are clinical trial design parameters outside any formulary.",
    )

    # 4F Practitioner description
    _add(
        "4F",
        "CANNOT_SUPPLY",
        "CANNOT_SUPPLY",
        "NOT_IN_FORMULARY",
        [],
        "Qualification, Siddha training (BSMS / MD(S)), and clinical experience of administering practitioners belong to trial conduct documentation, not SFI Part I.",
    )

    n_comp = sum(1 for r in rows_checklist if r["supplied_complete"])
    n_part = sum(1 for r in rows_checklist if r["status"] == "PARTIAL")
    n_supp_or_part = n_comp + n_part
    n_cannot = sum(1 for r in rows_checklist if r["status"] == "CANNOT_SUPPLY")
    total_items = len(rows_checklist)

    # Build pasteable Methods paragraph
    lat_str = "; ".join(botanical_species_parts) if botanical_species_parts else "[TRIALIST TO SUPPLY: authenticated Latin binomial(s), authority, and family — CANNOT_SUPPLY from current resolved SFI links]"
    part_str = "; ".join(part_hits) if part_hits else "[TRIALIST TO SUPPLY: exact plant parts used per ingredient]"
    dose_str = dose_txt if dose_txt else "[TRIALIST TO SUPPLY: administered dose, route, frequency, and duration]"
    methods_paragraph = (
        f"Intervention Description (CONSORT-Herbal Item 4 Draft — {cname}, {fid}): "
        f"The investigational intervention corresponds to the classical Siddha preparation '{cname}' "
        f"({dosage_cat}; Source: The Siddha Formulary of India, Part I, {source_file}, p. {f_page}"
        + (f"; classical authority cited: {classical_src}, p. {classical_page}" if classical_src else "")
        + "). "
        f"[4A.1] Grounded formulary nomenclature & resolved botanical links: {lat_str}. "
        f"[4A.2–4A.3] Proprietary/batch name, GMP manufacturer, and clinical product registration: "
        f"[TRIALIST TO SUPPLY: commercial product/batch ID, manufacturer, and AYUSH/CDSCO product license]. "
        f"[4B.1–4B.3] Preparation class: {dosage_cat} (SFI p. {f_page}); processing vehicle: {vehicle_str or '[NOT SPECIFIED]'}; "
        f"plant part(s) indicated in text: {part_str}; extraction solvent concentration & drug-to-extract ratio: "
        f"[TRIALIST TO SUPPLY: exact solvent %, DER, and botanical voucher specimen authentication (4B.4)]. "
        f"[4C] Formulary dosage/adjuvant & raw input batch weights: {dose_str}; input weights: "
        + ("; ".join(qty_items[:6]) if qty_items else "[NOT EXTRACTED]")
        + "; [TRIALIST TO SUPPLY: quantified active/marker constituent content per unit dose]. "
        f"[4D–4F] [TRIALIST TO SUPPLY: batch HPLC/HPTLC chemical fingerprint & reference laboratory (4D.1), "
        f"heavy-metal/microbial/contaminant batch purity assay certificates (4D.2){safety_note}, quantitative standardization marker specs (4D.3), "
        f"comparator/placebo rationale (4E), and administering practitioner qualifications (4F)]."
    )

    return {
        "formulation_id": fid,
        "canonical_name": cname,
        "dosage_category": dosage_cat,
        "source_file": source_file,
        "source_page": f_page,
        "evaluation_status": str((ranked_row or {}).get("evaluation_status") or "UNKNOWN"),
        "safety_tier": str((ranked_row or {}).get("safety_tier") or "UNKNOWN"),
        "heavy_metals": str((ranked_row or {}).get("heavy_metals") or ""),
        "n_ingredients_total": len(ing_rows),
        "n_ingredients_resolved_botanical": len(resolved_bot),
        "n_ingredients_ambiguous_botanical": len(ambig_bot),
        "n_ingredients_unresolved_botanical": len(bot_unresolved),
        "n_ingredients_mineral_or_animal": len(mineral_or_animal),
        "compliance_summary": {
            "total_item4_subitems": total_items,
            "n_supplied_complete": n_comp,
            "n_partial": n_part,
            "n_supplied_or_partial": n_supp_or_part,
            "n_cannot_supply": n_cannot,
            "pct_supplied_complete": round(100.0 * n_comp / total_items, 2),
            "pct_supplied_or_partial": round(100.0 * n_supp_or_part / total_items, 2),
            "pct_cannot_supply": round(100.0 * n_cannot / total_items, 2),
        },
        "consort_item4_checklist": rows_checklist,
        "methods_text_block": methods_paragraph,
        "disclaimer": (
            "PuttruNet reports solely what is printed in SFI Part I and computationally linked via IMPPAT 3.0; "
            "it does NOT authenticate any physical raw material, verify batch identity, or substitute for "
            "herbarium voucher specimens and laboratory chemical fingerprinting."
        ),
        "provenance": Provenance.PRIMARY_SOURCE_VERIFIED.value,
    }


def build_corpus_consort_compliance(write_outputs: bool = True) -> dict[str, Any]:
    """Generate CONSORT-Herbal Item 4 reports across all 247 extracted SFI formulations."""
    spec = load_verified_consort_herbal_item4_spec()
    df_forms = pd.read_parquet(PROCESSED_DIR / "formulations.parquet")
    df_ings = pd.read_parquet(PROCESSED_DIR / "edges_formulation_ingredient.parquet")
    df_ranked = pd.read_parquet(PROCESSED_DIR / "ranked_shortlist.parquet")
    rich_map = _load_rich_sfi_extract_map()

    ing_by_form: dict[str, list[dict[str, Any]]] = {}
    for row in df_ings.to_dict(orient="records"):
        ing_by_form.setdefault(str(row["formulation_id"]), []).append(row)

    ranked_by_form: dict[str, dict[str, Any]] = {
        str(row["formulation_id"]): row for row in df_ranked.to_dict(orient="records")
    }

    per_form_reports: list[dict[str, Any]] = []
    for frow in df_forms.to_dict(orient="records"):
        fid = str(frow["formulation_id"])
        rep = _build_single_consort_report(
            frow,
            ing_by_form.get(fid, []),
            ranked_by_form.get(fid),
            rich_map.get(fid),
            spec,
        )
        per_form_reports.append(rep)

    n_forms = len(per_form_reports)
    n_sub = spec["n_sub_items"]
    total_cells = n_forms * n_sub

    per_field_table: list[dict[str, Any]] = []
    tot_comp = 0
    tot_part = 0
    tot_cannot = 0

    for idx_s, sitem in enumerate(spec["sub_items"]):
        n_c = sum(1 for r in per_form_reports if r["consort_item4_checklist"][idx_s]["status"] == "SUPPLIED_COMPLETE")
        n_p = sum(1 for r in per_form_reports if r["consort_item4_checklist"][idx_s]["status"] == "PARTIAL")
        n_no = sum(1 for r in per_form_reports if r["consort_item4_checklist"][idx_s]["status"] == "CANNOT_SUPPLY")
        tot_comp += n_c
        tot_part += n_p
        tot_cannot += n_no
        per_field_table.append(
            {
                "item_id": sitem["item_id"],
                "section": sitem["section"],
                "criterion": sitem["criterion"],
                "n_formulations": n_forms,
                "n_supplied_complete": n_c,
                "pct_supplied_complete": round(100.0 * n_c / n_forms, 2) if n_forms else 0.0,
                "n_partial": n_p,
                "pct_partial": round(100.0 * n_p / n_forms, 2) if n_forms else 0.0,
                "n_supplied_or_partial": n_c + n_p,
                "pct_supplied_or_partial": round(100.0 * (n_c + n_p) / n_forms, 2) if n_forms else 0.0,
                "n_cannot_supply": n_no,
                "pct_cannot_supply": round(100.0 * n_no / n_forms, 2) if n_forms else 0.0,
            }
        )

    payload = {
        "provenance": Provenance.COMPUTED.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "consort_herbal_spec": spec,
        "corpus_headline_compliance": {
            "n_formulations": n_forms,
            "n_item4_subitems": n_sub,
            "total_checklist_cells": total_cells,
            "overall_supplied_complete_cells": tot_comp,
            "overall_supplied_complete_pct": round(100.0 * tot_comp / total_cells, 2) if total_cells else 0.0,
            "overall_partial_cells": tot_part,
            "overall_partial_pct": round(100.0 * tot_part / total_cells, 2) if total_cells else 0.0,
            "overall_supplied_or_partial_cells": tot_comp + tot_part,
            "overall_supplied_or_partial_pct": round(100.0 * (tot_comp + tot_part) / total_cells, 2) if total_cells else 0.0,
            "overall_cannot_supply_cells": tot_cannot,
            "overall_cannot_supply_pct": round(100.0 * tot_cannot / total_cells, 2) if total_cells else 0.0,
            "mean_fields_complete_per_formulation": round(tot_comp / n_forms, 2) if n_forms else 0.0,
            "mean_fields_supplied_or_partial_per_formulation": round((tot_comp + tot_part) / n_forms, 2) if n_forms else 0.0,
        },
        "per_field_compliance_table": per_field_table,
        "formulation_reports": {r["formulation_id"]: r for r in per_form_reports},
    }

    if write_outputs:
        (REPORTS_DIR / "consort_herbal_corpus_audit.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return payload


def get_formulation_consort_report(formulation_id: str) -> dict[str, Any]:
    """Fetch a single formulation's CONSORT-Herbal Item 4 report (from corpus audit or build fresh)."""
    audit_path = REPORTS_DIR / "consort_herbal_corpus_audit.json"
    if audit_path.exists():
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        payload = build_corpus_consort_compliance(write_outputs=True)
    reps = payload.get("formulation_reports", {})
    key = formulation_id.strip()
    if key in reps:
        return reps[key]
    # Case-insensitive or canonical-name match fallback
    key_low = key.lower()
    for fid, rep in reps.items():
        if fid.lower() == key_low or str(rep.get("canonical_name", "")).lower() == key_low:
            return rep
    raise KeyError(
        f"Formulation {formulation_id!r} not found in SFI Part I corpus ({len(reps)} formulations). "
        f"Example IDs: {list(reps.keys())[:5]}"
    )


def format_consort_report_text(rep: dict[str, Any]) -> str:
    """Render a plain-text CLI report and copy-ready CONSORT-Herbal Methods block."""
    cs = rep["compliance_summary"]
    lines = [
        f"=== CONSORT-Herbal Item 4 Compliance Report: {rep['canonical_name']} ({rep['formulation_id']}) ===",
        f"Source: {rep['source_file']} (p.{rep['source_page']}) | Dosage Form: {rep['dosage_category']} | "
        f"Status: {rep['evaluation_status']} | Safety: {rep['safety_tier']}",
        f"Completeness: {cs['n_supplied_complete']}/{cs['total_item4_subitems']} ({cs['pct_supplied_complete']:.1f}%) complete | "
        f"{cs['n_supplied_or_partial']}/{cs['total_item4_subitems']} ({cs['pct_supplied_or_partial']:.1f}%) complete+partial | "
        f"{cs['n_cannot_supply']}/{cs['total_item4_subitems']} ({cs['pct_cannot_supply']:.1f}%) CANNOT_SUPPLY",
        "",
        "Item | Criterion | Status | Provenance | SFI Pages | Supplied Value / Cannot-Supply Reason",
        "-" * 100,
    ]
    for row in rep["consort_item4_checklist"]:
        pgs = ",".join(str(p) for p in row["sfi_pages"]) if row["sfi_pages"] else "—"
        val = row["value"]
        if row["cannot_supply_reason"]:
            val = f"{val} -- {row['cannot_supply_reason']}"
        lines.append(
            f"{row['item_id']:6s} | {row['criterion'][:38]:38s} | {row['status']:17s} | {row['provenance']:23s} | {pgs:9s} | {val}"
        )
    lines.extend(["", "--- PASTEABLE METHODS SECTION TEXT ---", rep["methods_text_block"], "", f"NOTE: {rep['disclaimer']}"])
    return "\n".join(lines)
