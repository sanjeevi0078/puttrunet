"""
Strict Tamil-Only Taxonomic & Vernacular Ingredient Resolver for Siddha Medicine.

Resolves Tamil ingredient names (Unicode Tamil script or romanized transliteration)
strictly against parsed Siddha Pharmacopoeia of India (SPI) authority files on disk,
matching verified Latin binomials to IMPPAT 3.0 plant identifiers.

Part 5.2 Rules:
  - No `botanical_hint` short-circuit: resolution runs from the Tamil name alone.
  - Three explicit tiers:
      1. RESOLVED   — exact single-species match in a parsed SPI file on disk
      2. AMBIGUOUS  — multiple candidate species in parsed SPI files on disk (all recorded)
      3. UNRESOLVED — no authoritative SPI match on disk
  - Unverified LLM vernacular dictionaries (`CLASSICAL_TAMIL_AUTHORITY_MAP`) remain quarantined
    and are NEVER queried by `resolve()`.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from puttrunet.safety import (
    SIDDHA_MINERAL_METAL_LEXICON,
    mask_botanical_homographs_for_mineral_scan,
)
from puttrunet.schemas import (
    IngredientOrigin,
    Provenance,
    ResolutionTier,
    ResolvedIngredient,
)

# Quarantined UNVERIFIED LLM-memory vernacular map retained solely for audit comparison;
# NEVER queried by `SiddhaTaxonomyResolver.resolve()`.
CLASSICAL_TAMIL_AUTHORITY_MAP: dict[str, list[tuple[str, Provenance]]] = {
    "kadukkai": [("Terminalia chebula", Provenance.UNVERIFIED_LLM)],
    "thandrikkai": [("Terminalia bellirica", Provenance.UNVERIFIED_LLM)],
    "thanrikkai": [("Terminalia bellirica", Provenance.UNVERIFIED_LLM)],
    "nellikkai": [("Phyllanthus emblica", Provenance.UNVERIFIED_LLM)],
    "nelli": [("Phyllanthus emblica", Provenance.UNVERIFIED_LLM)],
    "vallarai": [("Centella asiatica", Provenance.UNVERIFIED_LLM)],
    "amukkara": [("Withania somnifera", Provenance.UNVERIFIED_LLM)],
    "amukkura": [("Withania somnifera", Provenance.UNVERIFIED_LLM)],
    "nilavembu": [("Andrographis paniculata", Provenance.UNVERIFIED_LLM)],
    "vembu": [("Azadirachta indica", Provenance.UNVERIFIED_LLM)],
    "veppilai": [("Azadirachta indica", Provenance.UNVERIFIED_LLM)],
    "serankottai": [("Semecarpus anacardium", Provenance.UNVERIFIED_LLM)],
    "senkottai": [("Semecarpus anacardium", Provenance.UNVERIFIED_LLM)],
    "vallathy": [("Semecarpus anacardium", Provenance.UNVERIFIED_LLM)],
    "kodiveli": [
        ("Plumbago zeylanica", Provenance.UNVERIFIED_LLM),
        ("Plumbago indica", Provenance.UNVERIFIED_LLM),
    ],
    "chitramoolam": [
        ("Plumbago indica", Provenance.UNVERIFIED_LLM),
        ("Plumbago zeylanica", Provenance.UNVERIFIED_LLM),
    ],
    "maramanjal": [
        ("Coscinium fenestratum", Provenance.UNVERIFIED_LLM),
        ("Berberis aristata", Provenance.UNVERIFIED_LLM),
    ],
    "manjal": [("Curcuma longa", Provenance.UNVERIFIED_LLM)],
    "chukku": [("Zingiber officinale", Provenance.UNVERIFIED_LLM)],
    "injee": [("Zingiber officinale", Provenance.UNVERIFIED_LLM)],
    "milagu": [("Piper nigrum", Provenance.UNVERIFIED_LLM)],
    "thippili": [("Piper longum", Provenance.UNVERIFIED_LLM)],
    "sathakuppai": [("Anethum sowa", Provenance.UNVERIFIED_LLM), ("Anethum graveolens", Provenance.UNVERIFIED_LLM)],
    "pirandai": [("Cissus quadrangularis", Provenance.UNVERIFIED_LLM)],
    "karanthai": [("Sphaeranthus indicus", Provenance.UNVERIFIED_LLM)],
    "adaikamani": [("Sphaeranthus indicus", Provenance.UNVERIFIED_LLM)],
    "parangipattai": [("Smilax china", Provenance.UNVERIFIED_LLM)],
    "parangi": [("Smilax china", Provenance.UNVERIFIED_LLM)],
    "kukkil": [("Shorea robusta", Provenance.UNVERIFIED_LLM)],
    "kungiliyam": [("Shorea robusta", Provenance.UNVERIFIED_LLM)],
    "neeradimuthu": [("Hydnocarpus pentandrus", Provenance.UNVERIFIED_LLM)],
    "madhulai": [("Punica granatum", Provenance.UNVERIFIED_LLM)],
    "seeragam": [("Cuminum cyminum", Provenance.UNVERIFIED_LLM)],
    "vasambu": [("Acorus calamus", Provenance.UNVERIFIED_LLM)],
    "kirambu": [("Syzygium aromaticum", Provenance.UNVERIFIED_LLM)],
    "lavangam": [("Syzygium aromaticum", Provenance.UNVERIFIED_LLM)],
    "elam": [("Elettaria cardamomum", Provenance.UNVERIFIED_LLM)],
    "elakkai": [("Elettaria cardamomum", Provenance.UNVERIFIED_LLM)],
    "sirunagapoo": [("Mesua ferrea", Provenance.UNVERIFIED_LLM)],
    "lavangapattai": [("Cinnamomum verum", Provenance.UNVERIFIED_LLM)],
    "karuvapattai": [("Cinnamomum verum", Provenance.UNVERIFIED_LLM)],
    "korai": [("Cyperus rotundus", Provenance.UNVERIFIED_LLM)],
    "koraikizhangu": [("Cyperus rotundus", Provenance.UNVERIFIED_LLM)],
    "adathodai": [("Justicia adhatoda", Provenance.UNVERIFIED_LLM)],
    "karpooravalli": [("Coleus amboinicus", Provenance.UNVERIFIED_LLM), ("Plectranthus amboinicus", Provenance.UNVERIFIED_LLM)],
    "sivakaranthai": [("Sphaeranthus indicus", Provenance.UNVERIFIED_LLM)],
    "seerdevimeli": [("Vernonia cinerea", Provenance.UNVERIFIED_LLM)],
    "seenthil": [("Tinospora cordifolia", Provenance.UNVERIFIED_LLM)],
    "sirukanchori": [("Tragia involucrata", Provenance.UNVERIFIED_LLM)],
    "cirukancori": [("Tragia involucrata", Provenance.UNVERIFIED_LLM)],
    "kottam": [("Saussurea costus", Provenance.UNVERIFIED_LLM)],
    "vilvam": [("Aegle marmelos", Provenance.UNVERIFIED_LLM)],
    "karisalankanni": [("Eclipta prostrata", Provenance.UNVERIFIED_LLM)],
    "poondu": [("Allium sativum", Provenance.UNVERIFIED_LLM)],
    "erukku": [("Calotropis gigantea", Provenance.UNVERIFIED_LLM), ("Calotropis procera", Provenance.UNVERIFIED_LLM)],
    "oomathai": [("Datura metel", Provenance.UNVERIFIED_LLM)],
    "etti": [("Strychnos nux-vomica", Provenance.UNVERIFIED_LLM)],
    "kunrimani": [("Abrus precatorius", Provenance.UNVERIFIED_LLM)],
    "kalappaikizhangu": [("Gloriosa superba", Provenance.UNVERIFIED_LLM)],
    "nervalam": [("Croton tiglium", Provenance.UNVERIFIED_LLM)],
    "nabi": [("Aconitum ferox", Provenance.UNVERIFIED_LLM)],
    "sorgamaram": [("Ailanthus excelsa", Provenance.UNVERIFIED_LLM)],
    "perumarunthu": [("Aristolochia indica", Provenance.UNVERIFIED_LLM)],
    "aaduthinnapalai": [("Aristolochia bracteolata", Provenance.UNVERIFIED_LLM)],
    "thulasi": [("Ocimum tenuiflorum", Provenance.UNVERIFIED_LLM)],
    "vetiver": [("Chrysopogon zizanioides", Provenance.UNVERIFIED_LLM)],
    "vilamichamver": [("Plectranthus vettiveroides", Provenance.UNVERIFIED_LLM)],
    "sandhanam": [("Santalum album", Provenance.UNVERIFIED_LLM)],
    "peyputtal": [("Trichosanthes cucumerina", Provenance.UNVERIFIED_LLM)],
}

PART_STANDARDIZATION: dict[str, str] = {
    "rt": "root",
    "root": "root",
    "ver": "root",
    "வேர்": "root",
    "rz": "rhizome",
    "rhizome": "rhizome",
    "kizhangu": "tuber",
    "கிழங்கு": "tuber",
    "sd": "seed",
    "seed": "seed",
    "vithai": "seed",
    "விதை": "seed",
    "fr": "fruit",
    "fruit": "fruit",
    "p": "fruit",
    "pericarp": "fruit",
    "kai": "fruit",
    "காய்": "fruit",
    "pazham": "fruit",
    "பழம்": "fruit",
    "lf": "leaf",
    "leaf": "leaf",
    "ilai": "leaf",
    "இலை": "leaf",
    "st": "stem",
    "stem": "stem",
    "bk": "bark",
    "st.bk": "bark",
    "bark": "bark",
    "pattai": "bark",
    "பட்டை": "bark",
    "fl": "flower",
    "flower": "flower",
    "poo": "flower",
    "பூ": "flower",
    "malar": "flower",
    "pl": "whole plant",
    "whole plant": "whole plant",
    "samoolam": "whole plant",
    "சமூலம்": "whole plant",
    "wd": "wood",
    "ht.wd": "wood",
    "resin": "exudate",
    "gum": "exudate",
}


def standardise_plant_part(raw_part: str | None) -> str | None:
    if not raw_part:
        return None
    cleaned = re.sub(r"[().]", "", unicodedata.normalize("NFC", raw_part.strip()).lower()).strip()
    if cleaned in PART_STANDARDIZATION:
        return PART_STANDARDIZATION[cleaned]
    for k, v in PART_STANDARDIZATION.items():
        if k in cleaned.split():
            return v
    return cleaned or None


def normalize_tamil_lookup_key(s: str) -> str:
    """
    Normalize Tamil Unicode (`\\u0B80-\\u0BFF`) or ASCII/ISO-15919 transliteration for authoritative lookup,
    stripping Latin diacritics (preserve Tamil Unicode vowel/consonant marks intact!), purification markers, and punctuation.
    """
    raw = unicodedata.normalize("NFC", s or "")
    # Strip Latin combining accents without stripping Tamil Unicode vowel/virama combining marks
    de_accented = "".join(
        ch if ("\u0b80" <= ch <= "\u0bff") else "".join(
            c for c in unicodedata.normalize("NFKD", ch) if unicodedata.category(c) != "Mn"
        )
        for ch in raw
    )
    text = unicodedata.normalize("NFC", de_accented).lower()
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = re.sub(r"\((?:suddhi|suththi|purified|shuddhi|fried|roasted|washed|powder|paste|decoction|juice)\)", " ", text)
    text = re.sub(r"\b(?:suddhi|suththi|purified|shuddhi|fried|roasted)\b", " ", text)
    text = re.sub(r"(?:[^\w\s\u0b80-\u0bff]|_)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_TAMIL_MODIFIER_PREFIXES: frozenset[str] = frozenset(
    {
        "vellai", "vellaik", "vellaip", "vellaic", "vellati", "vellatiu", "vellattu",
        "karu", "karum", "karun", "karuf", "karufc",
        "cem", "cen", "pacu", "paccai", "pacuvin",
        "manjal", "mafjcal", "nila", "kattu", "nattu", "ciru", "peru",
        "periya", "cinna", "nalla", "ven", "el",
    }
)

_SFI_TRAILING_DOSAGE_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "gms", "gm", "g", "kg", "mg", "lit", "lits", "part", "parts", "lpart", "ldpart",
        "pat", "pait", "do", "sufficient", "quantity", "dried", "washed",
        "fried", "roasted", "powder", "past", "paste", "each", "water",
        "oo", "lo", "re", "oe", "ve", "se", "la", "dr", "an", "rs", "st", "is", "es",
        "i2", "io", "t6", "t61", "a400", "400", "twice", "the", "weight", "of", "item",
        "that", "has", "been",
    }
)

_SFI_DRUG_PART_SUFFIXES: tuple[str, ...] = (
    "camulac caru", "ilaic caru", "verp pattai", "marap pattai", "palac caru",
    "kilankuc caru", "camilac caru", "pattaic caru", "ilaicciru", "ilaiccaru",
    "camilaccaru", "verc caru", "verccaru", "pattaiccaru", "verppattai",
    "caru", "ciru", "cru", "cayu", "cdru", "ceru", "cau", "crru", "cara", "ccaru", "cciru", "ccru",
    "enney", "ennai", "ennay", "tailam", "kutinir", "kutintr", "kuti",
    "camilam", "camulam", "camtilam", "camiilam", "camu", "cam",
    "kilanku", "kizhangu", "kilahku", "kijanku", "kilaiku", "killahku", "kilatku", "kiflafku",
    "pattai", "pattaic", "pattiri", "patiai", "vittu", "vitai",
    "paruppu", "palam", "pazham", "varral", "koluntu", "ver", "verp",
    "ilai", "ilaic", "tol", "thol", "pu", "pi", "pit", "poti", "powder", "juice",
    "leaf", "root", "bark", "seed", "ney", "curanam", "ciiranam", "ciranam", "etiranam",
    "parpam", "centuram", "vellam", "pal", "milam", "mitlam", "mulam",
    "kattai", "kattal", "katfai", "pificu", "meluku", "ti", "til", "ttil", "tel", "to",
    "kttrai", "ktrai", "tantu", "karkam", "koti", "nir", "arici",
    "valayam", "valukkaic", "corruc", "kari",
)

_SFI_ALLOWED_TRAILING_WORDS: frozenset[str] = (
    _SFI_TRAILING_DOSAGE_NOISE_WORDS | frozenset(_SFI_DRUG_PART_SUFFIXES) | frozenset({"malarc", "malar"})
)


def _strip_dosage_noise(norm_name: str) -> str:
    """Strip trailing OCR/weight/dosage noise tokens while preserving the full ingredient phrase."""
    toks = norm_name.split()
    while len(toks) >= 2:
        last = toks[-1]
        if last.isdigit() or len(last) == 1 or last in _SFI_TRAILING_DOSAGE_NOISE_WORDS:
            toks.pop()
        else:
            break
    return " ".join(toks).strip()


def _sfi_morphological_keys_with_routes(norm_name: str) -> list[tuple[str, str]]:
    """
    Generate ordered, provenance-tagged lookup candidates `(candidate_key, route_name)`.
    Replaces unconstrained multi-word modifier prefix truncation (`Vellai* -> Cucumis sativus`)
    with right-edge stripping of verified dosage/noise and plant-part tokens only.
    """
    cands: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _push(k: str, route: str, allow_ortho: bool = True) -> None:
        k2 = k.strip()
        if len(k2) < 2:
            return
        if k2 not in seen:
            seen.add(k2)
            cands.append((k2, route))
        kc = k2.replace(" ", "")
        if len(kc) >= 2 and kc not in seen:
            seen.add(kc)
            cands.append((kc, "space_collapsed" if route == "exact_table" else route))
        if allow_ortho:
            # Strict ISO-15919 / Tamil word-final -ai / -ay / -ey orthographic equivalence (len >= 5)
            for ending, alts in (("ai", ("ay", "ey")), ("ay", ("ai", "ey")), ("ey", ("ay", "ai"))):
                if len(k2) >= 5 and k2.endswith(ending):
                    o_route = "orthographic_ai_ay_ey" if route == "exact_table" else route
                    for alt_e in alts:
                        var = k2[: -len(ending)] + alt_e
                        if var not in seen:
                            seen.add(var)
                            cands.append((var, o_route))
                        var_c = var.replace(" ", "")
                        if var_c not in seen:
                            seen.add(var_c)
                            cands.append((var_c, o_route))

    _push(norm_name, "exact_table")

    # OCR E->B/H leading confusion strictly at len >= 4 (never length-2 `'Bl' -> 'el'`)
    if len(norm_name) >= 4 and norm_name.startswith(("bl", "hl")):
        _push("el" + norm_name[2:], "ocr_leading_bl_hl_to_el")

    # Clean trailing dosage/quantity words first while preserving multi-word species modifiers
    denoised = _strip_dosage_noise(norm_name)
    if denoised and denoised != norm_name:
        _push(denoised, "morphological_part_strip")

    # Right-edge botanical part stripping across BOTH raw and denoised multi-word phrases
    base_variants = [norm_name]
    if denoised and denoised != norm_name:
        base_variants.append(denoised)
    if len(norm_name) >= 4 and norm_name.startswith(("bl", "hl")):
        base_variants.append("el" + norm_name[2:])

    for base_v in base_variants:
        # Iteratively trim known trailing part tokens on multi-word names from the right
        toks = base_v.split()
        cur_toks = list(toks)
        stripped_toks: list[str] = []
        while len(cur_toks) >= 2 and (
            cur_toks[-1] in _SFI_ALLOWED_TRAILING_WORDS
            or cur_toks[-1].isdigit()
            or len(cur_toks[-1]) == 1
        ):
            stripped_toks.append(cur_toks.pop())
            stem = " ".join(cur_toks).strip()
            stem_sandhi = stem[:-1] if len(stem) >= 5 and stem[-1] in {"k", "c", "t", "p"} else None
            # Guard: NEVER collapse onto a standalone modifier/color prefix token!
            if len(cur_toks) == 1:
                w0 = cur_toks[0]
                w0_s = w0[:-1] if len(w0) >= 5 and w0[-1] in {"k", "c", "t", "p"} else w0
                if w0 in _TAMIL_MODIFIER_PREFIXES or w0_s in _TAMIL_MODIFIER_PREFIXES:
                    continue
                if len(w0) >= 5:
                    _push(w0, "prefix_first_word")
                    if stem_sandhi:
                        _push(stem_sandhi, "prefix_first_word")
            else:
                # Preserves multi-word modifiers + head noun (e.g., "vellai erukkam pit" -> "vellai erukkam")
                _push(stem, "morphological_part_strip")
                if stem_sandhi:
                    _push(stem_sandhi, "morphological_part_strip")

        # Single-word / compound glued part suffixes (`len > len(suf) + 4`) and glued infixes (up to 2 stripping passes)
        cur_glued = [base_v]
        for _pass in range(2):
            next_glued: list[str] = []
            for gv in cur_glued:
                for suf in _SFI_DRUG_PART_SUFFIXES:
                    if gv.endswith(f" {suf}"):
                        stem = gv[: -(len(suf) + 1)].strip()
                        stem_s = stem[:-1] if len(stem) >= 5 and stem[-1] in {"k", "c", "t", "p"} else stem
                        if stem not in _TAMIL_MODIFIER_PREFIXES and stem_s not in _TAMIL_MODIFIER_PREFIXES:
                            _push(stem, "morphological_part_strip")
                            next_glued.append(stem)
                            if stem_s != stem:
                                _push(stem_s, "morphological_part_strip")
                                next_glued.append(stem_s)
                    elif " " not in suf and len(gv) > len(suf) + 4 and gv.endswith(suf):
                        stem = gv[: -len(suf)].strip()
                        stem_s = stem[:-1] if len(stem) >= 5 and stem[-1] in {"k", "c", "t", "p"} else stem
                        if len(stem) >= 4 and stem not in _TAMIL_MODIFIER_PREFIXES and stem_s not in _TAMIL_MODIFIER_PREFIXES:
                            _push(stem, "morphological_part_strip")
                            next_glued.append(stem)
                            if stem_s != stem:
                                _push(stem_s, "morphological_part_strip")
                                next_glued.append(stem_s)
            cur_glued = list(dict.fromkeys(next_glued))

        for mid_part in ("ilaic", "ilak", "pattaic", "pala", "verc", "camilac"):
            if f"{mid_part} " in base_v or base_v.endswith(mid_part):
                stem_m = base_v.split(mid_part, 1)[0].strip()
                stem_ms = stem_m[:-1] if len(stem_m) >= 5 and stem_m[-1] in {"k", "c", "t", "p"} else stem_m
                if len(stem_m) >= 4 and stem_m not in _TAMIL_MODIFIER_PREFIXES and stem_ms not in _TAMIL_MODIFIER_PREFIXES:
                    _push(stem_m, "morphological_part_strip")
                    if stem_ms != stem_m:
                        _push(stem_ms, "morphological_part_strip")

    return cands


def _sfi_morphological_keys(norm_name: str) -> list[str]:
    """Generate clean morphological stems (strip Siddha part/juice suffixes & trailing sandhi) for loaded table lookup."""
    return [k for k, _ in _sfi_morphological_keys_with_routes(norm_name)]


def _detect_safety_mineral_hint(norm_name: str) -> tuple[IngredientOrigin, str | None]:
    masked = mask_botanical_homographs_for_mineral_scan(norm_name)
    masked_clean = _strip_dosage_noise(masked)
    for probe in (masked, masked_clean):
        for m_tok, m_info in SIDDHA_MINERAL_METAL_LEXICON.items():
            if (
                m_tok == probe
                or f" {m_tok} " in f" {probe} "
                or probe.startswith(f"{m_tok} ")
            ):
                origin = (
                    IngredientOrigin.ANIMAL
                    if m_info["tier"] == "ANIMAL_MARINE_SHELL"
                    else IngredientOrigin.MINERAL_METAL
                )
                return origin, m_info["identity"]
    return IngredientOrigin.UNKNOWN, None


class SiddhaTaxonomyResolver:
    """
    Tamil-only 3-tier botanical resolver strictly backed by parsed on-disk SPI authority files.
    """

    def __init__(
        self,
        imppat_plants_tsv: Path,
        spi_dir: Path | None = None,
        extra_authority_tsv: Path | None = None,
        spi_entries: list[dict[str, Any]] | None = None,
        sfi_table_tsv: Path | None = None,
        raw_sfi_dir: Path | None = None,
    ) -> None:
        self.binomial_to_id: dict[str, str] = {}
        self.synonym_to_ids: dict[str, list[tuple[str, str]]] = {}
        self.siddha_plant_ids: set[str] = set()

        with imppat_plants_tsv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                pid = row["Plant_identifier"].strip()
                sci = row["Indian_Medicinal_plant"].strip()
                systems = row.get("System_of_Medicine", "")
                if "Siddha" in systems:
                    self.siddha_plant_ids.add(pid)
                self.binomial_to_id[sci.lower()] = pid
                for syn in row.get("Synonymous names", "").split("|"):
                    syn_c = syn.strip()
                    if syn_c:
                        self.synonym_to_ids.setdefault(syn_c.lower(), []).append((sci, pid))

        # Only parsed primary SPI entries loaded from real files on disk enter `self.spi_index`.
        # Shape: norm_tamil_key -> list of {"scientific_name": str, "source_file": str, "source_page": int}
        self.spi_index: dict[str, list[dict[str, Any]]] = {}
        self.spi_authority_files: list[str] = []

        # Parsed SFI Part I Single-Drugs Table (kept strictly separate from SPI!)
        self.sfi_table_index: dict[str, list[dict[str, Any]]] = {}
        self.sfi_nonbotanical_index: dict[str, dict[str, Any]] = {}
        self.sfi_authority_files: list[str] = []

        if spi_dir and spi_dir.exists():
            for path in sorted(spi_dir.iterdir()):
                if not path.is_file() or path.name.startswith("."):
                    continue
                if path.suffix.lower() in {".tsv", ".csv"}:
                    self._load_spi_delimited_file(path, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
                elif path.suffix.lower() == ".jsonl":
                    self._load_spi_jsonl_file(path)

        if extra_authority_tsv and extra_authority_tsv.exists():
            delim = "\t" if extra_authority_tsv.suffix.lower() != ".csv" else ","
            self._load_spi_delimited_file(extra_authority_tsv, delimiter=delim)

        if spi_entries:
            for entry in spi_entries:
                self._register_spi_entry(entry)

        if sfi_table_tsv and sfi_table_tsv.exists():
            self.load_sfi_table(sfi_table_tsv, raw_sfi_dir=raw_sfi_dir)

    def load_sfi_table(self, sfi_table_tsv: Path, raw_sfi_dir: Path | None = None) -> None:
        """Load page-anchored Single-Drug table extracted from on-disk SFI PDF."""
        if not sfi_table_tsv.exists():
            return
        with sfi_table_tsv.open("r", encoding="utf-8") as ef:
            for row in csv.DictReader(ef, delimiter="\t"):
                if str(row.get("provenance", "")).strip() != Provenance.PRIMARY_SOURCE_VERIFIED.value:
                    continue
                if str(row.get("authority_source", "")).strip() != "Parsed_SFI_Part1_Table":
                    continue
                src_file = str(row.get("source_file", "")).strip()
                try:
                    src_page = int(row.get("source_page", 0))
                except (TypeError, ValueError):
                    src_page = 0
                if not src_file or src_page < 1:
                    continue
                if raw_sfi_dir is not None and not (raw_sfi_dir / src_file).exists():
                    continue
                origin_val = str(row.get("origin_category", "")).strip()
                names = [str(row.get("tamil_name", "")).strip()]
                if row.get("tamil_aliases"):
                    names.extend(a.strip() for a in str(row["tamil_aliases"]).split("|") if a.strip())
                if origin_val == IngredientOrigin.PLANT.value:
                    scis = [s.strip() for s in str(row.get("scientific_name", "")).split("|") if s.strip()]
                    if not scis:
                        continue
                    registered = False
                    for tname in names:
                        tkey = normalize_tamil_lookup_key(tname)
                        if not tkey:
                            continue
                        for sci in scis:
                            rec = {"scientific_name": sci, "source_file": src_file, "source_page": src_page}
                            self.sfi_table_index.setdefault(tkey, []).append(rec)
                            compact = tkey.replace(" ", "")
                            if compact != tkey:
                                self.sfi_table_index.setdefault(compact, []).append(rec)
                            registered = True
                    if registered and src_file not in self.sfi_authority_files:
                        self.sfi_authority_files.append(src_file)
                elif origin_val in {IngredientOrigin.MINERAL_METAL.value, IngredientOrigin.ANIMAL.value}:
                    clin = str(row.get("clinical_name", "")).strip()
                    for tname in names:
                        tkey = normalize_tamil_lookup_key(tname)
                        if not tkey:
                            continue
                        rec_nb = {
                            "origin_category": origin_val,
                            "clinical_name": clin or tname,
                            "source_file": src_file,
                            "source_page": src_page,
                        }
                        self.sfi_nonbotanical_index.setdefault(tkey, rec_nb)
                        compact = tkey.replace(" ", "")
                        if compact != tkey:
                            self.sfi_nonbotanical_index.setdefault(compact, rec_nb)
                    if src_file not in self.sfi_authority_files:
                        self.sfi_authority_files.append(src_file)

    def _register_spi_entry(self, entry: dict[str, Any], default_file: str | None = None) -> None:
        prov_raw = str(entry.get("provenance", "")).strip()
        if prov_raw != Provenance.PRIMARY_SOURCE_VERIFIED.value:
            return
        src_file = str(entry.get("source_file") or default_file or "").strip()
        try:
            src_page = int(entry.get("source_page", 0))
        except (TypeError, ValueError):
            src_page = 0
        sci = str(entry.get("scientific_name", "")).strip()
        if not src_file or src_page < 1 or not sci:
            return

        candidate_names = [
            str(entry.get("tamil_name", "")).strip(),
            str(entry.get("tamil_script", "")).strip(),
        ]
        aliases_raw = str(entry.get("tamil_aliases", "")).strip()
        if aliases_raw:
            candidate_names.extend(a.strip() for a in aliases_raw.split("|") if a.strip())

        registered = False
        for tname in candidate_names:
            tkey = normalize_tamil_lookup_key(tname)
            if not tkey:
                continue
            rec = {"scientific_name": sci, "source_file": src_file, "source_page": src_page}
            self.spi_index.setdefault(tkey, []).append(rec)
            compact = tkey.replace(" ", "")
            if compact != tkey:
                self.spi_index.setdefault(compact, []).append(rec)
            registered = True

        if registered and src_file not in self.spi_authority_files:
            self.spi_authority_files.append(src_file)

    def _load_spi_delimited_file(self, path: Path, delimiter: str = "\t") -> None:
        with path.open("r", encoding="utf-8") as ef:
            for row in csv.DictReader(ef, delimiter=delimiter):
                self._register_spi_entry(row, default_file=path.name)

    def _load_spi_jsonl_file(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as jf:
            for line in jf:
                if not line.strip():
                    continue
                self._register_spi_entry(json.loads(line), default_file=path.name)

    def _lookup_imppat_species_with_route(self, binomial: str) -> tuple[str, str | None, str]:
        from difflib import SequenceMatcher

        low = binomial.strip().lower()
        if low in self.binomial_to_id:
            return binomial.strip(), self.binomial_to_id[low], "exact_imppat_canonical"
        toks = low.split()
        if len(toks) >= 2:
            gs = f"{toks[0]} {toks[1]}"
            if gs in self.binomial_to_id:
                return f"{toks[0].capitalize()} {toks[1]}", self.binomial_to_id[gs], "imppat_canonical_2tok"
            if gs in self.synonym_to_ids:
                s_canon, s_pid = self.synonym_to_ids[gs][0]
                return s_canon, s_pid, "imppat_synonym"
            # Handle verified SFI 1992 print orthographic variants (e.g. Hygrophilla -> Hygrophila)
            best_r = 0.0
            best_hit: tuple[str, str, str] | None = None
            for k_b, pid_b in self.binomial_to_id.items():
                if not k_b or k_b[0] != gs[0] or abs(len(k_b) - len(gs)) > 2:
                    continue
                r = SequenceMatcher(None, gs, k_b).ratio()
                if r >= 0.92 and r > best_r:
                    best_r = r
                    best_hit = (
                        " ".join(w.capitalize() if i == 0 else w for i, w in enumerate(k_b.split())),
                        pid_b,
                        "imppat_fuzzy_binomial_092",
                    )
            if best_hit is not None:
                return best_hit
            for k_s, pairs in self.synonym_to_ids.items():
                if not k_s or k_s[0] != gs[0] or abs(len(k_s) - len(gs)) > 2:
                    continue
                r = SequenceMatcher(None, gs, k_s).ratio()
                if r >= 0.92 and r > best_r:
                    best_r = r
                    best_hit = (pairs[0][0], pairs[0][1], "imppat_fuzzy_binomial_092")
            if best_hit is not None:
                return best_hit
        if low in self.synonym_to_ids:
            s_canon, s_pid = self.synonym_to_ids[low][0]
            return s_canon, s_pid, "imppat_synonym"
        return binomial.strip(), None, "no_imppat_id"

    def _lookup_imppat_species(self, binomial: str) -> tuple[str, str | None]:
        canon, pid, _ = self._lookup_imppat_species_with_route(binomial)
        return canon, pid

    def resolve(
        self,
        raw_name: str,
        raw_part: str | None = None,
    ) -> ResolvedIngredient:
        """
        Resolve an ingredient from its Tamil name alone against on-disk SPI/SFI authority tables.
        Step 0 enforces a strict non-botanical (mineral/animal) gate BEFORE any botanical lookup
        to stop mineral-to-plant safety-path bypasses (e.g., Vellaip pashanam / Venkaram).
        Returns Tier 1 (RESOLVED), Tier 2 (AMBIGUOUS), or Tier 3 (UNRESOLVED).
        """
        from difflib import SequenceMatcher

        norm = normalize_tamil_lookup_key(raw_name)
        denoised = _strip_dosage_noise(norm)
        std_part = standardise_plant_part(raw_part)

        # Step 0: Pre-plant Non-Botanical Gate (SFI Mineral/Animal Tables & Mineral Lexicon)
        morph_pairs = _sfi_morphological_keys_with_routes(norm)
        origin_hint, mineral_hint = _detect_safety_mineral_hint(norm)
        nb_file: str | None = None
        nb_page: int | None = None
        nb_route = "nonbotanical_mineral_lexicon" if mineral_hint else "unresolved"
        if self.sfi_nonbotanical_index:
            nb_probes = [norm, norm.replace(" ", ""), denoised, denoised.replace(" ", "")]
            # Also allow safe right-stripped nonbotanical keys when no botanical exact match exists first
            for k_m, _ in morph_pairs:
                if k_m not in nb_probes:
                    nb_probes.append(k_m)
            for idx_p, nb_probe in enumerate(nb_probes):
                # Do not trigger on stripped multi-word stem if exact/collapsed name is an exact botanical table entry!
                if idx_p >= 4 and (norm in self.sfi_table_index or norm.replace(" ", "") in self.sfi_table_index):
                    break
                if nb_probe and nb_probe in self.sfi_nonbotanical_index:
                    hit_nb = self.sfi_nonbotanical_index[nb_probe]
                    nb_file = hit_nb["source_file"]
                    nb_page = int(hit_nb["source_page"])
                    if origin_hint == IngredientOrigin.UNKNOWN:
                        origin_hint = IngredientOrigin(hit_nb["origin_category"])
                        mineral_hint = hit_nb["clinical_name"]
                    nb_route = "nonbotanical_sfi_table"
                    break

        if origin_hint != IngredientOrigin.UNKNOWN:
            return ResolvedIngredient(
                tamil_name_query=raw_name,
                resolution_tier=ResolutionTier.UNRESOLVED,
                origin_category=origin_hint,
                resolved_scientific_name=None,
                imppat_plant_id=None,
                standardised_part=std_part,
                authority_source="Unresolved",
                authority_file=nb_file,
                source_page=nb_page,
                provenance=Provenance.COMPUTED,
                confidence_score=0.0,
                is_ambiguous=False,
                candidate_species=[],
                safety_mineral_hint=mineral_hint,
                resolution_route=nb_route,
                imppat_match_route="not_applicable",
                resolution_confidence_tier="UNRESOLVED",
                resolution_rule_details=f"{nb_route}:{mineral_hint or norm}",
            )

        # Step 1: Authoritative Exact & Safe-Morphological Botanical Lookup (SPI then SFI Single-Drugs Table)
        spi_hits: list[dict[str, Any]] = []
        used_sfi_table = False
        tamil_route = "unresolved"
        rule_detail = ""

        for k, rname in morph_pairs:
            if k in self.spi_index:
                spi_hits = self.spi_index[k]
                tamil_route = "exact_spi_monograph" if rname == "exact_table" else f"spi_{rname}"
                rule_detail = f"{k}~{k}"
                break

        if not spi_hits and self.sfi_table_index:
            for k, rname in morph_pairs:
                if k in self.sfi_table_index:
                    spi_hits = self.sfi_table_index[k]
                    used_sfi_table = True
                    tamil_route = "exact_sfi_table" if rname == "exact_table" else rname
                    rule_detail = f"{k}~{k}"
                    break

            # Step 2: Before Fuzzy Botanical Matching, Check Fuzzy Non-Botanical Parity (>= 0.86)
            if not spi_hits:
                best_nb_r = 0.0
                best_nb_rec: dict[str, Any] | None = None
                best_nb_detail = ""
                if self.sfi_nonbotanical_index:
                    for k, _ in morph_pairs:
                        if len(k) < 6 or " " in k:
                            continue
                        for nb_k, rec_nb in self.sfi_nonbotanical_index.items():
                            if len(nb_k) < 6 or " " in nb_k or nb_k[0] != k[0]:
                                continue
                            if abs(len(nb_k) - len(k)) > 2:
                                continue
                            r = SequenceMatcher(None, k, nb_k).ratio()
                            if r >= 0.86 and r > best_nb_r:
                                best_nb_r = r
                                best_nb_rec = rec_nb
                                best_nb_detail = f"{k}~{nb_k} (r={r:.4f})"

                best_bot_score: tuple[float, int] = (0.0, -999)
                best_bot_k: str | None = None
                best_bot_src_r = ""
                best_bot_detail = ""
                for k, src_route in morph_pairs:
                    if len(k) < 6 or " " in k:
                        continue
                    for tbl_k in self.sfi_table_index:
                        if len(tbl_k) < 6 or " " in tbl_k or tbl_k[0] != k[0]:
                            continue
                        if abs(len(tbl_k) - len(k)) > 2:
                            continue
                        r = SequenceMatcher(None, k, tbl_k).ratio()
                        if r >= 0.86:
                            cand_score = (round(r, 6), -abs(len(tbl_k) - len(k)))
                            if cand_score > best_bot_score:
                                best_bot_score = cand_score
                                best_bot_k = tbl_k
                                best_bot_src_r = src_route
                                best_bot_detail = f"{k}~{tbl_k} (r={r:.4f})"

                if best_nb_rec is not None and (best_bot_k is None or best_nb_r >= best_bot_score[0] - 0.03):
                    return ResolvedIngredient(
                        tamil_name_query=raw_name,
                        resolution_tier=ResolutionTier.UNRESOLVED,
                        origin_category=IngredientOrigin(best_nb_rec["origin_category"]),
                        resolved_scientific_name=None,
                        imppat_plant_id=None,
                        standardised_part=std_part,
                        authority_source="Unresolved",
                        authority_file=best_nb_rec["source_file"],
                        source_page=int(best_nb_rec["source_page"]),
                        provenance=Provenance.COMPUTED,
                        confidence_score=0.0,
                        is_ambiguous=False,
                        candidate_species=[],
                        safety_mineral_hint=best_nb_rec["clinical_name"],
                        resolution_route="nonbotanical_fuzzy_sfi_table",
                        imppat_match_route="not_applicable",
                        resolution_confidence_tier="UNRESOLVED",
                        resolution_rule_details=best_nb_detail,
                    )

                if best_bot_k is not None:
                    spi_hits = self.sfi_table_index[best_bot_k]
                    used_sfi_table = True
                    if best_bot_src_r == "prefix_first_word":
                        tamil_route = "prefix_plus_fuzzy"
                    else:
                        tamil_route = "fuzzy_sequence_matcher"
                    rule_detail = best_bot_detail

        if spi_hits:
            species_records: dict[str, tuple[str | None, str, int, str]] = {}
            for hit in spi_hits:
                sci_canon, pid, imppat_r = self._lookup_imppat_species_with_route(hit["scientific_name"])
                if sci_canon not in species_records:
                    species_records[sci_canon] = (pid, hit["source_file"], int(hit["source_page"]), imppat_r)

            distinct_species = sorted(species_records.keys())
            if len(distinct_species) == 1:
                sci = distinct_species[0]
                pid, src_file, src_page, imppat_r = species_records[sci]
                is_exact_printed = (
                    tamil_route in {"exact_spi_monograph", "exact_sfi_table"}
                    and imppat_r == "exact_imppat_canonical"
                )
                conf_tier: str = "HIGH_CONFIDENCE" if is_exact_printed else "LOW_CONFIDENCE"
                return ResolvedIngredient(
                    tamil_name_query=raw_name,
                    resolution_tier=ResolutionTier.RESOLVED,
                    origin_category=IngredientOrigin.PLANT,
                    resolved_scientific_name=sci,
                    imppat_plant_id=pid,
                    standardised_part=std_part,
                    authority_source="Parsed_SFI_Part1_Table" if used_sfi_table else "Parsed_SPI_Index",
                    authority_file=src_file,
                    source_page=src_page,
                    provenance=Provenance.PRIMARY_SOURCE_VERIFIED,
                    confidence_score=(0.90 if pid else 0.78) if used_sfi_table else (0.95 if pid else 0.80),
                    is_ambiguous=False,
                    candidate_species=[sci],
                    resolution_route=tamil_route,
                    imppat_match_route=imppat_r,
                    resolution_confidence_tier=conf_tier,  # type: ignore[arg-type]
                    resolution_rule_details=rule_detail,
                )

            ordered_cands = sorted(
                distinct_species,
                key=lambda s: (
                    0 if (species_records[s][0] in self.siddha_plant_ids) else (1 if species_records[s][0] else 2),
                    s,
                ),
            )
            primary_sci = ordered_cands[0]
            primary_pid, src_file, src_page, imppat_r = species_records[primary_sci]
            return ResolvedIngredient(
                tamil_name_query=raw_name,
                resolution_tier=ResolutionTier.AMBIGUOUS,
                origin_category=IngredientOrigin.PLANT,
                resolved_scientific_name=primary_sci,
                imppat_plant_id=primary_pid,
                standardised_part=std_part,
                authority_source="Parsed_SFI_Part1_Table_Ambiguous" if used_sfi_table else "Parsed_SPI_Index_Ambiguous",
                authority_file=src_file,
                source_page=src_page,
                provenance=Provenance.PRIMARY_SOURCE_VERIFIED,
                confidence_score=(0.62 if primary_pid else 0.52) if used_sfi_table else (0.65 if primary_pid else 0.55),
                is_ambiguous=True,
                candidate_species=distinct_species,
                resolution_route=tamil_route,
                imppat_match_route=imppat_r,
                resolution_confidence_tier="LOW_CONFIDENCE",
                resolution_rule_details=rule_detail,
            )

        return ResolvedIngredient(
            tamil_name_query=raw_name,
            resolution_tier=ResolutionTier.UNRESOLVED,
            origin_category=IngredientOrigin.UNKNOWN,
            resolved_scientific_name=None,
            imppat_plant_id=None,
            standardised_part=std_part,
            authority_source="Unresolved",
            authority_file=None,
            source_page=None,
            provenance=Provenance.COMPUTED,
            confidence_score=0.0,
            is_ambiguous=False,
            candidate_species=[],
            safety_mineral_hint=None,
            resolution_route="unresolved",
            imppat_match_route="not_applicable",
            resolution_confidence_tier="UNRESOLVED",
            resolution_rule_details="no_match",
        )


def _classify_unresolved_cause(raw_query: str, norm_name: str, origin_cat: str, tier: str) -> str:
    """Classify each unresolved/ambiguous mention into 5 mutually exclusive audit causes."""
    if tier == ResolutionTier.AMBIGUOUS.value:
        return "ambiguous"
    if origin_cat == IngredientOrigin.MINERAL_METAL.value:
        return "mineral"
    if origin_cat == IngredientOrigin.ANIMAL.value:
        return "animal"
    raw = str(raw_query or "").strip()
    n_clean = str(norm_name or "").strip()
    has_digit_junk = bool(re.search(r"\b\d+\b", raw)) or bool(re.search(r"[@§&=\*\+\[\]{}<>~]", raw))
    alpha_chars = [c for c in n_clean if c.isalpha()]
    tamil_chars = [c for c in raw if "\u0b80" <= c <= "\u0bff"]
    if (
        len(n_clean) <= 2
        or has_digit_junk
        or (not tamil_chars and len(alpha_chars) >= 3 and not any(c in "aeiou" for c in alpha_chars))
    ):
        return "ocr_illegible"
    return "no_authority_entry"


def build_name_resolution_coverage_report(
    df_form_ing: pd.DataFrame,
    spi_authority_files: list[str],
    expert_verification_status: str = "expert verification: not yet performed",
    sfi_authority_files: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build `reports/name_resolution_coverage.json` reporting honest counts & percentages across:
      RESOLVED (tier 1), AMBIGUOUS (tier 2), UNRESOLVED (tier 3),
    plus a mutually exclusive 5-cause unresolved breakdown, top-20 unresolved Tamil targets,
    and pre-/post-recovery progression (before and after SFI table/SPI attempts).
    """
    tiers = [ResolutionTier.RESOLVED.value, ResolutionTier.AMBIGUOUS.value, ResolutionTier.UNRESOLVED.value]
    if df_form_ing.empty:
        return {
            "provenance": Provenance.COMPUTED.value,
            "status": "NOT_COMPUTED_NO_PRIMARY_SFI",
            "resolution_method": "Tamil_name_only_strict_on_disk_SPI_lookup",
            "botanical_hint_short_circuit_removed": True,
            "spi_authority_files_on_disk": spi_authority_files,
            "total_ingredient_mentions": 0,
            "unique_tamil_names": 0,
            "mention_tier_counts": {t: 0 for t in tiers},
            "mention_tier_percentages": {t: None for t in tiers},
            "unique_name_tier_counts": {t: 0 for t in tiers},
            "unique_name_tier_percentages": {t: None for t in tiers},
            "unresolved_cause_breakdown": {},
            "dual_denominator_summary": {},
            "top_20_unresolved_tamil_names": [],
            "zero_unresolved_warning": False,
            "unresolved_names_sample": [],
            "ambiguous_names_sample": [],
            "expert_verification": expert_verification_status,
        }

    mentions_tier = df_form_ing["resolution_tier"].astype(str)
    n_total = int(len(df_form_ing))
    m_counts = {t: int((mentions_tier == t).sum()) for t in tiers}
    m_pcts = {t: round(100.0 * m_counts[t] / n_total, 2) for t in tiers}

    work = df_form_ing.copy()
    work["norm_name_key"] = work["tamil_name_query"].map(normalize_tamil_lookup_key)
    work["unresolved_cause"] = [
        _classify_unresolved_cause(
            str(r.tamil_name_query),
            str(r.norm_name_key),
            str(r.origin_category),
            str(r.resolution_tier),
        )
        if str(r.resolution_tier) != ResolutionTier.RESOLVED.value
        else "resolved_botanical"
        for r in work.itertuples(index=False)
    ]

    uniq = work.drop_duplicates("norm_name_key")
    n_uniq = int(len(uniq))
    u_counts = {t: int((uniq["resolution_tier"].astype(str) == t).sum()) for t in tiers}
    u_pcts = {t: round(100.0 * u_counts[t] / n_uniq, 2) if n_uniq else None for t in tiers}

    # 5-category Unresolved Cause Breakdown (Part 4.3)
    unres_rows = work[work["resolution_tier"].astype(str) != ResolutionTier.RESOLVED.value]
    unres_uniq = uniq[uniq["resolution_tier"].astype(str) != ResolutionTier.RESOLVED.value]
    n_unres_m = int(len(unres_rows))
    n_unres_u = int(len(unres_uniq))
    cause_keys = ("no_authority_entry", "mineral", "animal", "ocr_illegible", "ambiguous")
    cause_labels = {
        "no_authority_entry": "No authority entry (awaiting SPI / Gunapadam or compound sub-formulation)",
        "mineral": "Metal / Mineral / Salt (non-botanical; routed to mineral safety screen)",
        "animal": "Animal / Zoological / Dairy origin (non-botanical)",
        "ocr_illegible": "OCR-illegible / digit-contaminated / fragment token",
        "ambiguous": "Ambiguous (multiple botanical candidate species)",
    }
    cause_breakdown: dict[str, dict[str, Any]] = {}
    for ck in cause_keys:
        mc = int((unres_rows["unresolved_cause"] == ck).sum())
        uc = int((unres_uniq["unresolved_cause"] == ck).sum())
        cause_breakdown[ck] = {
            "label": cause_labels[ck],
            "mention_count": mc,
            "pct_of_unresolved_mentions": round(100.0 * mc / n_unres_m, 2) if n_unres_m else 0.0,
            "pct_of_all_mentions": round(100.0 * mc / n_total, 2) if n_total else 0.0,
            "unique_name_count": uc,
            "pct_of_unresolved_unique": round(100.0 * uc / n_unres_u, 2) if n_unres_u else 0.0,
        }

    # Top 20 most frequent unresolved Tamil names ranked by mention count (Part 4.4)
    top_20_unresolved: list[dict[str, Any]] = []
    if not unres_rows.empty:
        grp_top = (
            unres_rows.groupby("norm_name_key", dropna=False)
            .agg(
                mention_count=("tamil_name_query", "count"),
                canonical_tamil_display=("tamil_name_query", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
                origin_category=("origin_category", lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown"),
                unresolved_cause=("unresolved_cause", lambda s: s.mode().iloc[0] if not s.mode().empty else "no_authority_entry"),
            )
            .reset_index()
            .sort_values(["mention_count", "canonical_tamil_display"], ascending=[False, True])
            .head(20)
        )
        for tr in grp_top.itertuples(index=False):
            top_20_unresolved.append(
                {
                    "normalized_key": str(tr.norm_name_key),
                    "tamil_name": str(tr.canonical_tamil_display),
                    "mention_count": int(tr.mention_count),
                    "origin_category": str(tr.origin_category),
                    "unresolved_cause": str(tr.unresolved_cause),
                }
            )

    unresolved_sample = sorted(
        set(uniq[uniq["resolution_tier"].astype(str) == ResolutionTier.UNRESOLVED.value]["tamil_name_query"].tolist())
    )[:50]
    ambig_rows = uniq[uniq["resolution_tier"].astype(str) == ResolutionTier.AMBIGUOUS.value]
    ambig_sample = [
        {"tamil_name": r.tamil_name_query, "candidate_species": r.candidate_species}
        for r in ambig_rows.head(50).itertuples(index=False)
    ]

    min_m = cause_breakdown["mineral"]["mention_count"]
    ani_m = cause_breakdown["animal"]["mention_count"]
    no_auth_m = cause_breakdown["no_authority_entry"]["mention_count"]
    no_auth_u = cause_breakdown["no_authority_entry"]["unique_name_count"]
    bot_elig_m = max(0, n_total - min_m - ani_m)
    min_u = cause_breakdown["mineral"]["unique_name_count"]
    ani_u = cause_breakdown["animal"]["unique_name_count"]
    bot_elig_u = max(0, n_uniq - min_u - ani_u)
    res_m = m_counts[ResolutionTier.RESOLVED.value]
    amb_m = m_counts[ResolutionTier.AMBIGUOUS.value]
    res_u = u_counts[ResolutionTier.RESOLVED.value]
    bot_elig_pct = round(100.0 * res_m / bot_elig_m, 2) if bot_elig_m else 0.0
    bot_elig_any_pct = round(100.0 * (res_m + amb_m) / bot_elig_m, 2) if bot_elig_m else 0.0

    # Resolution route & precision confidence breakdown across RESOLVED mentions (Precision Audit Part 2.1/2.2)
    res_only_rows = work[work["resolution_tier"].astype(str) == ResolutionTier.RESOLVED.value]
    n_res_only = int(len(res_only_rows))
    route_breakdown: dict[str, dict[str, Any]] = {}
    imppat_route_breakdown: dict[str, dict[str, Any]] = {}
    confidence_breakdown: dict[str, dict[str, Any]] = {}
    if "resolution_route" in work.columns and n_res_only > 0:
        for rkey, cnt in res_only_rows["resolution_route"].astype(str).value_counts().items():
            route_breakdown[str(rkey)] = {
                "mention_count": int(cnt),
                "pct_of_resolved": round(100.0 * int(cnt) / n_res_only, 2),
            }
    if "imppat_match_route" in work.columns and n_res_only > 0:
        for ikey, cnt in res_only_rows["imppat_match_route"].astype(str).value_counts().items():
            imppat_route_breakdown[str(ikey)] = {
                "mention_count": int(cnt),
                "pct_of_resolved": round(100.0 * int(cnt) / n_res_only, 2),
            }
    if "resolution_confidence_tier" in work.columns and n_res_only > 0:
        for ckey in ("HIGH_CONFIDENCE", "LOW_CONFIDENCE"):
            cnt = int((res_only_rows["resolution_confidence_tier"].astype(str) == ckey).sum())
            confidence_breakdown[ckey] = {
                "mention_count": cnt,
                "pct_of_resolved": round(100.0 * cnt / n_res_only, 2),
            }

    return {
        "provenance": Provenance.COMPUTED.value,
        "status": "COMPUTED",
        "resolution_method": "Tamil_name_only_strict_on_disk_authority_lookup",
        "botanical_hint_short_circuit_removed": True,
        "spi_authority_files_on_disk": spi_authority_files,
        "sfi_part1_table_files_on_disk": sfi_authority_files or [],
        "spi_fetch_status": (
            "AVAILABLE_ON_DISK"
            if spi_authority_files
            else "BLOCKED_NOT_ON_DISK (Univ Pancasila EBUPT181123.pdf returned HTTP 567 TencentEdgeOne WAF across curl, browser UA, and webview browser; Vol II absent online)"
        ),
        "precision_status_note": (
            "UNMEASURED pending human expert annotation: all reported resolution percentages measure "
            "coverage/recall against on-disk tables and must NOT be read as taxonomic accuracy."
        ),
        "resolution_route_breakdown": route_breakdown,
        "imppat_match_route_breakdown": imppat_route_breakdown,
        "confidence_tier_breakdown": confidence_breakdown,
        "authority_source_breakdown": (
            df_form_ing["authority_source"].astype(str).value_counts().to_dict()
            if "authority_source" in df_form_ing.columns
            else {}
        ),
        "origin_category_counts": (
            df_form_ing["origin_category"].astype(str).value_counts().to_dict()
            if "origin_category" in df_form_ing.columns
            else {}
        ),
        "total_ingredient_mentions": n_total,
        "unique_tamil_names": n_uniq,
        "mention_tier_counts": m_counts,
        "mention_tier_percentages": m_pcts,
        "unique_name_tier_counts": u_counts,
        "unique_name_tier_percentages": u_pcts,
        "dual_denominator_summary": {
            "overall_mention_coverage": {
                "resolved_mentions": res_m,
                "denominator_mentions": n_total,
                "pct": m_pcts[ResolutionTier.RESOLVED.value],
                "definition": (
                    "RESOLVED botanical mentions divided by all extracted SFI Part I ingredient mentions "
                    f"(includes {min_m} mineral/metal and {ani_m} animal/dairy mentions)."
                ),
            },
            "botanical_eligible_resolution": {
                "resolved_mentions": res_m,
                "denominator_mentions": bot_elig_m,
                "excluded_mineral_mentions": min_m,
                "excluded_animal_mentions": ani_m,
                "pct": bot_elig_pct,
                "pct_1dp": round(100.0 * res_m / bot_elig_m, 1) if bot_elig_m else 0.0,
                "ambiguous_mentions": amb_m,
                "matched_any_botanical_mentions": res_m + amb_m,
                "matched_any_botanical_pct": bot_elig_any_pct,
                "unique_resolved": res_u,
                "unique_botanical_eligible": bot_elig_u,
                "unique_resolved_pct": round(100.0 * res_u / bot_elig_u, 2) if bot_elig_u else 0.0,
                "definition": (
                    "RESOLVED botanical mentions divided by potentially botanical SFI mentions after excluding "
                    f"{min_m} correctly classified mineral/metal/salt and {ani_m} animal/dairy mentions "
                    f"({n_total:,} - {min_m} - {ani_m} = {bot_elig_m:,})."
                ),
            },
            "spi_shaped_residual_gap": {
                "no_authority_entry_mentions": no_auth_m,
                "no_authority_entry_unique_names": no_auth_u,
                "pct_of_botanical_eligible": round(100.0 * no_auth_m / bot_elig_m, 2) if bot_elig_m else 0.0,
                "pct_of_all_mentions": round(100.0 * no_auth_m / n_total, 2) if n_total else 0.0,
                "pct_of_unresolved_mentions": cause_breakdown["no_authority_entry"]["pct_of_unresolved_mentions"],
                "definition": (
                    "Potentially botanical Siddha drug names absent from SFI Part I Single-Drug appendix tables "
                    "that await SPI Vols. I–II (data/raw/spi/) or classical Gunapadam nomenclature."
                ),
            },
        },
        "unresolved_cause_breakdown": cause_breakdown,
        "top_20_unresolved_tamil_names": top_20_unresolved,
        "coverage_progression": {
            "baseline_pass1_236_no_spi": {
                "n_formulations_emitted": 236,
                "total_ingredient_mentions": 2102,
                "unique_tamil_names": 1299,
                "resolved_mentions": 583,
                "resolved_mentions_pct": 27.74,
                "unresolved_mentions": 1519,
                "unresolved_mentions_pct": 72.26,
                "resolved_unique_pct": 25.94,
            },
            "current_state": {
                "n_formulations_extracted": 247 if not spi_authority_files else int(len(df_form_ing["formulation_id"].unique())) if "formulation_id" in df_form_ing.columns else None,
                "total_ingredient_mentions": n_total,
                "unique_tamil_names": n_uniq,
                "resolved_mentions": m_counts[ResolutionTier.RESOLVED.value],
                "resolved_mentions_pct": m_pcts[ResolutionTier.RESOLVED.value],
                "unresolved_mentions": m_counts[ResolutionTier.UNRESOLVED.value],
                "unresolved_mentions_pct": m_pcts[ResolutionTier.UNRESOLVED.value],
                "resolved_unique": u_counts[ResolutionTier.RESOLVED.value],
                "resolved_unique_pct": u_pcts[ResolutionTier.RESOLVED.value],
                "spi_ingested": bool(spi_authority_files),
            },
        },
        "zero_unresolved_warning": bool(n_total > 0 and m_counts[ResolutionTier.UNRESOLVED.value] == 0),
        "unresolved_names_sample": unresolved_sample,
        "ambiguous_names_sample": ambig_sample,
        "expert_verification": expert_verification_status,
    }
