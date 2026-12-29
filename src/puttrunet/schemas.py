"""Strict Pydantic data contracts for SFI extraction, taxonomic resolution, and KG entities."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Provenance(str, Enum):
    """Explicit origin classification mandatory on every PuttruNet row/record."""

    PRIMARY_SOURCE_VERIFIED = "PRIMARY_SOURCE_VERIFIED"  # read from a source document on disk
    PUBLIC_DATABASE = "PUBLIC_DATABASE"  # IMPPAT 3.0, NPACT, NCI-60, TDC, Tox21, PubMed E-utilities
    COMPUTED = "COMPUTED"  # output of code in this repo
    UNVERIFIED_LLM = "UNVERIFIED_LLM"  # typed from model memory. Suspect.


class IngredientOrigin(str, Enum):
    PLANT = "plant"
    MINERAL_METAL = "metal_or_mineral"
    ANIMAL = "animal"
    VEHICLE_EXCIPIENT = "vehicle_or_excipient"
    UNKNOWN = "unknown"


class CancerIndicationTier(str, Enum):
    TIER1_STRICT = "tier1_strict_neoplastic"
    TIER2_BROAD = "tier2_proliferative_swelling"
    NON_CANCER = "non_cancer"


class ResolutionTier(str, Enum):
    """Three-tier Tamil vernacular botanical resolution status (Part 5.2)."""

    RESOLVED = "RESOLVED"      # tier 1: exact single-species match in a parsed SPI file on disk
    AMBIGUOUS = "AMBIGUOUS"    # tier 2: multiple candidate species from parsed SPI files on disk
    UNRESOLVED = "UNRESOLVED"  # tier 3: no authoritative match on disk


def _assert_populated_fields_have_pages(
    obj: BaseModel,
    required_fields: tuple[str, ...],
    optional_fields: tuple[str, ...],
    field_pages: dict[str, int],
    model_name: str,
) -> None:
    """Enforce Part 5.1 hard invariant: every extracted field carries a valid integer source page (>= 1)."""
    for fname in required_fields:
        p = field_pages.get(fname)
        if not isinstance(p, int) or isinstance(p, bool) or p < 1:
            raise ValueError(
                f"{model_name}.{fname} was extracted without a valid integer source page number (>= 1)."
            )
    for fname in optional_fields:
        if getattr(obj, fname) is not None:
            p = field_pages.get(fname)
            if not isinstance(p, int) or isinstance(p, bool) or p < 1:
                raise ValueError(
                    f"{model_name}.{fname} is populated without a valid integer source page number (>= 1)."
                )


class FormulationMethodTags(BaseModel):
    """Descriptive preparation method tags extracted strictly from printed text (Part 5.4; never alters scores)."""

    dosage_form: str = Field(..., min_length=2)
    base_vehicle: str | None = None
    heat_involved: bool | None = None
    heat_evidence_verbatim: str | None = None
    source_page: int = Field(..., ge=1)
    field_pages: dict[str, int] = Field(...)

    @model_validator(mode="after")
    def _validate_method_field_pages(self) -> "FormulationMethodTags":
        _assert_populated_fields_have_pages(
            self,
            required_fields=("dosage_form",),
            optional_fields=("base_vehicle", "heat_involved", "heat_evidence_verbatim"),
            field_pages=self.field_pages,
            model_name="FormulationMethodTags",
        )
        return self


class SFIIngredientExtract(BaseModel):
    """Single ingredient entry extracted from a Siddha Formulary recipe with mandatory per-field page numbers."""

    tamil_name_verbatim: str = Field(..., min_length=1)
    tamil_script_verbatim: str | None = None
    botanical_name_printed: str | None = None
    part_used_verbatim: str | None = None
    quantity_verbatim: str | None = None
    origin_category: IngredientOrigin = IngredientOrigin.UNKNOWN
    suddhi_purified_mentioned: bool = False
    source_page: int = Field(..., ge=1)
    field_pages: dict[str, int] = Field(...)

    @model_validator(mode="after")
    def _validate_ingredient_field_pages(self) -> "SFIIngredientExtract":
        _assert_populated_fields_have_pages(
            self,
            required_fields=("tamil_name_verbatim",),
            optional_fields=(
                "tamil_script_verbatim",
                "botanical_name_printed",
                "part_used_verbatim",
                "quantity_verbatim",
            ),
            field_pages=self.field_pages,
            model_name="SFIIngredientExtract",
        )
        return self


class SFIFormulationExtract(BaseModel):
    """Fixed page-anchored schema enforced during extraction from primary Siddha Formulary of India books."""

    sfi_id: str = Field(..., pattern=r"^SFIVOL[12]_P\d{4}_\d{3,4}$")
    formulation_name_tamil_translit: str = Field(..., min_length=2)
    formulation_name_tamil_script: str | None = None
    dosage_category: str = Field(..., min_length=2, description="e.g., Chooranam, Mezhugu, Chendooram, Parpam")
    classical_source_text: str | None = Field(default=None, description="e.g., Agathiyar Vaithiya Rathina Churukkam")
    indications_verbatim: str = Field(..., min_length=2)
    dosage_and_adjuvant: str | None = None
    method_tags: FormulationMethodTags
    ingredients: list[SFIIngredientExtract] = Field(..., min_length=1)
    indication_tier: CancerIndicationTier = CancerIndicationTier.NON_CANCER
    matched_indication_terms: list[str] = Field(default_factory=list)
    source_file: str = Field(..., min_length=1)
    source_page: int = Field(..., ge=1)
    extraction_method: Literal["pdf_text", "tesseract_tam_eng", "tesseract_eng", "surya_ocr", "hybrid_pdf_ocr"]
    field_pages: dict[str, int] = Field(...)
    provenance: Provenance = Provenance.PRIMARY_SOURCE_VERIFIED

    @field_validator("formulation_name_tamil_translit")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return " ".join(v.split())

    @model_validator(mode="after")
    def _validate_formulation_field_pages(self) -> "SFIFormulationExtract":
        if self.provenance == Provenance.UNVERIFIED_LLM:
            raise ValueError("SFIFormulationExtract cannot carry UNVERIFIED_LLM provenance.")
        _assert_populated_fields_have_pages(
            self,
            required_fields=("formulation_name_tamil_translit", "dosage_category", "indications_verbatim", "method_tags"),
            optional_fields=("formulation_name_tamil_script", "classical_source_text", "dosage_and_adjuvant"),
            field_pages=self.field_pages,
            model_name="SFIFormulationExtract",
        )
        return self


class ResolvedIngredient(BaseModel):
    """Output of Tamil-only botanical resolution strictly anchored to on-disk SPI authority files."""

    tamil_name_query: str
    resolution_tier: ResolutionTier
    origin_category: IngredientOrigin
    resolved_scientific_name: str | None = None
    imppat_plant_id: str | None = None
    standardised_part: str | None = None
    authority_source: Literal[
        "Parsed_SPI_Index",
        "Parsed_SPI_Index_Ambiguous",
        "Parsed_SFI_Part1_Table",
        "Parsed_SFI_Part1_Table_Ambiguous",
        "Unresolved",
    ]
    authority_file: str | None = None
    source_page: int | None = None
    provenance: Provenance
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    is_ambiguous: bool = False
    candidate_species: list[str] = Field(default_factory=list)
    safety_mineral_hint: str | None = None
    resolution_route: str = "unresolved"
    imppat_match_route: str = "not_applicable"
    resolution_confidence_tier: Literal["HIGH_CONFIDENCE", "LOW_CONFIDENCE", "UNRESOLVED"] = "UNRESOLVED"
    resolution_rule_details: str | None = None

    @model_validator(mode="after")
    def _enforce_tier_provenance_contract(self) -> "ResolvedIngredient":
        if self.resolution_tier in {ResolutionTier.RESOLVED, ResolutionTier.AMBIGUOUS}:
            if self.provenance != Provenance.PRIMARY_SOURCE_VERIFIED:
                raise ValueError(
                    f"Tier {self.resolution_tier.value} resolution requires PRIMARY_SOURCE_VERIFIED provenance."
                )
            if not self.authority_file or not isinstance(self.source_page, int) or self.source_page < 1:
                raise ValueError(
                    f"Tier {self.resolution_tier.value} resolution requires an on-disk authority_file and source_page >= 1."
                )
            if self.resolution_tier == ResolutionTier.AMBIGUOUS and len(self.candidate_species) < 2:
                raise ValueError("AMBIGUOUS (tier 2) resolution must record all >=2 candidate species.")
        else:
            if self.provenance == Provenance.UNVERIFIED_LLM:
                raise ValueError("ResolvedIngredient may never return UNVERIFIED_LLM provenance.")
            if self.resolved_scientific_name is not None or self.imppat_plant_id is not None:
                raise ValueError("UNRESOLVED (tier 3) ingredient must not attach a botanical scientific name or plant ID.")
        return self
