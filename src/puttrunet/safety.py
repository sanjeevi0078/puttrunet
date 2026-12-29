"""
PuttruNet Safety & Onco-Interaction Screening Module.

Integrates four orthogonal, zero-synthetic safety layers:
  1. Heavy-Metal & Mineral Stoichiometry Router (Siddha Pashanam/Ulogam -> ICH Q3D / IARC tiers)
  2. Statutory Drugs & Cosmetics Rules Schedule E(1) (Siddha) + IARC Group 1 Botanical Bans
  3. Empirical HTS Lookup + Scaffold-Validated ML Toxicology (AMES, DILI, hERG, Tox21 + Phytotoxin SMARTS)
  4. Cytochrome P450 3A4 Inhibition Screen (PubChem AID 1851 / Veith N=12,328) mapped to Oncology Regimens
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rdkit import Chem

from puttrunet.config import (
    SAFETY_CAP_CONTRAINDICATED,
    SAFETY_CYP3A4_DDI_THRESHOLD,
    SAFETY_LEAD_TOX_THRESHOLD,
    SAFETY_PENALTY_ARISTOLACTAM_REVIEW,
    SAFETY_PENALTY_ARISTOLOCHIC_SMARTS,
    SAFETY_PENALTY_ARISTOLOCHIC_UNCORROBORATED_REVIEW,
    SAFETY_PENALTY_CARCINOGEN_BOTANICAL,
    SAFETY_PENALTY_CRITICAL_METAL,
    SAFETY_PENALTY_CYP3A4_WEIGHT,
    SAFETY_PENALTY_LEAD_TOX_WEIGHT,
    SAFETY_PENALTY_LOW_MINERAL,
    SAFETY_PENALTY_MODERATE_METAL,
    SAFETY_PENALTY_OTHER_PHYTOTOXIN,
    SAFETY_PENALTY_SCHEDULE_E1_HIGH,
    SAFETY_PENALTY_SCHEDULE_E1_MODERATE,
    SAFETY_PENALTY_SMARTS_SINGLE_REVIEW,
    SAFETY_PENALTY_SUDDHI_REQUIRED,
    SAFETY_TIER_CAUTION_CUTOFF,
    SAFETY_TIER_HIGH_RISK_CUTOFF,
)

# ---------------------------------------------------------------------------
# 1. Siddha Heavy-Metal & Mineral Registry (Pashanam / Ulogam / Uparasam)
# ---------------------------------------------------------------------------
SIDDHA_MINERAL_METAL_LEXICON: dict[str, dict[str, str]] = {
    # Mercury (Rasam / Pancha Soodham) — ICH Q3D Class 2A / Severe Nephro- & Neurotoxicity
    "rasam": {"element": "Hg", "identity": "Elemental Mercury (Parada)", "tier": "CRITICAL_HEAVY_METAL"},
    "soodham": {"element": "Hg", "identity": "Mercury (Soodham)", "tier": "CRITICAL_HEAVY_METAL"},
    "vaalai rasam": {"element": "Hg", "identity": "Distilled Mercury (Vaalai Rasam)", "tier": "CRITICAL_HEAVY_METAL"},
    "lingam": {"element": "Hg", "identity": "Red Mercuric Sulphide / Cinnabar (HgS)", "tier": "CRITICAL_HEAVY_METAL"},
    "jathilingam": {"element": "Hg", "identity": "Cinnabar (HgS)", "tier": "CRITICAL_HEAVY_METAL"},
    "veeram": {"element": "Hg", "identity": "Mercuric Chloride / Corrosive Sublimate (HgCl2)", "tier": "CRITICAL_HEAVY_METAL"},
    "pooram": {"element": "Hg", "identity": "Mercurous Chloride / Calomel (Hg2Cl2)", "tier": "CRITICAL_HEAVY_METAL"},
    "rasakarpooram": {"element": "Hg", "identity": "Mercurous/Mercuric Subchloride (Rasakarpooram)", "tier": "CRITICAL_HEAVY_METAL"},
    "rasasinduram": {"element": "Hg", "identity": "Sublimed Mercuric Sulphide", "tier": "CRITICAL_HEAVY_METAL"},
    "purified mercury": {"element": "Hg", "identity": "Purified Mercury", "tier": "CRITICAL_HEAVY_METAL"},
    "iracam": {"element": "Hg", "identity": "Mercury / Quicksilver (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "tracam": {"element": "Hg", "identity": "Mercury / Quicksilver (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "pata iracam": {"element": "Hg", "identity": "Purified Mercury (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "hydrargyrum": {"element": "Hg", "identity": "Hydrargyrum / Mercury (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "mercuric chloride": {"element": "Hg", "identity": "Mercuric Chloride (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "mercury": {"element": "Hg", "identity": "Mercury (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "cinnabar": {"element": "Hg", "identity": "Cinnabar / HgS (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "iraca": {"element": "Hg", "identity": "Mercury / Mercurial Formulation (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "ilinkam": {"element": "Hg", "identity": "Red Sulphide of Mercury / Cinnabar (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "linkam": {"element": "Hg", "identity": "Cinnabar / HgS (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "viram": {"element": "Hg", "identity": "Mercuric Chloride (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "puram": {"element": "Hg", "identity": "Mercurous Chloride / Calomel (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "iracak karpuram": {"element": "Hg", "identity": "Calomel / Mercurial Subchloride (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "iracakanti": {"element": "Hg|As", "identity": "Mercury-Arsenic-Sulphur Herbomineral (Iracakanti)", "tier": "CRITICAL_HEAVY_METAL"},
    # Arsenic (Pashanam) — IARC Group 1 Human Carcinogen / ICH Q3D Class 1
    "vellai pashanam": {"element": "As", "identity": "Arsenic Trioxide (As2O3)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaip patanam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaippatanam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaippatanak": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellai patanam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellapip patanam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Mineral Table OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaip pasinam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaip patinam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaip pifinam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellaip pataenam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellai pasanam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellai pasinam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "vellai patinam": {"element": "As", "identity": "Arsenic Trioxide / White Arsenic (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "pashanam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "pasanam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "patanam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "pasinam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "patinam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "pifinam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "pataenam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "pajanam": {"element": "As", "identity": "Arsenical Pashanam Salt (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic trioxide": {"element": "As", "identity": "Arsenic Trioxide (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic trisulphide": {"element": "As", "identity": "Arsenic Trisulphide (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic disulphide": {"element": "As", "identity": "Arsenic Disulphide (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic penta sulphide": {"element": "As", "identity": "Arsenic Pentasulphide (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic rubrum": {"element": "As", "identity": "Arsenic Rubrum (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "aritaram": {"element": "As", "identity": "Arsenic Trisulphide / Yellow Orpiment (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "manocilai": {"element": "As", "identity": "Arsenic Disulphide / Red Orpiment (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "manecilai": {"element": "As", "identity": "Arsenic Disulphide / Red Orpiment (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "maneecilai": {"element": "As", "identity": "Arsenic Disulphide / Red Orpiment (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "kauri patanam": {"element": "As", "identity": "Arsenic Pentasulphide (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "kauri pajanam": {"element": "As", "identity": "Arsenic Pentasulphide (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "kaurip patinam": {"element": "As", "identity": "Arsenic Pentasulphide (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "kutiraippal patanam": {"element": "As", "identity": "Arsenic Rubrum (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "thalagam": {"element": "As", "identity": "Yellow Arsenic Trisulphide / Orpiment (As2S3)", "tier": "CRITICAL_HEAVY_METAL"},
    "talagam": {"element": "As", "identity": "Yellow Arsenic Trisulphide / Orpiment (As2S3)", "tier": "CRITICAL_HEAVY_METAL"},
    "talakam": {"element": "As", "identity": "Yellow Arsenic Trisulphide / Orpiment (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "tajakam": {"element": "As", "identity": "Yellow Arsenic Trisulphide / Orpiment (SFI Part I OCR)", "tier": "CRITICAL_HEAVY_METAL"},
    "haritala": {"element": "As", "identity": "Orpiment (As2S3)", "tier": "CRITICAL_HEAVY_METAL"},
    "orpiment": {"element": "As", "identity": "Orpiment (As2S3)", "tier": "CRITICAL_HEAVY_METAL"},
    "manosilai": {"element": "As", "identity": "Red Arsenic Disulphide / Realgar (As2S2)", "tier": "CRITICAL_HEAVY_METAL"},
    "arsenic sulphide": {"element": "As", "identity": "Arsenic Sulphide", "tier": "CRITICAL_HEAVY_METAL"},
    "gowri pashanam": {"element": "As", "identity": "Arsenic Pentasulphide / Pentoxide", "tier": "CRITICAL_HEAVY_METAL"},
    "pancha pasana": {"element": "Hg|As", "identity": "Five Mercurial/Arsenical Pashanams", "tier": "CRITICAL_HEAVY_METAL"},
    "panchapadana": {"element": "Hg|As", "identity": "Five Mercurial/Arsenical Pashanams", "tier": "CRITICAL_HEAVY_METAL"},
    # Lead (Karuvangam) — ICH Q3D Class 1
    "karuvangam": {"element": "Pb", "identity": "Metallic Lead (Pb)", "tier": "CRITICAL_HEAVY_METAL"},
    "karuvankam": {"element": "Pb", "identity": "Plumbum / Metallic Lead (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "karu vankam": {"element": "Pb", "identity": "Plumbum / Metallic Lead (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "plumbum": {"element": "Pb", "identity": "Plumbum / Lead (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "lead monoxide": {"element": "Pb", "identity": "Lead Monoxide / Litharge (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "red oxide of lead": {"element": "Pb", "identity": "Red Oxide of Lead (SFI Mineral Table)", "tier": "CRITICAL_HEAVY_METAL"},
    "vangam": {"element": "Sn|Pb", "identity": "Tin / Lead (Vangam)", "tier": "MODERATE_METAL_MINERAL"},
    "velvangam": {"element": "Sn", "identity": "Tin (Stannum)", "tier": "MODERATE_METAL_MINERAL"},
    "velvankam": {"element": "Sn", "identity": "Stannum / Tin (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "velvanikam": {"element": "Sn", "identity": "Stannum / Tin (SFI Part I OCR)", "tier": "MODERATE_METAL_MINERAL"},
    "mirutharsingi": {"element": "Pb", "identity": "Lead Monoxide / Litharge (PbO)", "tier": "CRITICAL_HEAVY_METAL"},
    "mirutarcinki": {"element": "Pb", "identity": "Lead Monoxide / Litharge (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "mirutar cinki": {"element": "Pb", "identity": "Lead Monoxide / Litharge (SFI Part I)", "tier": "CRITICAL_HEAVY_METAL"},
    "naga": {"element": "Zn|Pb", "identity": "Zinc / Lead (Nagam)", "tier": "MODERATE_METAL_MINERAL"},
    "nakam": {"element": "Zn", "identity": "Zinc (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "kattikkaram": {"element": "Ag", "identity": "Silver Nitrate (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    # Copper (Thambiram / Thurusu) — Cuproptosis / Hepatotoxicity at excess dose
    "thambiram": {"element": "Cu", "identity": "Copper (Cu)", "tier": "MODERATE_METAL_MINERAL"},
    "thambira": {"element": "Cu", "identity": "Copper (Cu)", "tier": "MODERATE_METAL_MINERAL"},
    "tambira": {"element": "Cu", "identity": "Copper (Cu)", "tier": "MODERATE_METAL_MINERAL"},
    "tamira": {"element": "Cu", "identity": "Cuprum / Copper (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "tampirac": {"element": "Cu", "identity": "Cuprum / Copper (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "cuprum": {"element": "Cu", "identity": "Cuprum / Copper (SFI Mineral Table)", "tier": "MODERATE_METAL_MINERAL"},
    "tamiram": {"element": "Cu", "identity": "Cuprum / Copper (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "cempu": {"element": "Cu", "identity": "Cuprum / Copper (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "cempup": {"element": "Cu", "identity": "Cuprum / Copper Powder (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "thurusu": {"element": "Cu", "identity": "Copper Sulphate (CuSO4·5H2O)", "tier": "MODERATE_METAL_MINERAL"},
    "turucu": {"element": "Cu", "identity": "Copper Sulphate / Blue Vitriol (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "mayilthutham": {"element": "Cu", "identity": "Blue Vitriol / Copper Sulphate", "tier": "MODERATE_METAL_MINERAL"},
    "mayil tuttam": {"element": "Cu", "identity": "Copper Sulphate (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "pal tuttam": {"element": "Zn", "identity": "Zinc Sulphate / White Vitriol (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "patluttam": {"element": "Zn", "identity": "Zinc Sulphate / White Vitriol (SFI Part I OCR)", "tier": "MODERATE_METAL_MINERAL"},
    "copper sulphate": {"element": "Cu", "identity": "Copper Sulphate", "tier": "MODERATE_METAL_MINERAL"},
    "copper pyrite": {"element": "Cu|Fe", "identity": "Chalcopyrite (CuFeS2)", "tier": "MODERATE_METAL_MINERAL"},
    # Noble / Iron / Mineral Salts
    "thangam": {"element": "Au", "identity": "Gold (Aurum)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "thanga": {"element": "Au", "identity": "Calcined Gold (Au)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "tankam": {"element": "Au", "identity": "Aurum / Gold (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "ayam": {"element": "Fe", "identity": "Iron (Ferrum)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "aya poti": {"element": "Fe", "identity": "Powder of Iron (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "manturam": {"element": "Fe", "identity": "Ferric Oxide / Rusted Iron (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "kaandham": {"element": "Fe", "identity": "Magnetic Iron Oxide (Fe3O4)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "kaantha": {"element": "Fe", "identity": "Magnetic Iron Oxide (Fe3O4)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "kantam": {"element": "Fe", "identity": "Magnetic Oxide of Iron (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "ucik kantam": {"element": "Fe", "identity": "Magnet (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "annabedhi": {"element": "Fe", "identity": "Ferrous Sulphate (Green Vitriol)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "anna peti": {"element": "Fe", "identity": "Ferrous Sulphate (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "calcined iron": {"element": "Fe", "identity": "Calcined Iron", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "padikaram": {"element": "Al|K", "identity": "Potash Alum (KAl(SO4)2·12H2O)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "padigara": {"element": "Al|K", "identity": "Potash Alum (KAl(SO4)2·12H2O)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "patikaram": {"element": "Al|K", "identity": "Aluminium Potassium Sulphate / Alum (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "cinakkaram": {"element": "Al|K", "identity": "Alum (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "alum": {"element": "Al|K", "identity": "Potash Alum", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "gandhagam": {"element": "S", "identity": "Elemental Sulphur", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "kantakam": {"element": "S", "identity": "Sulphur (SFI Part I)", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "purified sulphur": {"element": "S", "identity": "Purified Sulphur", "tier": "LOW_NOBLE_OR_MINERAL_SALT"},
    "vengaram": {"element": "B|Na", "identity": "Borax (Sodium Tetraborate)", "tier": "MODERATE_METAL_MINERAL"},
    "venkaram": {"element": "B|Na", "identity": "Sodium Biborate / Borax (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "kalnar": {"element": "Mg|Ca|Si", "identity": "Magnesium Calcium Silicate / Asbestos (SFI Part I)", "tier": "MODERATE_METAL_MINERAL"},
    "sangu": {"element": "Ca", "identity": "Conch Shell Calcium Carbonate (Turbinella pyrum)", "tier": "ANIMAL_MARINE_SHELL"},
    "canku": {"element": "Ca", "identity": "Conch Shell (Xonchus pyrum, SFI Part I)", "tier": "ANIMAL_MARINE_SHELL"},
    "muthu": {"element": "Ca", "identity": "Pearl Calcium Carbonate", "tier": "ANIMAL_MARINE_SHELL"},
    "muttu": {"element": "Ca", "identity": "Pearl (SFI Part I)", "tier": "ANIMAL_MARINE_SHELL"},
    "pavazham": {"element": "Ca", "identity": "Coral Calcium Carbonate", "tier": "ANIMAL_MARINE_SHELL"},
    "pavalam": {"element": "Ca", "identity": "Coral (SFI Part I)", "tier": "ANIMAL_MARINE_SHELL"},
}

# ---------------------------------------------------------------------------
# 2. Statutory Schedule E(1) Drugs & Cosmetics Rules 1945 (Siddha) + IARC Bans
# ---------------------------------------------------------------------------
SCHEDULE_E1_AND_TOXIC_PLANTS: dict[str, dict[str, str]] = {
    "Aristolochia indica": {
        "tamil": "Perumarunthu / Eeswaramooli",
        "severity": "CONTRAINDICATED_CARCINOGEN",
        "toxin": "Aristolochic acids I & II",
        "note": "IARC Group 1 human carcinogen & nephrotoxin; AYUSH regulatory prohibition",
    },
    "Aristolochia bracteolata": {
        "tamil": "Aaduthinnapalai",
        "severity": "CONTRAINDICATED_CARCINOGEN",
        "toxin": "Aristolochic acids",
        "note": "IARC Group 1 human carcinogen & irreversible aristolochic acid nephropathy",
    },
    "Aristolochia tagala": {
        "tamil": "Kaattu Perumarunthu",
        "severity": "CONTRAINDICATED_CARCINOGEN",
        "toxin": "Aristolochic acids",
        "note": "IARC Group 1 human carcinogen & nephrotoxin",
    },
    "Abrus precatorius": {
        "tamil": "Kunrimani",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Abrin (ribosome-inactivating toxalbumin)",
        "note": "Drugs & Cosmetics Schedule E(1); lethal if unpurified seed coat breached",
    },
    "Aconitum ferox": {
        "tamil": "Nabi / Vasanabhi",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Aconitine / Pseudaconitine (voltage-gated Na+ channel cardiotoxin)",
        "note": "Drugs & Cosmetics Schedule E(1); narrow cardiotoxic margin",
    },
    "Aconitum napellus": {
        "tamil": "Nabi",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Aconitine",
        "note": "Drugs & Cosmetics Schedule E(1); severe ventricular arrhythmia risk",
    },
    "Aconitum chasmanthum": {
        "tamil": "Nabi",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Indaconitine / Aconitine",
        "note": "Drugs & Cosmetics Schedule E(1)",
    },
    "Strychnos nux-vomica": {
        "tamil": "Etti",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Strychnine & Brucine (glycine receptor neurotoxins)",
        "note": "Drugs & Cosmetics Schedule E(1); mandatory Suddhi detoxification",
    },
    "Semecarpus anacardium": {
        "tamil": "Serankottai / Senkottai / Vallathy",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Bhilawanols & Anacardic urushiol catechols",
        "note": "Drugs & Cosmetics Schedule E(1); severe vesicant/nephrotoxic without Suddhi",
    },
    "Croton tiglium": {
        "tamil": "Nervalam",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Phorbol-12-myristate-13-acetate (TPA tumor-promoting diterpene esters)",
        "note": "Drugs & Cosmetics Schedule E(1); potent PKC activator / co-carcinogen concern",
    },
    "Gloriosa superba": {
        "tamil": "Kalappai Kizhangu / Kanvazhipoo",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Colchicine (antimitotic; narrow therapeutic window, myelosuppression)",
        "note": "Drugs & Cosmetics Schedule E(1); additive marrow toxicity with cytotoxic chemo",
    },
    "Datura metel": {
        "tamil": "Oomathai / Karu Oomathai",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Scopolamine, Hyoscyamine & Atropine",
        "note": "Drugs & Cosmetics Schedule E(1); anticholinergic CNS toxicity",
    },
    "Datura stramonium": {
        "tamil": "Oomathai",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Tropane alkaloids",
        "note": "Drugs & Cosmetics Schedule E(1)",
    },
    "Nerium oleander": {
        "tamil": "Arali",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Oleandrin & cardiac glycosides (Na+/K+-ATPase blockade)",
        "note": "Drugs & Cosmetics Schedule E(1); narrow cardiac safety index",
    },
    "Cascabela thevetia": {
        "tamil": "Manjal Arali",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Thevetin A/B & Peruvoside cardiac glycosides",
        "note": "Drugs & Cosmetics Schedule E(1); severe cardiotoxicity",
    },
    "Thevetia peruviana": {
        "tamil": "Manjal Arali",
        "severity": "SCHEDULE_E1_HIGH",
        "toxin": "Thevetin cardiac glycosides",
        "note": "Drugs & Cosmetics Schedule E(1); severe cardiotoxicity",
    },
    "Calotropis gigantea": {
        "tamil": "Erukku",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Calotropin & Uscharin cardenolide glycosides",
        "note": "Latex contains cardiotoxic/vesicant cardenolides",
    },
    "Calotropis procera": {
        "tamil": "Vellerukku",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Calotropin cardenolides",
        "note": "Cardenolide cardiac glycoside precaution",
    },
    "Papaver somniferum": {
        "tamil": "Abini / Kasakasa",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Morphine / Codeine / Thebaine (opium latex)",
        "note": "Drugs & Cosmetics Schedule E(1) & NDPS regulation (latex)",
    },
    "Cannabis sativa": {
        "tamil": "Ganja / Korai",
        "severity": "SCHEDULE_E1_MODERATE",
        "toxin": "Delta-9-THC cannabinoids",
        "note": "Drugs & Cosmetics Schedule E(1)",
    },
    "Plumbago indica": {
        "tamil": "Chevvaikodiveli / Chitramoolam",
        "severity": "SIDDHA_SUDDHI_REQUIRED",
        "toxin": "Plumbagin (naphthoquinone redox cycler; vesicant)",
        "note": "Mandatory lime-water Suddhi in Siddha before internal administration",
    },
    "Plumbago zeylanica": {
        "tamil": "Venkodiveli / Chitramoolam",
        "severity": "SIDDHA_SUDDHI_REQUIRED",
        "toxin": "Plumbagin",
        "note": "Mandatory lime-water Suddhi in Siddha before internal administration",
    },
}

# ---------------------------------------------------------------------------
# 3. Structural Phytotoxin SMARTS Alerts (Carcinogenic / Veno-Occlusive)
# ---------------------------------------------------------------------------
_PHYTOTOXIN_SMARTS_RAW: list[tuple[str, str]] = [
    (
        "aristolochic_acid_core",
        "[$(c1cc2ccc3ccccc3c2c(c1)[N+](=O)[O-]),$(c1cc2c3ccccc3cc([N+](=O)[O-])c2cc1)]",
    ),
    (
        "aristolactam_core",
        "[$(c1cc2c3c(cc4ccccc4c3c1)[#7X3][#6]2=[OX1]),$(c1cc2c3c(cc4ccccc4c3c1)[#7X3][#6](=[OX1])[#6]2=[OX1])]",
    ),
    (
        "pyrrolizidine_necines_1_2_unsat",
        "C1=CCN2CCC(O)C12",
    ),
    (
        "cardenolide_butenolide_lactone",
        "[$(O=C1OCC(=C1)C2CCC3(O)C4CCC5CCCCC5C4CCC23),$(O=C1C=C(CO1)C2CCC3(O)C4CCC5CCCCC5C4CCC23)]",
    ),
]
PHYTOTOXIN_PATTERNS: list[tuple[str, Chem.Mol]] = [
    (name, m) for name, sma in _PHYTOTOXIN_SMARTS_RAW if (m := Chem.MolFromSmarts(sma)) is not None
]

CONFIRMED_ARISTOLOCHIACEAE_PREFIXES: tuple[str, ...] = (
    "aristolochia ",
    "asarum ",
    "thottea ",
    "saruma ",
)

# Everyday culinary crops, pulses, spices & food vegetables (OECD/USDA composition baselines).
# A single-compound IMPPAT SMARTS alert on one of these species triggers expert review rather
# than automatic toxicant exclusion (e.g. Vicia faba erroneous IMPPAT3_PHYID003587 link).
CULINARY_FOOD_AND_SPICE_PLANTS: frozenset[str] = frozenset(
    {
        "vicia faba",
        "daucus carota",
        "solanum tuberosum",
        "lagenaria siceraria",
        "azadirachta indica",
        "glycyrrhiza glabra",
        "oryza sativa",
        "triticum aestivum",
        "musa paradisiaca",
        "saccharum officinarum",
        "vigna radiata",
        "vigna mungo",
        "cicer arietinum",
        "brassica nigra",
        "coriandrum sativum",
        "foeniculum vulgare",
        "allium cepa",
        "allium sativum",
        "zingiber officinale",
        "curcuma longa",
        "elettaria cardamomum",
        "sesamum indicum",
        "sorghum bicolor",
        "eleusine coracana",
        "pisum sativum",
        "lens culinaris",
        "phaseolus vulgaris",
        "cucurbita maxima",
        "benincasa hispida",
        "momordica charantia",
        "abelmoschus esculentus",
        "solanum melongena",
        "solanum lycopersicum",
        "lycopersicon esculentum",
        "spinacia oleracea",
        "trigonella foenum-graecum",
        "tamarindus indica",
        "cuminum cyminum",
        "syzygium aromaticum",
        "cinnamomum verum",
        "mangifera indica",
        "cocos nucifera",
        "citrus aurantiifolia",
        "citrus limon",
    }
)


def detect_phytotoxin_alerts(smiles: str) -> list[str]:
    if not smiles:
        return []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    hits: list[str] = []
    for name, pat in PHYTOTOXIN_PATTERNS:
        if mol.HasSubstructMatch(pat):
            hits.append(name)
    return hits


# ---------------------------------------------------------------------------
# 4. Clinical Oncology Chemotherapy CYP3A4 Substrate Reference Panel
#    Sources: FDA Prescribing Labels, NCI Oncology Drug Reference, TRC 2024
# ---------------------------------------------------------------------------
ONCOLOGY_CYP3A4_PANEL: list[dict[str, str]] = [
    {
        "drug_name": "Docetaxel",
        "drug_class": "Taxane Antimicrotubule",
        "cyp3a4_role": "Major Substrate (>90% hepatic CYP3A4 clearance)",
        "ddi_consequence": "CYP3A4 inhibition increases systemic AUC ~2-3x -> severe febrile neutropenia & mucositis",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Paclitaxel",
        "drug_class": "Taxane Antimicrotubule",
        "cyp3a4_role": "Dual CYP2C8 / CYP3A4 Substrate",
        "ddi_consequence": "CYP3A4 inhibition elevates paclitaxel exposure -> peripheral neuropathy & myelosuppression",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Vincristine / Vinblastine",
        "drug_class": "Vinca Alkaloid",
        "cyp3a4_role": "Major CYP3A4/5 Substrate",
        "ddi_consequence": "CYP3A4 inhibition precipitates severe autonomic & peripheral neurotoxicity",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Irinotecan",
        "drug_class": "Topoisomerase I Inhibitor",
        "cyp3a4_role": "CYP3A4 converts irinotecan to inactive APC/NPC",
        "ddi_consequence": "CYP3A4 inhibition shunts metabolism toward active SN-38 -> life-threatening diarrhea & neutropenia",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Imatinib / Erlotinib / Gefitinib / Osimertinib",
        "drug_class": "Tyrosine Kinase Inhibitors (TKIs)",
        "cyp3a4_role": "Primary CYP3A4 Substrates",
        "ddi_consequence": "CYP3A4 inhibition raises TKI trough plasma levels -> hepatotoxicity, QTc prolongation & rash",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Palbociclib / Ribociclib / Abemaciclib",
        "drug_class": "CDK4/6 Inhibitors (Breast Oncology)",
        "cyp3a4_role": "Major CYP3A4 Substrates",
        "ddi_consequence": "CYP3A4 inhibition causes Grade 3/4 neutropenia & QTc prolongation (Ribociclib)",
        "risk_weight": "HIGH",
    },
    {
        "drug_name": "Cyclophosphamide / Ifosfamide",
        "drug_class": "Oxazaphosphorine Alkylating Prodrug",
        "cyp3a4_role": "CYP2B6 & CYP3A4 Bioactivation + N-dechloroethylation",
        "ddi_consequence": "CYP3A4 modulation alters active phosphoramide mustard vs neurotoxic chloroacetaldehyde ratio",
        "risk_weight": "MODERATE",
    },
    {
        "drug_name": "Tamoxifen",
        "drug_class": "Selective Estrogen Receptor Modulator (SERM)",
        "cyp3a4_role": "CYP3A4 & CYP2D6 Prodrug Bioactivation to Endoxifen",
        "ddi_consequence": "CYP3A4 inhibition reduces active endoxifen formation -> diminished therapeutic efficacy",
        "risk_weight": "MODERATE",
    },
    {
        "drug_name": "Cisplatin / Carboplatin / 5-Fluorouracil",
        "drug_class": "Platinum / Antimetabolite (Non-CYP3A4 Comparator)",
        "cyp3a4_role": "Non-CYP3A4 (renal filtration / DPD catabolism)",
        "ddi_consequence": "Low CYP3A4 metabolic DDI; monitor heavy-metal additive nephrotoxicity instead",
        "risk_weight": "COMPARATOR_NON_CYP3A4",
    },
]


import re as _re


def mask_botanical_homographs_for_mineral_scan(norm_text: str) -> str:
    """Mask Siddha botanical terms whose component tokens collide with mineral/animal words."""
    if not norm_text:
        return ""
    low_clean = _re.sub(r"\b(?:neeradi|nirati)\s*mut(?:t|th)?u\b", "hydnocarpus_seed", norm_text)
    low_clean = _re.sub(r"\b(?:sirunagapoo|cirunakappu|cirunakappi|cirunadkappt)\b", "mesua_ferrea", low_clean)
    # Siddha fruit juice (*pala iracam, e.g. Elumiccampala iracam, Matulampala iracam) != Mercury (iracam)
    low_clean = _re.sub(r"\b\w*pala\s*iracam\b", "fruit_juice_extract", low_clean)
    return low_clean


def classify_mineral_or_formulation_name(text: str) -> list[dict[str, str]]:
    """Detect heavy-metal or mineral hazard tokens in an ingredient or Siddha formulation name."""
    if not text:
        return []
    import unicodedata

    de_acc = "".join(
        c for c in unicodedata.normalize("NFKD", text) if unicodedata.category(c) != "Mn"
    )
    low = _re.sub(r"[&@]", "a", de_acc.lower())
    low_clean = mask_botanical_homographs_for_mineral_scan(low)

    hits: dict[str, dict[str, str]] = {}
    for token, info in SIDDHA_MINERAL_METAL_LEXICON.items():
        if _re.search(rf"\b{_re.escape(token)}\b", low_clean):
            hits[info["identity"]] = info
    # Also flag classical Siddha herbo-mineral dosage categories if no explicit herb-only qualifier
    if not hits:
        if any(w in low_clean for w in ("chendooram", "chenduram", "chendhuram", "centuram", "centoram", "pathangam", "patankam")):
            hits["Herbo-Mineral Calcined/Sublimed Class"] = {
                "element": "Mineral/Metal",
                "identity": "Classical Chendooram/Pathangam Herbo-Mineral Preparation",
                "tier": "HERBOMINERAL_CLASS_UNSPECIFIED",
            }
    return list(hits.values())


@dataclass
class FormulationSafetyReport:
    safety_score: float                  # [0.0 = contraindicated .. 1.0 = clean herbal profile]
    safety_tier: str                     # SAFE_CANDIDATE | CAUTION_MONITOR | HIGH_RISK_RESTRICTED | CONTRAINDICATED
    has_critical_heavy_metal: bool
    heavy_metal_elements: list[str]
    schedule_e1_plants: list[str]
    has_iarc_carcinogen_botanical: bool
    max_cyp3a4_prob: float
    mean_top3_cyp3a4_prob: float
    cyp3a4_ddi_flag: bool
    max_tox_composite_prob: float
    phytotoxin_alert_compounds: list[str]
    rationale: list[str]
    structural_review_flag: bool = False
    structural_review_notes: list[str] = field(default_factory=list)


def compute_formulation_safety(
    formulation_name: str,
    plant_names: list[str],
    raw_ingredient_strings: list[str],
    compound_cyp3a4_probs: np.ndarray,
    compound_tox_probs: np.ndarray,
    phytotoxin_hits: list[str],
    safety_weights: dict[str, float] | None = None,
    phytotoxin_edge_counts: dict[str, int] | None = None,
) -> FormulationSafetyReport:
    """
    Aggregate mineral/heavy-metal flags, Schedule E(1) botanical flags,
    phytotoxin SMARTS alerts, lead-constituent multi-endpoint toxicity, and CYP3A4 DDI
    probabilities into an auditable [0, 1] formulation safety score and categorical tier.
    """
    sw: dict[str, float] = {
        "critical_metal": SAFETY_PENALTY_CRITICAL_METAL,
        "moderate_metal": SAFETY_PENALTY_MODERATE_METAL,
        "low_mineral": SAFETY_PENALTY_LOW_MINERAL,
        "carcinogen_botanical": SAFETY_PENALTY_CARCINOGEN_BOTANICAL,
        "schedule_e1_high": SAFETY_PENALTY_SCHEDULE_E1_HIGH,
        "schedule_e1_moderate": SAFETY_PENALTY_SCHEDULE_E1_MODERATE,
        "suddhi_required": SAFETY_PENALTY_SUDDHI_REQUIRED,
        "aristolochic_smarts": SAFETY_PENALTY_ARISTOLOCHIC_SMARTS,
        "aristolactam_review": SAFETY_PENALTY_ARISTOLACTAM_REVIEW,
        "aristolochic_uncorroborated_review": SAFETY_PENALTY_ARISTOLOCHIC_UNCORROBORATED_REVIEW,
        "smarts_single_review": SAFETY_PENALTY_SMARTS_SINGLE_REVIEW,
        "other_phytotoxin": SAFETY_PENALTY_OTHER_PHYTOTOXIN,
        "lead_tox_threshold": SAFETY_LEAD_TOX_THRESHOLD,
        "lead_tox_weight": SAFETY_PENALTY_LEAD_TOX_WEIGHT,
        "cyp3a4_ddi_threshold": SAFETY_CYP3A4_DDI_THRESHOLD,
        "cyp3a4_weight": SAFETY_PENALTY_CYP3A4_WEIGHT,
        "cap_contraindicated": SAFETY_CAP_CONTRAINDICATED,
        "tier_high_risk_cutoff": SAFETY_TIER_HIGH_RISK_CUTOFF,
        "tier_caution_cutoff": SAFETY_TIER_CAUTION_CUTOFF,
    }
    if safety_weights:
        sw.update(safety_weights)

    penalty = 0.0
    rationale: list[str] = []

    # 1. Heavy-metal / mineral check across formulation name + raw ingredients
    metal_hits: list[dict[str, str]] = []
    for txt in [formulation_name, *raw_ingredient_strings]:
        metal_hits.extend(classify_mineral_or_formulation_name(txt))

    elements = sorted({el for h in metal_hits for el in h["element"].split("|")})
    has_crit_metal = any(h["tier"] == "CRITICAL_HEAVY_METAL" for h in metal_hits)
    has_mod_metal = any(h["tier"] in {"MODERATE_METAL_MINERAL", "HERBOMINERAL_CLASS_UNSPECIFIED"} for h in metal_hits)
    has_low_mineral = any(h["tier"] == "LOW_NOBLE_OR_MINERAL_SALT" for h in metal_hits)

    if has_crit_metal:
        penalty += sw["critical_metal"]
        rationale.append(f"Contains critical heavy metal(s) ({', '.join(elements)}); routed out of phytochemical score")
    elif has_mod_metal:
        penalty += sw["moderate_metal"]
        rationale.append(f"Contains mineral/transition metal constituent(s) ({', '.join(elements)})")
    elif has_low_mineral:
        penalty += sw["low_mineral"]
        rationale.append(f"Contains processed mineral salt/iron constituent ({', '.join(elements)})")

    # 2. Statutory Schedule E(1) & IARC carcinogenic botanical check
    sched_hits: list[str] = []
    has_carcinogen = False
    for p in sorted(set(plant_names)):
        if p in SCHEDULE_E1_AND_TOXIC_PLANTS:
            meta = SCHEDULE_E1_AND_TOXIC_PLANTS[p]
            sched_hits.append(f"{p} ({meta['tamil']}: {meta['toxin']})")
            if meta["severity"] == "CONTRAINDICATED_CARCINOGEN":
                has_carcinogen = True
                penalty += sw["carcinogen_botanical"]
                rationale.append(f"CONTRAINDICATED botanical {p}: {meta['note']}")
            elif meta["severity"] == "SCHEDULE_E1_HIGH":
                penalty += sw["schedule_e1_high"]
                rationale.append(f"Schedule E(1) high-toxicity plant {p} ({meta['toxin']})")
            elif meta["severity"] == "SCHEDULE_E1_MODERATE":
                penalty += sw["schedule_e1_moderate"]
                rationale.append(f"Schedule E(1) Suddhi-dependent plant {p} ({meta['toxin']})")
            else:
                penalty += sw["suddhi_required"]
                rationale.append(f"Traditional Suddhi required: {p} ({meta['toxin']})")

    # 3. Structural phytotoxins (aristolochic acids, aristolactams, PAs, cardenolides)
    # Every SMARTS alert without botanical/statutory corroboration is surfaced strictly as a
    # flag for expert review rather than a clinical toxicity assertion or carcinogen call.
    unique_phyto_alerts = sorted(set(phytotoxin_hits))
    structural_review_flag = False
    structural_review_notes: list[str] = []

    if unique_phyto_alerts:
        norm_plants = [str(p).strip().lower() for p in plant_names if str(p).strip()]
        has_confirmed_aristoloch_species = has_carcinogen or any(
            p.startswith(CONFIRMED_ARISTOLOCHIACEAE_PREFIXES) for p in norm_plants
        )
        is_culinary_only = bool(norm_plants) and all(p in CULINARY_FOOD_AND_SPICE_PLANTS for p in norm_plants)

        aa_compounds: set[str] = set()
        aa_max_edges = 0
        al_compounds: set[str] = set()
        other_compounds: set[str] = set()
        other_alerts: set[str] = set()
        other_max_edges = 0

        for i, entry in enumerate(unique_phyto_alerts):
            edge_cnt = int((phytotoxin_edge_counts or {}).get(entry, 1))
            if ":" in entry:
                comp_nm, alert_blob = entry.split(":", 1)
            else:
                comp_nm, alert_blob = f"compound_{i+1}", entry
            for al_name in [a.strip() for a in alert_blob.split("|") if a.strip()]:
                if al_name == "aristolochic_acid_core":
                    aa_compounds.add(comp_nm)
                    aa_max_edges = max(aa_max_edges, edge_cnt)
                elif al_name == "aristolactam_core":
                    al_compounds.add(comp_nm)
                else:
                    other_compounds.add(comp_nm)
                    other_alerts.add(al_name)
                    other_max_edges = max(other_max_edges, edge_cnt)

        if aa_compounds:
            if has_confirmed_aristoloch_species:
                has_carcinogen = True
                penalty += sw["aristolochic_smarts"]
                msg = (
                    f"Aristolochic acid core SMARTS corroborated by Aristolochiaceae botanical lineage "
                    f"({', '.join(sorted(aa_compounds)[:4])}); IARC Group 1 nephrotoxin/carcinogen."
                )
                rationale.append(msg)
            elif (not is_culinary_only) and (len(aa_compounds) >= 2 or aa_max_edges >= 2):
                structural_review_flag = True
                penalty += sw["aristolochic_smarts"]
                msg = (
                    f"Flag for expert review (multi-record aristolochic_acid_core SMARTS outside Aristolochiaceae: "
                    f"{', '.join(sorted(aa_compounds)[:4])}); verify botanical provenance."
                )
                structural_review_notes.append(msg)
                rationale.append(msg)
            else:
                structural_review_flag = True
                penalty += sw["aristolochic_uncorroborated_review"]
                msg = (
                    "Flag for expert review (uncorroborated single-compound aristolochic_acid_core SMARTS alert / "
                    f"possible IMPPAT curation artifact on {', '.join(sorted(aa_compounds))}); outside Aristolochiaceae "
                    "and not treated as confirmed IARC Group 1 exclusion without verification."
                )
                structural_review_notes.append(msg)
                rationale.append(msg)

        if al_compounds:
            structural_review_flag = True
            penalty += sw["aristolactam_review"]
            msg = (
                "Flag for expert review (aristolactam_core SMARTS; computational flag, not a toxicity assertion): "
                f"detected {', '.join(sorted(al_compounds)[:6])}. Plant aristolactams/4,5-dioxoaporphines are not "
                "nitro-aristolochic acid (IARC Group 1 covers aristolochic acid and AA-containing plants)."
            )
            structural_review_notes.append(msg)
            rationale.append(msg)

        if other_compounds:
            structural_review_flag = True
            if (len(other_compounds) == 1) and (is_culinary_only or other_max_edges <= 1):
                penalty += sw["smarts_single_review"]
                msg = (
                    f"Flag for expert review (single-compound SMARTS substructure alert in IMPPAT: "
                    f"{', '.join(sorted(other_alerts))} on {', '.join(sorted(other_compounds))}; "
                    "computational flag requiring provenance verification, not a clinical toxicity assertion)."
                )
            else:
                penalty += sw["other_phytotoxin"]
                msg = (
                    f"Flag for expert review (multi-compound SMARTS substructure alert: "
                    f"{', '.join(sorted(other_alerts))} across {len(other_compounds)} compounds; "
                    "computational structural flag requiring botanical/dose verification, not a toxicity assertion)."
                )
            structural_review_notes.append(msg)
            rationale.append(msg)

    # 4. Lead Constituent Multi-Endpoint Toxicity (AMES + DILI + hERG + Tox21)
    if len(compound_tox_probs) > 0:
        sorted_tox = np.sort(compound_tox_probs)[::-1]
        max_tox = float(sorted_tox[0])
        lead_tox = float(np.mean(compound_tox_probs))
        if lead_tox > sw["lead_tox_threshold"]:
            penalty += sw["lead_tox_weight"] * lead_tox
            rationale.append(f"Elevated predicted lead-constituent toxicity (mean={lead_tox:.2f})")
    else:
        max_tox = 0.0

    # 5. Cytochrome P450 3A4 Chemo-Interaction Screen across lead active constituents
    if len(compound_cyp3a4_probs) > 0:
        sorted_cyp = np.sort(compound_cyp3a4_probs)[::-1]
        max_cyp = float(sorted_cyp[0])
        top3_cyp = float(np.mean(compound_cyp3a4_probs))
    else:
        max_cyp = 0.0
        top3_cyp = 0.0

    cyp_flag = top3_cyp >= sw["cyp3a4_ddi_threshold"]
    if cyp_flag:
        penalty += sw["cyp3a4_weight"] * top3_cyp
        rationale.append(
            f"CYP3A4 inhibition alert (lead mean={top3_cyp:.2f}, max={max_cyp:.2f}): "
            "caution with taxanes, vinca alkaloids, irinotecan & TKIs"
        )

    score = float(np.clip(1.0 - penalty, 0.0, 1.0))
    if has_carcinogen:
        score = min(score, sw["cap_contraindicated"])
        tier = "CONTRAINDICATED"
    elif has_crit_metal or score < sw["tier_high_risk_cutoff"]:
        tier = "HIGH_RISK_RESTRICTED"
    elif score < sw["tier_caution_cutoff"] or sched_hits or has_mod_metal or structural_review_flag:
        tier = "CAUTION_MONITOR"
    else:
        tier = "SAFE_CANDIDATE"

    if not rationale:
        rationale.append("Plant-only composition; no Schedule E(1), heavy-metal, or high CYP3A4 alerts")

    return FormulationSafetyReport(
        safety_score=round(score, 4),
        safety_tier=tier,
        has_critical_heavy_metal=has_crit_metal,
        heavy_metal_elements=elements,
        schedule_e1_plants=sched_hits,
        has_iarc_carcinogen_botanical=has_carcinogen,
        max_cyp3a4_prob=round(max_cyp, 4),
        mean_top3_cyp3a4_prob=round(top3_cyp, 4),
        cyp3a4_ddi_flag=cyp_flag,
        max_tox_composite_prob=round(max_tox, 4),
        phytotoxin_alert_compounds=unique_phyto_alerts,
        rationale=rationale,
        structural_review_flag=structural_review_flag,
        structural_review_notes=structural_review_notes,
    )


def build_safety_structural_audit(
    df_phy: Any,
    ppa_siddha: Any,
    df_sp_scored: Any,
) -> dict[str, Any]:
    """Build per-SMARTS-rule, lexicon-vs-structural, Piper aristolactam & food-crop review audit."""
    import pandas as pd

    siddha_cids = set(ppa_siddha["IMPPAT_Phytochemical_identifier"].astype(str))
    phy_s = df_phy[df_phy["imppat_phy_id"].astype(str).isin(siddha_cids)].copy()

    per_alert: dict[str, dict[str, Any]] = {}
    for alert_name, pat in PHYTOTOXIN_PATTERNS:
        hits_df = phy_s[
            phy_s["canonical_smiles"].fillna("").map(
                lambda s: bool(s and (m := Chem.MolFromSmiles(str(s))) is not None and m.HasSubstructMatch(pat))
            )
        ]
        hit_cids = set(hits_df["imppat_phy_id"].astype(str))
        hit_edges = ppa_siddha[ppa_siddha["IMPPAT_Phytochemical_identifier"].astype(str).isin(hit_cids)]
        affected_plants = sorted(set(hit_edges["Indian_Medicinal_plant"].astype(str)))
        per_alert[alert_name] = {
            "compounds_hit": int(len(hit_cids)),
            "plants_affected": int(len(affected_plants)),
            "plants_sample": affected_plants[:30],
        }

    # Explicit verification of Piper longum aristolactams & dioxoaporphines
    piper_pids = set(
        ppa_siddha.loc[ppa_siddha["Indian_Medicinal_plant"] == "Piper longum", "IMPPAT_Phytochemical_identifier"].astype(str)
    )
    piper_phy = phy_s[phy_s["imppat_phy_id"].astype(str).isin(piper_pids)].copy()
    al_pat = dict(PHYTOTOXIN_PATTERNS).get("aristolactam_core")
    aa_pat = dict(PHYTOTOXIN_PATTERNS).get("aristolochic_acid_core")
    piper_aristolactams: list[dict[str, Any]] = []
    for r in piper_phy.itertuples(index=False):
        smi = str(getattr(r, "canonical_smiles", "") or "")
        mol = Chem.MolFromSmiles(smi) if smi else None
        is_al = bool(mol is not None and al_pat is not None and mol.HasSubstructMatch(al_pat))
        is_aa = bool(mol is not None and aa_pat is not None and mol.HasSubstructMatch(aa_pat))
        if is_al or is_aa:
            piper_aristolactams.append(
                {
                    "imppat_phy_id": str(r.imppat_phy_id),
                    "chemical_name": str(r.chemical_name),
                    "canonical_smiles": smi,
                    "aristolactam_core_matched": is_al,
                    "aristolochic_acid_core_matched": is_aa,
                }
            )
    piper_aristolactams.sort(key=lambda x: x["chemical_name"])

    # Lexicon vs structural comparison across scored single plants
    lex_names = set(SCHEDULE_E1_AND_TOXIC_PLANTS.keys())
    gained_beyond_lexicon: list[dict[str, Any]] = []
    food_or_single_review_plants: list[dict[str, Any]] = []
    if df_sp_scored is not None and not df_sp_scored.empty:
        for row in df_sp_scored.to_dict(orient="records"):
            nm = str(row.get("canonical_name", ""))
            has_smarts = bool(row.get("structural_review_flag", False)) or (
                "SMARTS" in str(row.get("safety_rationale", ""))
            )
            if has_smarts and (nm not in lex_names):
                rec = {
                    "plant": nm,
                    "plant_id": str(row.get("formulation_id", "")),
                    "safety_score": row.get("safety_score"),
                    "safety_tier": str(row.get("safety_tier", "")),
                    "structural_review_flag": bool(row.get("structural_review_flag", False)),
                    "is_culinary_food_plant": nm.lower() in CULINARY_FOOD_AND_SPICE_PLANTS,
                    "safety_rationale": str(row.get("safety_rationale", "")),
                }
                gained_beyond_lexicon.append(rec)
                if rec["is_culinary_food_plant"] or "single-compound" in rec["safety_rationale"].lower():
                    food_or_single_review_plants.append(rec)

    gained_beyond_lexicon.sort(key=lambda x: (x["safety_score"], x["plant"]))
    food_or_single_review_plants.sort(key=lambda x: (x["safety_score"], x["plant"]))

    return {
        "provenance": "COMPUTED",
        "siddha_compounds_screened": int(len(phy_s)),
        "siddha_plants_evaluated": int(len(df_sp_scored)) if df_sp_scored is not None else 0,
        "per_smarts_alert_counts": per_alert,
        "piper_longum_aristolactam_verification": piper_aristolactams,
        "n_plants_gaining_structural_flag_beyond_lexicon": int(len(gained_beyond_lexicon)),
        "plants_gaining_structural_flag_beyond_lexicon": gained_beyond_lexicon,
        "n_food_or_single_compound_review_plants": int(len(food_or_single_review_plants)),
        "food_or_single_compound_review_plants": food_or_single_review_plants,
        "wording_policy": (
            "SMARTS substructure alerts are surfaced strictly as computational flags for expert review "
            "(not clinical toxicity assertions). Plant aristolactams are not aristolochic acid; "
            "IARC Group 1 applies specifically to aristolochic acids and AA-containing plants."
        ),
    }
