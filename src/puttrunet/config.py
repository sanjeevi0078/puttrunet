"""Central configuration, filesystem paths, and domain constants for PuttruNet."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PACKAGE_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PACKAGE_ROOT / "models"
NEO4J_DIR = PACKAGE_ROOT / "neo4j_import"
REPORTS_DIR = PACKAGE_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SALIENCY_DIR = REPORTS_DIR / "saliency_svgs"

DUCKDB_PATH = PROCESSED_DIR / "puttrunet.duckdb"

# Standard medicinal chemistry bioactivity potency cutoffs (molar)
NPACT_ACTIVE_CUTOFF_UM: float = 10.0     # <= 10 uM standard natural-product hit threshold
NPACT_POTENT_CUTOFF_UM: float = 1.0      # <= 1 uM high-potency sub-micromolar hit threshold

# Applicability Domain (Tanimoto Morgan ECFP4 similarity to NCI-60 training set)
AD_HIGH_CONFIDENCE_TANIMOTO: float = 0.40
AD_IN_DOMAIN_TANIMOTO: float = 0.28

# Classical Siddha Neoplastic / Proliferative Lexicon (for SFI & Siddha Plant Therapeutic Audit)
# Tier 1: Explicit carcinoma / malignant / undetermined tumour growth terms in Siddha texts
SIDDHA_CANCER_TIER1_TERMS: tuple[str, ...] = (
    "puttru",
    "putru",
    "purru",
    "vippuruthi",
    "vippuruti",
    "vipuruthi",
    "kazhalai",
    "kalalai",
    "cancer",
    "carcinoma",
    "malignant",
    "sarcoma",
    "leukemia",
    "leukaemia",
    "lymphoma",
    "melanoma",
    "neoplasm",
    "antineoplastic",
    "anticancer",
    "anti-cancer",
    "antitumor",
    "anti-tumor",
    "antitumour",
)

# Tier 2: Broader proliferative masses, indurated swellings, carbuncles, cysts (sensitivity tier)
SIDDHA_CANCER_TIER2_TERMS: tuple[str, ...] = (
    "pilavai",
    "silandhi",
    "silanthi",
    "cilanti",
    "arbuda",
    "granthi",
    "gulma",
    "tumor",
    "tumour",
    "adenoma",
    "papilloma",
    "polyp",
    "cyst",
    "fibroid",
    "carbuncle",
)

# ---------------------------------------------------------------------------
# Prioritisation & Ranking Weights
# Every constant below is an explicit a-priori domain weighting, NOT fitted
# on clinical or Bioinformation 2026 validation outcomes.
# ---------------------------------------------------------------------------

# Calibration threshold from NCI-60 benchmark (`PuttruGATv2_HGB_Ensemble`, validation-MCC calibrated)
ENSEMBLE_ACTIVE_THRESHOLD: float = 0.50

# Formulation efficacy composite weights (must sum to 1.0)
EFFICACY_WEIGHT_MEASURED: float = 0.45  # Design choice (heuristic prior), NOT a fitted value
EFFICACY_WEIGHT_PREDICTED: float = 0.40  # Design choice (heuristic prior), NOT a fitted value
EFFICACY_WEIGHT_TARGET: float = 0.15  # Design choice (heuristic prior), NOT a fitted value

# Measured NPACT potency sub-weights within compound potency indicator (sum = 1.0)
EFFICACY_MEAS_SUBWEIGHT_10UM: float = 0.65  # Design choice (heuristic prior), NOT a fitted value
EFFICACY_MEAS_SUBWEIGHT_1UM: float = 0.35  # Design choice (heuristic prior), NOT a fitted value

# Mix between continuous in-AD mean predicted probability and thresholded hit fraction (0.50 = equal mix)
EFFICACY_PRED_SUBWEIGHT_MEAN_PROB: float = 0.50  # Design choice (heuristic prior), NOT a fitted value

# Formulation top-lead compound evidence weights (must sum to 1.0)
LEAD_WEIGHT_NPACT: float = 0.50  # Design choice (heuristic prior), NOT a fitted value
LEAD_WEIGHT_PRED: float = 0.35  # Design choice (heuristic prior), NOT a fitted value
LEAD_WEIGHT_QED: float = 0.15  # Design choice (heuristic prior), NOT a fitted value

# Top-50 safe phytochemical shortlist priority weights
TOP_COMPOUND_WEIGHT_PRED: float = 0.45  # Design choice (heuristic prior), NOT a fitted value
TOP_COMPOUND_WEIGHT_NPACT: float = 0.35  # Design choice (heuristic prior), NOT a fitted value
TOP_COMPOUND_WEIGHT_QED: float = 0.20  # Design choice (heuristic prior), NOT a fitted value
TOP_COMPOUND_TOX_PENALTY_WEIGHT: float = 0.35  # Design choice (heuristic prior), NOT a fitted value
TOP_COMPOUND_CYP3A4_PENALTY_WEIGHT: float = 0.15  # Design choice (heuristic prior), NOT a fitted value

# Safety & DDI additive penalty weights and decision cutoffs
SAFETY_PENALTY_CRITICAL_METAL: float = 0.65  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_MODERATE_METAL: float = 0.30  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_LOW_MINERAL: float = 0.08  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_CARCINOGEN_BOTANICAL: float = 0.85  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_SCHEDULE_E1_HIGH: float = 0.45  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_SCHEDULE_E1_MODERATE: float = 0.25  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_SUDDHI_REQUIRED: float = 0.14  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_ARISTOLOCHIC_SMARTS: float = 0.80  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_ARISTOLACTAM_REVIEW: float = 0.20  # Non-AA aristolactam SMARTS expert-review flag (not carcinogenic claim)
SAFETY_PENALTY_ARISTOLOCHIC_UNCORROBORATED_REVIEW: float = 0.12  # Single-compound/culinary non-Aristolochiaceae AA flag
SAFETY_PENALTY_SMARTS_SINGLE_REVIEW: float = 0.10  # Single-compound PA/cardenolide review flag
SAFETY_PENALTY_OTHER_PHYTOTOXIN: float = 0.25  # Design choice (heuristic prior), NOT a fitted value
SAFETY_LEAD_TOX_THRESHOLD: float = 0.42  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_LEAD_TOX_WEIGHT: float = 0.22  # Design choice (heuristic prior), NOT a fitted value
SAFETY_CYP3A4_DDI_THRESHOLD: float = 0.45  # Design choice (heuristic prior), NOT a fitted value
SAFETY_PENALTY_CYP3A4_WEIGHT: float = 0.12  # Design choice (heuristic prior), NOT a fitted value
SAFETY_CAP_CONTRAINDICATED: float = 0.05  # Design choice (heuristic prior), NOT a fitted value
SAFETY_TIER_HIGH_RISK_CUTOFF: float = 0.45  # Design choice (heuristic prior), NOT a fitted value
SAFETY_TIER_CAUTION_CUTOFF: float = 0.78  # Design choice (heuristic prior), NOT a fitted value

