"""
Cheminformatics Standardization, Structural Alerts, Applicability Domain,
and Molecular Graph Featurization Engine (RDKit + PyTorch).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

HEAVY_METALS: frozenset[str] = frozenset(
    {"Hg", "As", "Pb", "Cd", "Tl", "Sb", "Bi", "Cr", "Ni", "Co", "Cu", "Au", "Ag", "Sn", "V"}
)

ATOM_SYMBOLS: list[str] = [
    "C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "B", "Si", "Se", "Na", "K", "Ca",
]
HYBRIDIZATIONS: list[Any] = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRAL_TAGS: list[Any] = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]
BOND_TYPES: list[Any] = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO: list[Any] = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

ATOM_FEAT_DIM: int = (len(ATOM_SYMBOLS) + 1) + 7 + 5 + 4 + (len(HYBRIDIZATIONS) + 1) + 1 + 5 + 1 + 1  # 41
BOND_FEAT_DIM: int = len(BOND_TYPES) + 1 + 1 + len(BOND_STEREO)  # 12

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)

_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)


@dataclass(frozen=True)
class StandardizedMolecule:
    canonical_smiles: str
    inchikey: str
    inchikey14: str
    murcko_scaffold: str
    mw: float
    logp: float
    tpsa: float
    hbd: int
    hba: int
    rot_bonds: int
    ring_count: int
    fsp3: float
    qed: float
    lipinski_violations: int
    veber_pass: bool
    pains_alert: str
    brenk_alert: str
    heavy_metal_atoms: str


def _one_hot(val: Any, choices: list[Any], include_other: bool = True) -> list[float]:
    vec = [0.0] * (len(choices) + (1 if include_other else 0))
    try:
        idx = choices.index(val)
        vec[idx] = 1.0
    except ValueError:
        if include_other:
            vec[-1] = 1.0
    return vec


def standardize_smiles(smiles: str, strip_salts: bool = True) -> StandardizedMolecule | None:
    """Parse, sanitize, standardize, and compute structural/ADMET properties for a SMILES string."""
    if not smiles or not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s or s == "-":
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None

    metals_present = sorted({atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() in HEAVY_METALS})

    if strip_salts and mol.GetNumAtoms() > 1:
        try:
            mol = _LARGEST_FRAG.choose(mol)
        except Exception:
            pass

    try:
        Chem.SanitizeMol(mol)
        can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        ik = Chem.MolToInchiKey(mol)
    except Exception:
        return None

    if not ik or len(ik) < 14:
        return None

    try:
        scaf_smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf_smi = ""

    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))
    rings = int(Lipinski.RingCount(mol))
    fsp3 = float(Lipinski.FractionCSP3(mol))
    try:
        qed_val = float(QED.qed(mol))
    except Exception:
        qed_val = float("nan")

    lip_v = sum([mw > 500.0, logp > 5.0, hbd > 5, hba > 10])
    veber_ok = (rot <= 10) and (tpsa <= 140.0)

    pains_match = _PAINS_CATALOG.GetFirstMatch(mol)
    pains_str = pains_match.GetDescription() if pains_match is not None else ""

    brenk_match = _BRENK_CATALOG.GetFirstMatch(mol)
    brenk_str = brenk_match.GetDescription() if brenk_match is not None else ""

    return StandardizedMolecule(
        canonical_smiles=can_smi,
        inchikey=ik,
        inchikey14=ik[:14],
        murcko_scaffold=scaf_smi,
        mw=round(mw, 3),
        logp=round(logp, 3),
        tpsa=round(tpsa, 3),
        hbd=hbd,
        hba=hba,
        rot_bonds=rot,
        ring_count=rings,
        fsp3=round(fsp3, 3),
        qed=round(qed_val, 4) if not np.isnan(qed_val) else 0.0,
        lipinski_violations=lip_v,
        veber_pass=veber_ok,
        pains_alert=pains_str,
        brenk_alert=brenk_str,
        heavy_metal_atoms="|".join(metals_present),
    )


def morgan_fp_bitvect(smiles: str):
    """Return RDKit ExplicitBitVect (ECFP4, 2048 bits) or None."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return _MORGAN_GEN.GetFingerprint(mol)


def morgan_plus_physchem_matrix(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Featurize a list of SMILES into 2057-dim vectors (2048-bit Morgan ECFP4 + 9 scaled 2D descriptors).
    Returns (features [N_valid, 2057], valid_mask [N]).
    """
    n = len(smiles_list)
    valid_mask = np.zeros(n, dtype=bool)
    rows: list[np.ndarray] = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is None:
            continue
        fp_arr = _MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        desc = np.array(
            [
                Descriptors.MolWt(mol) / 500.0,
                Crippen.MolLogP(mol) / 5.0,
                Descriptors.TPSA(mol) / 140.0,
                Lipinski.NumHDonors(mol) / 5.0,
                Lipinski.NumHAcceptors(mol) / 10.0,
                Lipinski.NumRotatableBonds(mol) / 10.0,
                Lipinski.RingCount(mol) / 5.0,
                Lipinski.FractionCSP3(mol),
                Lipinski.NumAromaticRings(mol) / 4.0,
            ],
            dtype=np.float32,
        )
        desc = np.nan_to_num(desc, nan=0.0, posinf=5.0, neginf=-5.0)
        rows.append(np.concatenate([fp_arr, desc]))
        valid_mask[i] = True

    if not rows:
        return np.zeros((0, 2057), dtype=np.float32), valid_mask
    return np.vstack(rows), valid_mask


def atom_features(atom: Chem.Atom) -> list[float]:
    feats: list[float] = []
    feats.extend(_one_hot(atom.GetSymbol(), ATOM_SYMBOLS, include_other=True))             # 16
    feats.extend(_one_hot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5], include_other=True))  # 7
    fc = max(-2, min(2, atom.GetFormalCharge()))
    feats.extend(_one_hot(fc, [-2, -1, 0, 1, 2], include_other=False))                     # 5
    feats.extend(_one_hot(atom.GetChiralTag(), CHIRAL_TAGS, include_other=False))          # 4
    feats.extend(_one_hot(atom.GetHybridization(), HYBRIDIZATIONS, include_other=True))    # 6
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)                                     # 1
    feats.extend(_one_hot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4], include_other=False))  # 5
    feats.append(1.0 if atom.IsInRing() else 0.0)                                          # 1
    feats.append(float(atom.GetMass()) * 0.01)                                             # 1
    return feats  # total = 46


ATOM_FEAT_DIM = 46


def bond_features(bond: Chem.Bond) -> list[float]:
    feats: list[float] = []
    feats.extend(_one_hot(bond.GetBondType(), BOND_TYPES, include_other=False))            # 4
    feats.append(1.0 if bond.GetIsConjugated() else 0.0)                                   # 1
    feats.append(1.0 if bond.IsInRing() else 0.0)                                          # 1
    feats.extend(_one_hot(bond.GetStereo(), BOND_STEREO, include_other=False))             # 6
    return feats  # total = 12


@dataclass
class MolGraph:
    x: torch.Tensor           # [num_nodes, ATOM_FEAT_DIM]
    edge_index: torch.Tensor  # [2, num_edges]
    edge_attr: torch.Tensor   # [num_edges, BOND_FEAT_DIM]
    smiles: str


def smiles_to_graph(smiles: str) -> MolGraph | None:
    """Convert SMILES string into an atom/bond-featured directed graph for PuttruGATv2."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x_list = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(x_list, dtype=torch.float32)

    src_list: list[int] = []
    dst_list: list[int] = []
    e_attr_list: list[list[float]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        src_list.extend([u, v])
        dst_list.extend([v, u])
        e_attr_list.extend([bf, bf])

    if src_list:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(e_attr_list, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    return MolGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


def compute_tanimoto_applicability_domain(
    query_smiles: list[str],
    reference_smiles: list[str],
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute nearest-neighbor Tanimoto similarity (ECFP4) of each query molecule
    against a reference training chemical space (e.g., NCI-60 training split).

    Returns:
      max_sim: [N_query] maximum Tanimoto similarity to training set
      topk_mean_sim: [N_query] mean of top-k similarities to training set
    """
    ref_fps = [fp for smi in reference_smiles if (fp := morgan_fp_bitvect(smi)) is not None]
    n_q = len(query_smiles)
    max_sim = np.zeros(n_q, dtype=np.float32)
    topk_sim = np.zeros(n_q, dtype=np.float32)
    if not ref_fps:
        return max_sim, topk_sim

    k = min(top_k, len(ref_fps))
    for i, smi in enumerate(query_smiles):
        qfp = morgan_fp_bitvect(smi)
        if qfp is None:
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, ref_fps), dtype=np.float32)
        max_sim[i] = float(sims.max())
        if k == 1:
            topk_sim[i] = max_sim[i]
        else:
            part = np.partition(sims, -k)[-k:]
            topk_sim[i] = float(part.mean())

    return max_sim, topk_sim
