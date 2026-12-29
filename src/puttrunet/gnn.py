"""
PuttruGATv2 — Edge-Featured Graph Attention Network, Classical Baselines,
Probability Calibration, and Faithful Atom-Occlusion Attribution for NCI-60.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from puttrunet.chem import ATOM_FEAT_DIM, BOND_FEAT_DIM, MolGraph, smiles_to_graph


@dataclass
class BatchedMolGraph:
    x: torch.Tensor           # [total_nodes, ATOM_FEAT_DIM]
    edge_index: torch.Tensor  # [2, total_edges]
    edge_attr: torch.Tensor   # [total_edges, BOND_FEAT_DIM]
    batch: torch.Tensor       # [total_nodes] graph index 0..B-1
    num_graphs: int
    y: torch.Tensor | None = None

    def to(self, device: torch.device) -> "BatchedMolGraph":
        return BatchedMolGraph(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            batch=self.batch.to(device),
            num_graphs=self.num_graphs,
            y=self.y.to(device) if self.y is not None else None,
        )


def collate_mol_graphs(
    graphs: list[MolGraph],
    labels: list[float] | np.ndarray | None = None,
) -> BatchedMolGraph:
    xs: list[torch.Tensor] = []
    eis: list[torch.Tensor] = []
    eas: list[torch.Tensor] = []
    batches: list[torch.Tensor] = []
    node_offset = 0

    for g_idx, g in enumerate(graphs):
        n_nodes = g.x.size(0)
        xs.append(g.x)
        if g.edge_index.size(1) > 0:
            eis.append(g.edge_index + node_offset)
            eas.append(g.edge_attr)
        batches.append(torch.full((n_nodes,), g_idx, dtype=torch.long))
        node_offset += n_nodes

    x = torch.cat(xs, dim=0) if xs else torch.zeros((0, ATOM_FEAT_DIM), dtype=torch.float32)
    edge_index = torch.cat(eis, dim=1) if eis else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.cat(eas, dim=0) if eas else torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)
    batch = torch.cat(batches, dim=0) if batches else torch.zeros((0,), dtype=torch.long)
    y_t = (
        torch.tensor(np.asarray(labels, dtype=np.float32), dtype=torch.float32)
        if labels is not None
        else None
    )

    return BatchedMolGraph(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        batch=batch,
        num_graphs=len(graphs),
        y=y_t,
    )


def _segment_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segmented softmax over incoming edges per destination node."""
    # scores: [E, H], dst: [E]
    if scores.size(0) == 0:
        return scores
    heads = scores.size(1)
    dst_exp = dst.unsqueeze(1).expand(-1, heads)
    max_per_node = torch.full((num_nodes, heads), -1e9, dtype=scores.dtype, device=scores.device)
    max_per_node.scatter_reduce_(0, dst_exp, scores, reduce="amax", include_self=True)
    shifted = scores - max_per_node[dst]
    exp_scores = torch.exp(shifted.clamp(max=20.0))
    denom = torch.zeros((num_nodes, heads), dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, dst, exp_scores)
    return exp_scores / (denom[dst] + 1e-12)


class EdgeGATv2Layer(nn.Module):
    """Dynamic Multi-Head Graph Attention (GATv2) incorporating chemical bond features."""

    def __init__(self, hidden_dim: int, edge_dim: int, heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        assert hidden_dim % heads == 0
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.lin_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, heads, self.head_dim))

        self.lin_val = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_val_edge = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.lin_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.attn_vec)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = h.size(0)
        # Add self-loops with zero edge features so isolated atoms retain self-attention
        self_idx = torch.arange(num_nodes, device=h.device, dtype=torch.long)
        self_edges = torch.stack([self_idx, self_idx], dim=0)
        self_eattr = torch.zeros((num_nodes, edge_attr.size(1)), device=h.device, dtype=h.dtype)

        ei = torch.cat([edge_index, self_edges], dim=1)
        ea = torch.cat([edge_attr, self_eattr], dim=0)
        src, dst = ei[0], ei[1]

        hs = self.lin_src(h)[src].view(-1, self.heads, self.head_dim)
        hd = self.lin_dst(h)[dst].view(-1, self.heads, self.head_dim)
        he = self.lin_edge(ea).view(-1, self.heads, self.head_dim)

        logits = (F.leaky_relu(hs + hd + he, negative_slope=0.2) * self.attn_vec).sum(dim=-1)
        alpha = _segment_softmax(logits, dst, num_nodes)
        alpha = self.dropout(alpha)

        msg = (
            self.lin_val(h)[src].view(-1, self.heads, self.head_dim)
            + self.lin_val_edge(ea).view(-1, self.heads, self.head_dim)
        )
        weighted = (msg * alpha.unsqueeze(-1)).reshape(-1, self.hidden_dim)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, weighted)
        out = self.lin_out(F.silu(agg))
        return self.norm(h + self.dropout(out))


class GlobalAttentionReadout(nn.Module):
    """Learnable atom-level attentional pooling paired with mean & max graph pooling."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.SiLU(),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        gate_logits = self.gate(h)  # [N, 1]
        weights = _segment_softmax(gate_logits, batch, num_graphs)
        attn_pool = torch.zeros((num_graphs, h.size(1)), dtype=h.dtype, device=h.device)
        attn_pool.index_add_(0, batch, h * weights)

        mean_sum = torch.zeros((num_graphs, h.size(1)), dtype=h.dtype, device=h.device)
        mean_sum.index_add_(0, batch, h)
        counts = torch.zeros((num_graphs, 1), dtype=h.dtype, device=h.device)
        counts.index_add_(0, batch, torch.ones((h.size(0), 1), dtype=h.dtype, device=h.device))
        mean_pool = mean_sum / counts.clamp(min=1.0)

        max_pool = torch.full((num_graphs, h.size(1)), -1e9, dtype=h.dtype, device=h.device)
        batch_exp = batch.unsqueeze(1).expand_as(h)
        max_pool.scatter_reduce_(0, batch_exp, h, reduce="amax", include_self=True)
        max_pool = torch.where(max_pool < -1e8, torch.zeros_like(max_pool), max_pool)

        return torch.cat([attn_pool, mean_pool, max_pool], dim=-1)


class PuttruGATv2(nn.Module):
    """
    Edge-Featured Multi-Layer Graph Attention Network with Jumping Knowledge
    and Post-Hoc Temperature Calibration for Anticancer Activity Prediction.
    """

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        bond_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [EdgeGATv2Layer(hidden_dim, bond_dim, heads=heads, dropout=dropout) for _ in range(num_layers)]
        )
        jk_dim = hidden_dim * num_layers
        self.jk_proj = nn.Sequential(
            nn.Linear(jk_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.readout = GlobalAttentionReadout(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def forward_logits(self, bg: BatchedMolGraph) -> torch.Tensor:
        h = self.atom_encoder(bg.x)
        layer_outputs: list[torch.Tensor] = []
        for layer in self.layers:
            h = layer(h, bg.edge_index, bg.edge_attr)
            layer_outputs.append(h)
        h_jk = self.jk_proj(torch.cat(layer_outputs, dim=-1))
        g_emb = self.readout(h_jk, bg.batch, bg.num_graphs)
        return self.head(g_emb).squeeze(-1)

    def predict_proba(self, bg: BatchedMolGraph) -> torch.Tensor:
        logits = self.forward_logits(bg)
        temp = self.temperature.clamp(min=0.05, max=10.0)
        return torch.sigmoid(logits / temp)

    def calibrate_temperature(self, val_logits: torch.Tensor, val_y: torch.Tensor) -> float:
        """Fit Platt/Temperature scalar T > 0 minimizing validation BCE loss."""
        log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        logits_cpu = val_logits.detach().cpu().float()
        y_cpu = val_y.detach().cpu().float()
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(log_t).clamp(min=0.05, max=10.0)
            loss = F.binary_cross_entropy_with_logits(logits_cpu / t, y_cpu)
            loss.backward()
            return loss

        opt.step(closure)
        best_t = float(torch.exp(log_t).clamp(min=0.05, max=10.0).item())
        self.temperature.fill_(best_t)
        return best_t


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def optimal_mcc_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr = 0.5
    best_mcc = -2.0
    for thr in np.linspace(0.15, 0.85, 71):
        preds = (y_prob >= thr).astype(int)
        if preds.min() == preds.max():
            continue
        m = matthews_corrcoef(y_true, preds)
        if m > best_mcc:
            best_mcc = m
            best_thr = float(thr)
    return best_thr


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, MCC, Brier Score, ECE + stratified bootstrap 95% CIs."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    preds = (y_prob >= threshold).astype(int)

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    mcc = float(matthews_corrcoef(y_true, preds)) if preds.min() != preds.max() else 0.0
    brier = float(brier_score_loss(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    boot_auroc: list[float] = []
    boot_auprc: list[float] = []
    boot_mcc: list[float] = []

    if len(pos_idx) > 2 and len(neg_idx) > 2 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            sp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            sn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([sp, sn])
            yt, yp = y_true[idx], y_prob[idx]
            boot_auroc.append(float(roc_auc_score(yt, yp)))
            boot_auprc.append(float(average_precision_score(yt, yp)))
            pr = (yp >= threshold).astype(int)
            boot_mcc.append(float(matthews_corrcoef(yt, pr)) if pr.min() != pr.max() else 0.0)

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {
        "n_samples": int(len(y_true)),
        "prevalence": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 4),
        "auroc": round(auroc, 4),
        "auroc_95ci": _ci(boot_auroc),
        "auprc": round(auprc, 4),
        "auprc_95ci": _ci(boot_auprc),
        "mcc": round(mcc, 4),
        "mcc_95ci": _ci(boot_mcc),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
    }


def compute_atom_occlusion_attributions(
    model: PuttruGATv2,
    smiles: str,
    device: torch.device | None = None,
) -> tuple[float, list[float]] | None:
    """
    Exact counterfactual atom-occlusion saliency (matching DPD-Cancer arXiv:2603.26114):
    Delta_p(v) = P(active | G) - P(active | G with atom v & incident bond features masked).
    """
    g = smiles_to_graph(smiles)
    if g is None:
        return None
    dev = device or next(model.parameters()).device
    model.eval()
    n_atoms = g.x.size(0)

    perturbed: list[MolGraph] = [g]
    for atom_idx in range(n_atoms):
        x_occ = g.x.clone()
        x_occ[atom_idx] = 0.0
        ea_occ = g.edge_attr.clone()
        if g.edge_index.size(1) > 0:
            inc_mask = (g.edge_index[0] == atom_idx) | (g.edge_index[1] == atom_idx)
            ea_occ[inc_mask] = 0.0
        perturbed.append(MolGraph(x=x_occ, edge_index=g.edge_index, edge_attr=ea_occ, smiles=smiles))

    bg = collate_mol_graphs(perturbed).to(dev)
    with torch.no_grad():
        probs = model.predict_proba(bg).detach().cpu().numpy()

    base_prob = float(probs[0])
    deltas = [float(base_prob - probs[i + 1]) for i in range(n_atoms)]
    return base_prob, deltas


def render_saliency_svg(
    smiles: str,
    atom_deltas: list[float],
    out_svg_path: Path | None = None,
    width: int = 480,
    height: int = 340,
) -> str | None:
    """Render RDKit 2D structure SVG highlighting pro-anticancer pharmacophore atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() != len(atom_deltas):
        return None

    arr = np.asarray(atom_deltas, dtype=float)
    scale = max(float(np.abs(arr).max()), 1e-4)
    normed = np.clip(arr / scale, -1.0, 1.0)

    highlight_atoms: list[int] = []
    atom_colors: dict[int, tuple[float, float, float]] = {}
    atom_radii: dict[int, float] = {}

    for idx, val in enumerate(normed):
        if abs(val) >= 0.15:
            highlight_atoms.append(idx)
            intensity = float(min(abs(val), 1.0))
            if val > 0:
                # Positive contribution to anticancer activity -> emerald/teal highlight
                atom_colors[idx] = (1.0 - 0.65 * intensity, 0.95 - 0.15 * intensity, 1.0 - 0.50 * intensity)
            else:
                # Attenuating contribution -> warm amber/coral highlight
                atom_colors[idx] = (1.0, 1.0 - 0.45 * intensity, 1.0 - 0.55 * intensity)
            atom_radii[idx] = 0.25 + 0.22 * intensity

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addAtomIndices = False
    opts.bondLineWidth = 2.0
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=[],
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    if out_svg_path is not None:
        out_svg_path.parent.mkdir(parents=True, exist_ok=True)
        out_svg_path.write_text(svg, encoding="utf-8")
    return svg


def build_rf_baseline(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def build_hgb_baseline(seed: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=63,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )
