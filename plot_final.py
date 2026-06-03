import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# Final Figure 4 for MSIFA-PDFormer
# Visualization of Multi-Graph Structural Priors in MGSPA
#
# This script:
#   1) Builds A_topo from MadridCTX.rel
#   2) Builds A_dtw from cached PDFormer DTW matrix
#   3) Builds A_self as identity matrix
#   4) Fuses them using learned fusion_weights.npy
#   5) Plots a 2 × 2 publication-ready figure
# ============================================================

ROOT = Path("/home/zhangqun/PDFormer")

DATA_DIR = ROOT / "raw_data" / "MadridCTX"
GEO_PATH = DATA_DIR / "MadridCTX.geo"
REL_PATH = DATA_DIR / "MadridCTX.rel"

DTW_CACHE_PATH = ROOT / "libcity" / "cache" / "dataset_cache" / "dtw_MadridCTX.npy"

# 这里读取您刚刚从 checkpoint 提取出的真实融合权重
WEIGHT_PATH = ROOT / "figure4_mgspa_real" / "fusion_weights.npy"

OUT_DIR = ROOT / "figure4_mgspa_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 与训练配置保持一致
STRUCTURAL_DTW_TOPK = 20

# ============================================================
# Utility functions
# ============================================================

def row_normalize_np(A, eps=1e-8):
    A = np.asarray(A, dtype=np.float32).copy()
    A[~np.isfinite(A)] = 0
    A[A < 0] = 0
    row_sum = A.sum(axis=1, keepdims=True) + eps
    return A / row_sum


def build_topology_adj_from_rel(geo_path, rel_path):
    """
    Build topology/distance-based prior from MadridCTX.rel.
    This follows the logic in PDFormer.py:
        topo[finite_mask] = exp(-adj / scale)
        fill_diagonal(topo, 1.0)
        row_normalize(topo)
    """
    geo = pd.read_csv(geo_path)
    geo = geo.sort_values("geo_id").reset_index(drop=True)

    node_ids = geo["geo_id"].astype(int).values
    N = len(node_ids)
    id_to_idx = {gid: idx for idx, gid in enumerate(node_ids)}

    rel = pd.read_csv(rel_path)

    adj = np.full((N, N), np.inf, dtype=np.float32)

    for _, row in rel.iterrows():
        origin = int(row["origin_id"])
        dest = int(row["destination_id"])
        weight = float(row["weight"])

        if origin not in id_to_idx or dest not in id_to_idx:
            continue

        i = id_to_idx[origin]
        j = id_to_idx[dest]

        # 如果有重复边，保留较小 distance/cost
        adj[i, j] = min(adj[i, j], weight)

    topo = np.zeros_like(adj, dtype=np.float32)
    finite_mask = np.isfinite(adj)

    finite_vals = adj[finite_mask]
    if finite_vals.size > 0:
        scale = np.std(finite_vals) + 1e-8
        topo[finite_mask] = np.exp(-adj[finite_mask] / scale)

    np.fill_diagonal(topo, 1.0)
    topo = row_normalize_np(topo)

    return topo, node_ids


def build_dtw_adj_from_cache(dtw_path, topk=20):
    """
    Build DTW-based dynamic similarity graph from cached dtw_MadridCTX.npy.
    This follows the logic in PDFormer.py:
        fill diagonal as inf
        select top-k smallest DTW distances
        convert selected distances using exp(-distance / sigma)
        row normalize
    """
    dtw = np.load(dtw_path)
    dtw = np.asarray(dtw, dtype=np.float32)

    if dtw.ndim != 2 or dtw.shape[0] != dtw.shape[1]:
        raise ValueError(f"Invalid DTW matrix shape: {dtw.shape}")

    N = dtw.shape[0]
    dtw = np.where(np.isfinite(dtw), dtw, np.inf)
    np.fill_diagonal(dtw, np.inf)

    finite_vals = dtw[np.isfinite(dtw)]
    if finite_vals.size == 0:
        raise ValueError("DTW matrix has no finite off-diagonal values.")

    sigma = np.std(finite_vals) + 1e-8

    dtw_adj = np.zeros((N, N), dtype=np.float32)
    topk = max(1, min(int(topk), N - 1))

    for i in range(N):
        row = dtw[i]
        finite_idx = np.where(np.isfinite(row))[0]

        if finite_idx.size == 0:
            continue

        selected = finite_idx[np.argsort(row[finite_idx])[:topk]]
        dtw_adj[i, selected] = np.exp(-row[selected] / sigma)

    dtw_adj = row_normalize_np(dtw_adj)

    return dtw_adj


def robust_for_plot(A):
    """
    Normalize matrix for visualization only.
    Use robust percentile clipping to make sparse structures visible.
    """
    B = np.asarray(A, dtype=np.float32).copy()

    # 对 self-loop 这种单位矩阵，直接返回
    if np.count_nonzero(B) == B.shape[0] and np.allclose(B, np.eye(B.shape[0])):
        return B

    lo, hi = np.percentile(B, 1), np.percentile(B, 99.5)
    if hi <= lo:
        lo, hi = float(B.min()), float(B.max()) + 1e-8

    B = np.clip((B - lo) / (hi - lo + 1e-8), 0, 1)
    return B


# ============================================================
# 1. Build graph priors
# ============================================================

print("Building A_topo from MadridCTX.rel...")
A_topo, node_ids = build_topology_adj_from_rel(GEO_PATH, REL_PATH)

print("Building A_dtw from cached DTW matrix...")
if not DTW_CACHE_PATH.exists():
    raise FileNotFoundError(f"DTW cache not found: {DTW_CACHE_PATH}")

A_dtw = build_dtw_adj_from_cache(DTW_CACHE_PATH, topk=STRUCTURAL_DTW_TOPK)

print("Building A_self...")
N = A_topo.shape[0]
A_self = np.eye(N, dtype=np.float32)

if A_dtw.shape != A_topo.shape:
    raise ValueError(f"Shape mismatch: A_topo {A_topo.shape}, A_dtw {A_dtw.shape}")

print("Loading learned fusion weights...")
if not WEIGHT_PATH.exists():
    raise FileNotFoundError(
        f"fusion_weights.npy not found: {WEIGHT_PATH}\n"
        "Please run extract_mgspa_weights.py first."
    )

fusion_weights = np.load(WEIGHT_PATH).astype(np.float32).reshape(-1)

if fusion_weights.shape[0] != 3:
    raise ValueError(f"Expected 3 fusion weights, got {fusion_weights.shape}")

# Normalize again for safety
fusion_weights = fusion_weights / (fusion_weights.sum() + 1e-8)

print("Learned fusion weights [topology, DTW similarity, self-loop]:")
print(fusion_weights)

A_fused = (
    fusion_weights[0] * A_topo +
    fusion_weights[1] * A_dtw +
    fusion_weights[2] * A_self
)
A_fused = row_normalize_np(A_fused)

# Save matrices
np.save(OUT_DIR / "A_topo.npy", A_topo)
np.save(OUT_DIR / "A_dtw.npy", A_dtw)
np.save(OUT_DIR / "A_self.npy", A_self)
np.save(OUT_DIR / "A_fused.npy", A_fused)
np.save(OUT_DIR / "fusion_weights.npy", fusion_weights)
np.save(OUT_DIR / "node_ids.npy", node_ids)

print("Saved graph matrices to:", OUT_DIR)

# ============================================================
# 2. Plot final Figure 4
# ============================================================

print("Plotting final Figure 4...")

# Journal-style colormap
cmap = LinearSegmentedColormap.from_list(
    "mgspa_cmap",
    ["#F8FAFC", "#D8E8E8", "#8FC7C3", "#4F8FA3", "#213A5A"]
)

plot_mats = [
    robust_for_plot(A_topo),
    robust_for_plot(A_dtw),
    robust_for_plot(A_self),
    robust_for_plot(A_fused),
]

titles = [
    r"(a) Road topology prior $A_{topo}$",
    r"(b) DTW similarity prior $A_{dtw}$",
    r"(c) Self-loop prior $A_{self}=I$",
    r"(d) Fused structural prior $A_{fused}$",
]

descriptions = [
    "Physical road-network connectivity",
    "Functional similarity from historical traffic patterns",
    "Node identity preservation",
    "Learned softmax-weighted multi-graph fusion",
]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.4), dpi=300)
axes = axes.flatten()

for i, ax in enumerate(axes):
    im = ax.imshow(
        plot_mats[i],
        cmap=cmap,
        aspect="equal",
        interpolation="nearest"
    )

    ax.set_title(titles[i], fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Sensor index", fontsize=9)
    ax.set_ylabel("Sensor index", fontsize=9)
    ax.tick_params(axis="both", labelsize=7, length=2)

    ax.text(
        0.5, -0.15,
        descriptions[i],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#4A5568"
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#718096")

fig.suptitle(
    "Visualization of Multi-Graph Structural Priors in MGSPA",
    fontsize=15,
    fontweight="bold",
    y=0.985,
    color="#1A365D"
)

formula = (
    r"$A_{fused}=\mathrm{softmax}(\lambda)\cdot"
    r"[A_{topo}, A_{dtw}, A_{self}]$"
)

weight_text = (
    f"Learned fusion weights: topology = {fusion_weights[0]:.3f}, "
    f"DTW similarity = {fusion_weights[1]:.3f}, "
    f"self-loop = {fusion_weights[2]:.3f}"
)

fig.text(
    0.5, 0.040,
    formula,
    ha="center",
    va="center",
    fontsize=12.5,
    fontweight="bold",
    color="#1A365D"
)

fig.text(
    0.5, 0.014,
    weight_text,
    ha="center",
    va="center",
    fontsize=10,
    color="#4A5568"
)

plt.tight_layout(rect=[0.03, 0.065, 0.98, 0.95])

png_path = OUT_DIR / "Figure4_MGSPA_final.png"
pdf_path = OUT_DIR / "Figure4_MGSPA_final.pdf"
svg_path = OUT_DIR / "Figure4_MGSPA_final.svg"

plt.savefig(png_path, dpi=600, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.savefig(svg_path, bbox_inches="tight")
plt.close()

print("\nFigure saved:")
print(png_path)
print(pdf_path)
print(svg_path)

print("\nDone.")
