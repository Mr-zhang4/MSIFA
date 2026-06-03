import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# Figure 4: Real-data visualization of MGSPA structural priors
# Dataset: MadridCTX
# Author: generated for MSIFA-PDFormer paper
# ============================================================

ROOT = Path("/home/zhangqun/PDFormer")
DATA_DIR = ROOT / "raw_data" / "MadridCTX"
OUT_DIR = ROOT / "figure4_mgspa_real"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GEO_PATH = DATA_DIR / "MadridCTX.geo"
REL_PATH = DATA_DIR / "MadridCTX.rel"
DYNA_PATH = DATA_DIR / "MadridCTX.dyna"

# -----------------------------
# Basic settings
# -----------------------------
TRAIN_RATE = 0.6
TOPK_TOPO = 10
TOPK_DTW = 10

# 如果 rel.weight 是距离，改成 True；
# 如果 rel.weight 已经是连接强度或相似度，保持 False。
REL_WEIGHT_IS_DISTANCE = False

# 没有真实训练得到的 lambda 时，先用等权融合。
# 顺序为 [A_topo, A_dtw, A_self]
LEARNED_LAMBDA = np.array([0.0, 0.0, 0.0], dtype=np.float32)


# ============================================================
# Utility functions
# ============================================================

def row_normalize(A, eps=1e-8):
    A = np.asarray(A, dtype=np.float32)
    A[A < 0] = 0
    row_sum = A.sum(axis=1, keepdims=True) + eps
    return A / row_sum


def keep_topk(A, k=10, include_self=False):
    A = np.asarray(A, dtype=np.float32).copy()
    N = A.shape[0]

    if not include_self:
        np.fill_diagonal(A, 0)

    B = np.zeros_like(A, dtype=np.float32)

    for i in range(N):
        row = A[i]
        if np.all(row == 0):
            continue
        idx = np.argsort(row)[-k:]
        B[i, idx] = row[idx]

    if include_self:
        np.fill_diagonal(B, 1.0)

    return B


def softmax(x):
    x = np.asarray(x, dtype=np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-8)


def simple_dtw_distance(x, y):
    """
    DTW distance for short average daily profiles.
    For hourly data, each profile length is 24, so this is fast enough.
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    n, m = len(x), len(y)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            cost = abs(xi - y[j - 1])
            dp[i, j] = cost + min(
                dp[i - 1, j],
                dp[i, j - 1],
                dp[i - 1, j - 1]
            )

    return float(dp[n, m])


def build_daily_profile(data, period=24):
    """
    Hourly data: 24 time steps per day.
    Output: N × 24 average daily traffic profile.
    """
    T, N = data.shape
    usable_T = (T // period) * period
    data = data[:usable_T]

    data = data.reshape(-1, period, N)  # days × 24 × N
    profile = np.nanmean(data, axis=0).T  # N × 24

    # z-score for each node
    mean = profile.mean(axis=1, keepdims=True)
    std = profile.std(axis=1, keepdims=True) + 1e-8
    profile = (profile - mean) / std

    return profile.astype(np.float32)


def robust_for_plot(A):
    """
    Normalize matrix for visualization only.
    """
    B = np.asarray(A, dtype=np.float32).copy()
    lo, hi = np.percentile(B, 1), np.percentile(B, 99)
    if hi <= lo:
        hi = B.max() + 1e-8
        lo = B.min()
    B = np.clip((B - lo) / (hi - lo + 1e-8), 0, 1)
    return B


# ============================================================
# 1. Load node information
# ============================================================

print("Loading geo file...")
geo = pd.read_csv(GEO_PATH)
geo = geo.sort_values("geo_id").reset_index(drop=True)

node_ids = geo["geo_id"].astype(int).values
N = len(node_ids)
id_to_idx = {gid: idx for idx, gid in enumerate(node_ids)}

print(f"Number of nodes: {N}")
print("First five node ids:", node_ids[:5])


# ============================================================
# 2. Build A_topo from MadridCTX.rel
# ============================================================

print("\nBuilding A_topo from MadridCTX.rel...")
rel = pd.read_csv(REL_PATH)

A_topo_raw = np.zeros((N, N), dtype=np.float32)

rel_weights = rel["weight"].astype(float).values
sigma_rel = np.std(rel_weights) + 1e-8

for _, row in rel.iterrows():
    origin = int(row["origin_id"])
    dest = int(row["destination_id"])
    w = float(row["weight"])

    if origin not in id_to_idx or dest not in id_to_idx:
        continue

    i = id_to_idx[origin]
    j = id_to_idx[dest]

    if REL_WEIGHT_IS_DISTANCE:
        sim = np.exp(-(w ** 2) / (sigma_rel ** 2 + 1e-8))
    else:
        sim = w

    A_topo_raw[i, j] = max(A_topo_raw[i, j], sim)

A_topo = keep_topk(A_topo_raw, k=TOPK_TOPO, include_self=False)
A_topo = row_normalize(A_topo)

print("A_topo shape:", A_topo.shape)
print("A_topo nonzero ratio:", np.count_nonzero(A_topo) / A_topo.size)


# ============================================================
# 3. Load traffic matrix from MadridCTX.dyna
# ============================================================

print("\nLoading traffic data from MadridCTX.dyna...")
dyna = pd.read_csv(DYNA_PATH)

traffic_df = dyna.pivot(
    index="time",
    columns="entity_id",
    values="traffic_intensity"
)

traffic_df = traffic_df.reindex(columns=node_ids)
traffic_df = traffic_df.sort_index()
traffic_df = traffic_df.interpolate(method="linear", axis=0).ffill().bfill()

traffic = traffic_df.values.astype(np.float32)

print("Traffic matrix shape:", traffic.shape)
print("Time range:", traffic_df.index[0], "to", traffic_df.index[-1])

T = traffic.shape[0]
train_T = int(T * TRAIN_RATE)
train_data = traffic[:train_T]

print("Training data used for DTW:", train_data.shape)


# ============================================================
# 4. Build A_dtw from average daily traffic profiles
# ============================================================

print("\nBuilding daily profiles for DTW...")
profiles = build_daily_profile(train_data, period=24)

print("Daily profile shape:", profiles.shape)
print("Computing pairwise DTW distances...")

D = np.zeros((N, N), dtype=np.float32)

for i in range(N):
    if i % 20 == 0:
        print(f"DTW progress: {i}/{N}")

    for j in range(i + 1, N):
        d = simple_dtw_distance(profiles[i], profiles[j])
        D[i, j] = d
        D[j, i] = d

nonzero_d = D[D > 0]
sigma_d = np.median(nonzero_d) + 1e-8

A_dtw_raw = np.exp(-D / sigma_d).astype(np.float32)
np.fill_diagonal(A_dtw_raw, 0)

A_dtw = keep_topk(A_dtw_raw, k=TOPK_DTW, include_self=False)
A_dtw = row_normalize(A_dtw)

print("A_dtw shape:", A_dtw.shape)
print("A_dtw nonzero ratio:", np.count_nonzero(A_dtw) / A_dtw.size)


# ============================================================
# 5. Build A_self and A_fused
# ============================================================

print("\nBuilding A_self and A_fused...")

A_self = np.eye(N, dtype=np.float32)

fusion_weights = softmax(LEARNED_LAMBDA)
print("Fusion weights [topology, DTW, self-loop]:", fusion_weights)

A_fused = (
    fusion_weights[0] * row_normalize(A_topo) +
    fusion_weights[1] * row_normalize(A_dtw) +
    fusion_weights[2] * row_normalize(A_self)
)
A_fused = row_normalize(A_fused)

print("A_fused shape:", A_fused.shape)
print("A_fused nonzero ratio:", np.count_nonzero(A_fused) / A_fused.size)


# ============================================================
# 6. Save matrices
# ============================================================

np.save(OUT_DIR / "A_topo.npy", A_topo)
np.save(OUT_DIR / "A_dtw.npy", A_dtw)
np.save(OUT_DIR / "A_self.npy", A_self)
np.save(OUT_DIR / "A_fused.npy", A_fused)
np.save(OUT_DIR / "fusion_weights.npy", fusion_weights)
np.save(OUT_DIR / "dtw_distance.npy", D)
np.save(OUT_DIR / "node_ids.npy", node_ids)

print("\nSaved matrices to:", OUT_DIR)


# ============================================================
# 7. Plot Figure 4
# ============================================================

print("\nPlotting Figure 4...")

# Publication-style custom colormap
cmap = LinearSegmentedColormap.from_list(
    "mgspa_cmap",
    ["#F7FAFC", "#B8D8D8", "#5FA8A3", "#315C72", "#1F2D3D"]
)

fig = plt.figure(figsize=(16, 7.6), dpi=300)

gs = fig.add_gridspec(
    2, 4,
    height_ratios=[1.0, 0.18],
    hspace=0.28,
    wspace=0.25
)

matrices = [
    robust_for_plot(A_topo),
    robust_for_plot(A_dtw),
    robust_for_plot(A_self),
    robust_for_plot(A_fused),
]

titles = [
    "(a) Road topology prior $A_{topo}$",
    "(b) DTW similarity prior $A_{dtw}$",
    "(c) Self-loop prior $A_{self}$",
    "(d) Fused structural prior $A_{fused}$",
]

descriptions = [
    "Physical road-network connectivity",
    "Historical traffic-pattern similarity",
    "Node-specific identity preservation",
    "Softmax-weighted multi-graph fusion",
]

for idx in range(4):
    ax = fig.add_subplot(gs[0, idx])
    im = ax.imshow(matrices[idx], cmap=cmap, aspect="equal", interpolation="nearest")
    ax.set_title(titles[idx], fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Sensor index", fontsize=9)
    ax.set_ylabel("Sensor index", fontsize=9)
    ax.tick_params(axis="both", labelsize=7, length=2)

    # Add short description under each heatmap
    ax.text(
        0.5, -0.16,
        descriptions[idx],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#4A5568"
    )

    # Thin border
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#718096")

# Bottom text: fusion formula and weights
ax_text = fig.add_subplot(gs[1, :])
ax_text.axis("off")

formula_text = (
    r"$A_{fused}=\mathrm{softmax}(\lambda)\cdot"
    r"[A_{topo}, A_{dtw}, A_{self}]$"
)

weight_text = (
    f"Fusion weights: topology = {fusion_weights[0]:.3f}, "
    f"DTW similarity = {fusion_weights[1]:.3f}, "
    f"self-loop = {fusion_weights[2]:.3f}"
)

ax_text.text(
    0.5, 0.70,
    formula_text,
    ha="center",
    va="center",
    fontsize=13,
    fontweight="bold",
    color="#1A365D"
)

ax_text.text(
    0.5, 0.25,
    weight_text,
    ha="center",
    va="center",
    fontsize=10.5,
    color="#4A5568"
)

fig.suptitle(
    "Visualization of Multi-Graph Structural Priors in MGSPA",
    fontsize=16,
    fontweight="bold",
    y=0.985,
    color="#1A365D"
)

fig.text(
    0.5, 0.925,
    "MGSPA integrates physical topology, DTW-based dynamic similarity, and self-loop priors to enhance PDFormer hidden representations.",
    ha="center",
    va="center",
    fontsize=10.5,
    color="#4A5568"
)

png_path = OUT_DIR / "Figure4_MGSPA_real.png"
pdf_path = OUT_DIR / "Figure4_MGSPA_real.pdf"
svg_path = OUT_DIR / "Figure4_MGSPA_real.svg"

plt.savefig(png_path, dpi=600, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.savefig(svg_path, bbox_inches="tight")
plt.close()

print("\nFigure saved:")
print(png_path)
print(pdf_path)
print(svg_path)

print("\nDone.")
