import numpy as np
import pandas as pd
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# Generate MGSPA graph priors for MadridCTX
# Files used:
#   raw_data/MadridCTX/MadridCTX.geo
#   raw_data/MadridCTX/MadridCTX.rel
#   raw_data/MadridCTX/MadridCTX.dyna
#
# Outputs:
#   mgspa_graphs/A_topo.npy
#   mgspa_graphs/A_dtw.npy
#   mgspa_graphs/A_self.npy
#   mgspa_graphs/A_fused.npy
#   mgspa_graphs/fusion_weights.npy
#   mgspa_graphs/node_ids.npy
# ============================================================

ROOT = Path("/home/zhangqun/PDFormer")
DATA_DIR = ROOT / "raw_data" / "MadridCTX"
OUT_DIR = ROOT / "mgspa_graphs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GEO_PATH = DATA_DIR / "MadridCTX.geo"
REL_PATH = DATA_DIR / "MadridCTX.rel"
DYNA_PATH = DATA_DIR / "MadridCTX.dyna"

TRAIN_RATE = 0.6
TOPK_TOPO = 10
TOPK_DTW = 10

# 如果您确认 MadridCTX.rel 里的 weight 是“距离”，改成 True。
# 如果 weight 已经是连接强度 / 相似度，保持 False。
REL_WEIGHT_IS_DISTANCE = False

# 如果没有训练后真实 learned lambda，就先用等权融合。
# 如果后续从 checkpoint 里导出了真实 lambda，可以替换这里。
LEARNED_LAMBDA = np.array([0.0, 0.0, 0.0], dtype=np.float32)
# 对应顺序：[A_topo, A_dtw, A_self]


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
        row = A[i].copy()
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
    return e / (e.sum() + 1e-8)


def simple_dtw_distance(x, y):
    """
    DTW distance for short 1D profiles.
    Here we use average daily profiles, so length is 24.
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


# ============================================================
# 1. Load geo and node order
# ============================================================

geo = pd.read_csv(GEO_PATH)
geo = geo.sort_values("geo_id").reset_index(drop=True)

node_ids = geo["geo_id"].astype(int).values
N = len(node_ids)
id_to_idx = {gid: idx for idx, gid in enumerate(node_ids)}

print("Number of nodes:", N)
print("First five node ids:", node_ids[:5])

np.save(OUT_DIR / "node_ids.npy", node_ids)


# ============================================================
# 2. Build A_topo from MadridCTX.rel
# ============================================================

rel = pd.read_csv(REL_PATH)

print("rel columns:", rel.columns.tolist())
print("rel shape:", rel.shape)

A_topo_raw = np.zeros((N, N), dtype=np.float32)

weights = rel["weight"].astype(float).values
sigma = np.std(weights) + 1e-8

for _, row in rel.iterrows():
    oi = int(row["origin_id"])
    dj = int(row["destination_id"])
    w = float(row["weight"])

    if oi not in id_to_idx or dj not in id_to_idx:
        continue

    i = id_to_idx[oi]
    j = id_to_idx[dj]

    if REL_WEIGHT_IS_DISTANCE:
        # If weight is a distance/cost, convert distance to similarity.
        sim = np.exp(-(w ** 2) / (sigma ** 2 + 1e-8))
    else:
        # If weight is already an edge strength/similarity.
        sim = w

    A_topo_raw[i, j] = max(A_topo_raw[i, j], sim)

A_topo = keep_topk(A_topo_raw, k=TOPK_TOPO, include_self=False)
A_topo = row_normalize(A_topo)

print("A_topo nonzero ratio:", np.count_nonzero(A_topo) / A_topo.size)


# ============================================================
# 3. Load traffic matrix from MadridCTX.dyna
# ============================================================

print("Loading dyna file...")
dyna = pd.read_csv(DYNA_PATH)

print("dyna columns:", dyna.columns.tolist())
print("dyna shape:", dyna.shape)

# Pivot to shape: time × node
traffic_df = dyna.pivot(index="time", columns="entity_id", values="traffic_intensity")

# Ensure column order follows geo_id order
traffic_df = traffic_df.reindex(columns=node_ids)

# Sort time
traffic_df = traffic_df.sort_index()

# Fill possible missing values
traffic_df = traffic_df.interpolate(method="linear", axis=0).ffill().bfill()

traffic = traffic_df.values.astype(np.float32)

print("Traffic matrix shape:", traffic.shape)
print("Traffic time range:", traffic_df.index[0], "to", traffic_df.index[-1])

T = traffic.shape[0]
train_T = int(T * TRAIN_RATE)
train_data = traffic[:train_T]

print("Training data shape for DTW:", train_data.shape)


# ============================================================
# 4. Build A_dtw from average daily profiles
# ============================================================

def build_daily_profile(data, period=24):
    """
    For hourly MadridCTX data, one day = 24 time steps.
    We compute one average daily traffic profile for each sensor.
    Output shape: N × 24.
    """
    T, N = data.shape
    usable_T = (T // period) * period
    data = data[:usable_T]

    # days × 24 × N
    data = data.reshape(-1, period, N)

    # 24 × N -> N × 24
    profile = np.nanmean(data, axis=0).T

    # z-score normalization per node
    mean = profile.mean(axis=1, keepdims=True)
    std = profile.std(axis=1, keepdims=True) + 1e-8
    profile = (profile - mean) / std

    return profile.astype(np.float32)


print("Building daily profiles...")
profiles = build_daily_profile(train_data, period=24)
print("Daily profile shape:", profiles.shape)

print("Computing pairwise DTW distances. This may take a few minutes...")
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

# Convert DTW distance to similarity
A_dtw_raw = np.exp(-D / sigma_d).astype(np.float32)
np.fill_diagonal(A_dtw_raw, 0)

A_dtw = keep_topk(A_dtw_raw, k=TOPK_DTW, include_self=False)
A_dtw = row_normalize(A_dtw)

print("A_dtw nonzero ratio:", np.count_nonzero(A_dtw) / A_dtw.size)


# ============================================================
# 5. Build A_self
# ============================================================

A_self = np.eye(N, dtype=np.float32)


# ============================================================
# 6. Fuse graphs
# ============================================================

fusion_weights = softmax(LEARNED_LAMBDA)

print("Fusion weights [topo, dtw, self]:", fusion_weights)

A_fused = (
    fusion_weights[0] * row_normalize(A_topo) +
    fusion_weights[1] * row_normalize(A_dtw) +
    fusion_weights[2] * row_normalize(A_self)
)

A_fused = row_normalize(A_fused)

print("A_fused nonzero ratio:", np.count_nonzero(A_fused) / A_fused.size)


# ============================================================
# 7. Save outputs
# ============================================================

np.save(OUT_DIR / "A_topo.npy", A_topo)
np.save(OUT_DIR / "A_dtw.npy", A_dtw)
np.save(OUT_DIR / "A_self.npy", A_self)
np.save(OUT_DIR / "A_fused.npy", A_fused)
np.save(OUT_DIR / "fusion_weights.npy", fusion_weights)

# Also save raw versions for inspection
np.save(OUT_DIR / "A_topo_raw.npy", A_topo_raw)
np.save(OUT_DIR / "A_dtw_raw.npy", A_dtw_raw)
np.save(OUT_DIR / "dtw_distance.npy", D)

print("\nSaved graph priors to:", OUT_DIR)
print("A_topo:", A_topo.shape)
print("A_dtw:", A_dtw.shape)
print("A_self:", A_self.shape)
print("A_fused:", A_fused.shape)
print("fusion_weights:", fusion_weights)

print("\nDone.")
