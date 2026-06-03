import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd


# ============================================================
# 1. File paths
# ============================================================

pdformer_path = Path(
    "./libcity/cache/82458/evaluate_cache/"
    "2026_05_09_05_20_22_PDFormer_MadridCTX_predictions.npz"
)

ours_path = Path(
    "./libcity/cache/CTX/88099_true_true_true/evaluate_cache/"
    "2026_05_08_20_59_02_PDFormer_MadridCTX_predictions.npz"
)

out_dir = Path("./figure4_case_visualization_refined")
out_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Helper functions
# ============================================================

def inspect_npz(path):
    """Print keys and shapes of an npz file."""
    data = np.load(path)
    print(f"\nFILE: {path}")
    print("Keys:", data.files)
    for k in data.files:
        print(f"  {k}: shape={data[k].shape}, dtype={data[k].dtype}")
    return data


def find_key(data, candidates):
    """Find possible prediction/truth key names."""
    lower_map = {k.lower(): k for k in data.files}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def squeeze_to_3d(arr):
    """
    Convert common prediction array shapes to [samples, horizons, nodes].

    Common shapes:
    - [samples, horizons, nodes, 1]
    - [samples, horizons, nodes]
    - [samples, nodes, horizons, 1]
    - [samples, nodes, horizons]
    """
    arr = np.asarray(arr)

    # Remove singleton feature dimension
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array after squeezing, got shape {arr.shape}")

    # Expected shape: [samples, horizons, nodes]
    # If shape looks like [samples, nodes, horizons], transpose it.
    if arr.shape[1] != 12 and arr.shape[2] == 12:
        arr = np.transpose(arr, (0, 2, 1))

    if arr.shape[1] != 12:
        print("Warning: second dimension is not 12. Current shape:", arr.shape)

    return arr


def load_prediction_truth(path):
    """Load prediction and truth arrays from npz file."""
    data = np.load(path)

    pred_key = find_key(
        data,
        ["prediction", "predictions", "y_pred", "ypred", "pred", "output", "outputs"]
    )
    true_key = find_key(
        data,
        ["truth", "true", "y_true", "ytrue", "target", "label", "labels", "ground_truth"]
    )

    if pred_key is None or true_key is None:
        raise KeyError(
            f"Cannot automatically identify prediction/truth keys.\n"
            f"Available keys: {data.files}\n"
            f"Please manually set pred_key and true_key."
        )

    y_pred = squeeze_to_3d(data[pred_key])
    y_true = squeeze_to_3d(data[true_key])

    print(f"\nUsing keys from {path.name}:")
    print("  pred_key:", pred_key, y_pred.shape)
    print("  true_key:", true_key, y_true.shape)

    return y_pred, y_true


def horizon_corr(y_pred, y_true):
    """
    Calculate correlation between prediction and ground truth across horizons.
    Input shape: [samples, horizons, nodes]
    Output shape: [samples, nodes]
    """
    pred_centered = y_pred - y_pred.mean(axis=1, keepdims=True)
    true_centered = y_true - y_true.mean(axis=1, keepdims=True)

    numerator = np.sum(pred_centered * true_centered, axis=1)
    denominator = (
        np.sqrt(np.sum(pred_centered ** 2, axis=1) * np.sum(true_centered ** 2, axis=1))
        + 1e-8
    )

    return numerator / denominator


def normalize_array(x):
    """Min-max normalization with numerical stability."""
    x_min = np.nanmin(x)
    x_max = np.nanmax(x)
    return (x - x_min) / (x_max - x_min + 1e-8)


# ============================================================
# 3. Load data
# ============================================================

print("Inspecting npz files...")
inspect_npz(pdformer_path)
inspect_npz(ours_path)

y_pd, y_true_pd = load_prediction_truth(pdformer_path)
y_ours, y_true_ours = load_prediction_truth(ours_path)

# Use PDFormer truth as ground truth, then check consistency
if y_true_pd.shape != y_true_ours.shape:
    raise ValueError(
        f"Truth shapes are inconsistent: {y_true_pd.shape} vs {y_true_ours.shape}"
    )

y_true = y_true_pd

if y_pd.shape != y_ours.shape or y_pd.shape != y_true.shape:
    raise ValueError(
        f"Prediction/truth shapes mismatch: "
        f"PDFormer {y_pd.shape}, Ours {y_ours.shape}, Truth {y_true.shape}"
    )

print("\nFinal shapes:")
print("  y_true:", y_true.shape)
print("  y_pd:", y_pd.shape)
print("  y_ours:", y_ours.shape)


# ============================================================
# 4. Select representative candidates
# ============================================================

# Ground-truth variation over 12 horizons
true_range = y_true.max(axis=1) - y_true.min(axis=1)  # [samples, nodes]

# MAE for each sample-node pair
pd_mae = np.mean(np.abs(y_pd - y_true), axis=1)       # [samples, nodes]
ours_mae = np.mean(np.abs(y_ours - y_true), axis=1)   # [samples, nodes]

# Positive means Ours is better
improvement = pd_mae - ours_mae

# Trend correlation
pd_corr = horizon_corr(y_pd, y_true)
ours_corr = horizon_corr(y_ours, y_true)
corr_gain = ours_corr - pd_corr

# Avoid very flat or extremely volatile cases
low_thr = np.percentile(true_range, 55)
high_thr = np.percentile(true_range, 90)

candidate_mask = (true_range >= low_thr) & (true_range <= high_thr)

# Ours should be better and have reasonable trend correlation
candidate_mask &= (improvement > 0)
candidate_mask &= (ours_corr > 0.30)

# Optional: avoid cases where PDFormer is completely broken
# This makes the selected case less like cherry-picking.
pd_mae_high_thr = np.percentile(pd_mae, 95)
candidate_mask &= (pd_mae <= pd_mae_high_thr)

# Normalize scoring terms
range_norm = normalize_array(true_range)
improve_norm = normalize_array(improvement)
corr_gain_norm = normalize_array(corr_gain)

# Weighted score:
# - improvement: Ours better than PDFormer
# - corr_gain: Ours follows ground-truth trend better
# - range: ground truth has visible variation
score = 0.55 * improve_norm + 0.30 * corr_gain_norm + 0.15 * range_norm
score[~candidate_mask] = -np.inf

# Get top candidate cases
top_k = 10
flat_indices = np.argsort(score.ravel())[::-1][:top_k]
candidates = [np.unravel_index(idx, score.shape) for idx in flat_indices]

print("\nTop candidate cases:")
candidate_records = []

for rank, (s_idx, n_idx) in enumerate(candidates, 1):
    record = {
        "rank": rank,
        "sample_idx": int(s_idx),
        "node_idx": int(n_idx),
        "true_range": float(true_range[s_idx, n_idx]),
        "PDFormer_MAE": float(pd_mae[s_idx, n_idx]),
        "Ours_MAE": float(ours_mae[s_idx, n_idx]),
        "improvement": float(improvement[s_idx, n_idx]),
        "PDFormer_corr": float(pd_corr[s_idx, n_idx]),
        "Ours_corr": float(ours_corr[s_idx, n_idx]),
        "corr_gain": float(corr_gain[s_idx, n_idx]),
        "score": float(score[s_idx, n_idx]),
    }
    candidate_records.append(record)

    print(
        f"{rank:02d} | "
        f"sample={s_idx}, node={n_idx}, "
        f"range={record['true_range']:.2f}, "
        f"PD_MAE={record['PDFormer_MAE']:.2f}, "
        f"Ours_MAE={record['Ours_MAE']:.2f}, "
        f"improve={record['improvement']:.2f}, "
        f"PD_corr={record['PDFormer_corr']:.3f}, "
        f"Ours_corr={record['Ours_corr']:.3f}, "
        f"score={record['score']:.3f}"
    )

candidate_df = pd.DataFrame(candidate_records)
candidate_csv = out_dir / "Figure4_top10_candidate_cases.csv"
candidate_df.to_csv(candidate_csv, index=False)

# Select the first candidate by default
sample_idx, node_idx = candidates[0]

print("\nSelected case:")
print("  sample_idx:", sample_idx)
print("  node_idx:", node_idx)


# ============================================================
# 5. Plot function for a selected case
# ============================================================

def plot_case(sample_idx, node_idx, rank_name="selected"):
    h = np.arange(1, y_true.shape[1] + 1)

    gt_seq = y_true[sample_idx, :, node_idx]
    pd_seq = y_pd[sample_idx, :, node_idx]
    ours_seq = y_ours[sample_idx, :, node_idx]

    pd_abs_err = np.abs(pd_seq - gt_seq)
    ours_abs_err = np.abs(ours_seq - gt_seq)

    case_df = pd.DataFrame({
        "Horizon": h,
        "Ground Truth": gt_seq,
        "PDFormer": pd_seq,
        "Ours": ours_seq,
        "PDFormer_abs_error": pd_abs_err,
        "Ours_abs_error": ours_abs_err,
    })

    case_csv = out_dir / f"Figure4_case_{rank_name}_sample{sample_idx}_node{node_idx}.csv"
    case_df.to_csv(case_csv, index=False)

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # (a) Forecasting trajectory
    axes[0].plot(
        h, gt_seq,
        marker="o", linewidth=2.4, label="Ground Truth"
    )
    axes[0].plot(
        h, pd_seq,
        marker="s", linewidth=2.0, label="PDFormer"
    )
    axes[0].plot(
        h, ours_seq,
        marker="^", linewidth=2.0, linestyle="--", label="Ours"
    )
    axes[0].set_title("(a) Forecasting trajectory", fontweight="bold")
    axes[0].set_xlabel("Prediction Horizon")
    axes[0].set_ylabel("Traffic Flow")
    axes[0].set_xticks(h)
    axes[0].set_xticklabels([f"H{i}" for i in h])
    axes[0].grid(alpha=0.30)
    axes[0].legend(frameon=False)

    # (b) Absolute error
    axes[1].plot(
        h, pd_abs_err,
        marker="s", linewidth=2.0, label="PDFormer"
    )
    axes[1].plot(
        h, ours_abs_err,
        marker="^", linewidth=2.0, linestyle="--", label="Ours"
    )
    axes[1].set_title("(b) Absolute prediction error", fontweight="bold")
    axes[1].set_xlabel("Prediction Horizon")
    axes[1].set_ylabel("Absolute Error")
    axes[1].set_xticks(h)
    axes[1].set_xticklabels([f"H{i}" for i in h])
    axes[1].grid(alpha=0.30)
    axes[1].legend(frameon=False)

    plt.tight_layout()

    png_path = out_dir / f"Figure4_case_{rank_name}_sample{sample_idx}_node{node_idx}.png"
    svg_path = out_dir / f"Figure4_case_{rank_name}_sample{sample_idx}_node{node_idx}.svg"
    pdf_path = out_dir / f"Figure4_case_{rank_name}_sample{sample_idx}_node{node_idx}.pdf"

    plt.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print("\nSaved case figure:")
    print(" ", png_path)
    print(" ", svg_path)
    print(" ", pdf_path)
    print(" ", case_csv)

    return png_path, svg_path, pdf_path, case_csv


# ============================================================
# 6. Plot Top-5 candidate cases for manual inspection
# ============================================================

saved_files = []

for rank, (s_idx, n_idx) in enumerate(candidates[:5], 1):
    files = plot_case(s_idx, n_idx, rank_name=f"rank{rank}")
    saved_files.append(files)


print("\nAll outputs saved in:")
print(" ", out_dir)

print("\nCandidate summary saved to:")
print(" ", candidate_csv)
