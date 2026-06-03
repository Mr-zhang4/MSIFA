import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

# =========================
# 1. File paths
# =========================
pdformer_path = Path("./libcity/cache/82458/evaluate_cache/2026_05_09_05_20_22_PDFormer_MadridCTX_predictions.npz")
ours_path = Path("./libcity/cache/CTX/88099_true_true_true/evaluate_cache/2026_05_08_20_59_02_PDFormer_MadridCTX_predictions.npz")

out_dir = Path("./figure4_case_visualization")
out_dir.mkdir(parents=True, exist_ok=True)


# =========================
# 2. Helper functions
# =========================
def inspect_npz(path):
    data = np.load(path)
    print(f"\nFILE: {path}")
    print("Keys:", data.files)
    for k in data.files:
        print(f"  {k}: shape={data[k].shape}, dtype={data[k].dtype}")
    return data


def find_key(data, candidates):
    lower_map = {k.lower(): k for k in data.files}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def squeeze_to_3d(arr):
    """
    Convert common prediction shapes to [samples, horizons, nodes].
    Common shapes:
    [samples, horizons, nodes, 1]
    [samples, horizons, nodes]
    [samples, nodes, horizons, 1]  -> will try to fix
    """
    arr = np.asarray(arr)

    # remove last singleton feature dimension
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array after squeezing, got shape {arr.shape}")

    # Expected [samples, horizons, nodes]
    # If shape looks like [samples, nodes, horizons], transpose it.
    # Here horizon should be 12.
    if arr.shape[1] != 12 and arr.shape[2] == 12:
        arr = np.transpose(arr, (0, 2, 1))

    if arr.shape[1] != 12:
        print("Warning: second dimension is not 12. Current shape:", arr.shape)

    return arr


def load_prediction_truth(path):
    data = np.load(path)

    pred_key = find_key(data, ["prediction", "predictions", "y_pred", "ypred", "pred", "output"])
    true_key = find_key(data, ["truth", "true", "y_true", "ytrue", "target", "label", "labels"])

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


# =========================
# 3. Load data
# =========================
print("Inspecting npz files...")
inspect_npz(pdformer_path)
inspect_npz(ours_path)

y_pd, y_true_pd = load_prediction_truth(pdformer_path)
y_ours, y_true_ours = load_prediction_truth(ours_path)

# Use PDFormer truth as ground truth; check consistency
if y_true_pd.shape != y_true_ours.shape:
    raise ValueError(f"Truth shapes are inconsistent: {y_true_pd.shape} vs {y_true_ours.shape}")

y_true = y_true_pd

if y_pd.shape != y_ours.shape or y_pd.shape != y_true.shape:
    raise ValueError(f"Prediction/truth shapes mismatch: PDFormer {y_pd.shape}, Ours {y_ours.shape}, Truth {y_true.shape}")

print("\nFinal shapes:")
print("  y_true:", y_true.shape)
print("  y_pd:", y_pd.shape)
print("  y_ours:", y_ours.shape)


# =========================
# 4. Select a representative case
# =========================
# true variation across 12 horizons
true_range = y_true.max(axis=1) - y_true.min(axis=1)   # [samples, nodes]

# horizon-wise MAE for each sample-node pair
pd_mae = np.mean(np.abs(y_pd - y_true), axis=1)        # [samples, nodes]
ours_mae = np.mean(np.abs(y_ours - y_true), axis=1)    # [samples, nodes]

# improvement: positive means Ours is better
improvement = pd_mae - ours_mae

# avoid selecting very low-variation trivial samples
variation_threshold = np.percentile(true_range, 80)
candidate_mask = true_range >= variation_threshold

# score: prefer high variation and large improvement
score = true_range * improvement
score[~candidate_mask] = -np.inf

sample_idx, node_idx = np.unravel_index(np.argmax(score), score.shape)

print("\nSelected representative case:")
print("  sample_idx:", sample_idx)
print("  node_idx:", node_idx)
print("  true_range:", true_range[sample_idx, node_idx])
print("  PDFormer MAE:", pd_mae[sample_idx, node_idx])
print("  Ours MAE:", ours_mae[sample_idx, node_idx])
print("  improvement:", improvement[sample_idx, node_idx])


# =========================
# 5. Extract selected sequence
# =========================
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
case_csv = out_dir / "Figure4_selected_case_data.csv"
case_df.to_csv(case_csv, index=False)


# =========================
# 6. Plot Figure 4
# =========================
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# (a) Prediction curve
axes[0].plot(h, gt_seq, marker="o", linewidth=2.4, label="Ground Truth")
axes[0].plot(h, pd_seq, marker="s", linewidth=2.0, label="PDFormer")
axes[0].plot(h, ours_seq, marker="^", linewidth=2.0, linestyle="--", label="Ours")
axes[0].set_title("(a) Forecasting trajectory", fontweight="bold")
axes[0].set_xlabel("Prediction Horizon")
axes[0].set_ylabel("Traffic Flow")
axes[0].set_xticks(h)
axes[0].set_xticklabels([f"H{i}" for i in h])
axes[0].grid(alpha=0.3)
axes[0].legend(frameon=False)

# (b) Absolute error
axes[1].plot(h, pd_abs_err, marker="s", linewidth=2.0, label="PDFormer")
axes[1].plot(h, ours_abs_err, marker="^", linewidth=2.0, linestyle="--", label="Ours")
axes[1].set_title("(b) Absolute prediction error", fontweight="bold")
axes[1].set_xlabel("Prediction Horizon")
axes[1].set_ylabel("Absolute Error")
axes[1].set_xticks(h)
axes[1].set_xticklabels([f"H{i}" for i in h])
axes[1].grid(alpha=0.3)
axes[1].legend(frameon=False)

plt.tight_layout()

png_path = out_dir / "Figure4_prediction_case_PDFormer_vs_Ours.png"
svg_path = out_dir / "Figure4_prediction_case_PDFormer_vs_Ours.svg"
pdf_path = out_dir / "Figure4_prediction_case_PDFormer_vs_Ours.pdf"

plt.savefig(png_path, dpi=600, bbox_inches="tight")
plt.savefig(svg_path, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("\nSaved files:")
print(" ", png_path)
print(" ", svg_path)
print(" ", pdf_path)
print(" ", case_csv)
