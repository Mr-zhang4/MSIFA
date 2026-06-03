import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 修改为您 rank2 对应的 CSV 文件路径
csv_path = Path("./figure4_case_visualization_refined/Figure4_case_rank2_sample940_node245.csv")

out_dir = Path("./figure4_case_visualization_refined/final")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

h = df["Horizon"]
h_labels = [f"H{i}" for i in h]

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.linewidth": 1.0,
})

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

# -------------------------
# (a) Forecasting trajectory
# -------------------------
axes[0].plot(
    h, df["Ground Truth"],
    marker="o", linewidth=2.4, markersize=6,
    label="Ground Truth"
)
axes[0].plot(
    h, df["PDFormer"],
    marker="s", linewidth=2.2, markersize=5.5,
    label="PDFormer"
)
axes[0].plot(
    h, df["Ours"],
    marker="^", linewidth=2.2, markersize=6,
    linestyle="--",
    label="Ours"
)

axes[0].set_title("(a) Forecasting trajectory", fontweight="bold", pad=8)
axes[0].set_xlabel("Prediction Horizon")
axes[0].set_ylabel("Traffic Flow")
axes[0].set_xticks(h)
axes[0].set_xticklabels(h_labels)
axes[0].grid(True, linewidth=0.6, alpha=0.28)
axes[0].legend(frameon=False, loc="upper right")

# -------------------------
# (b) Absolute prediction error
# -------------------------
axes[1].plot(
    h, df["PDFormer_abs_error"],
    marker="s", linewidth=2.2, markersize=5.5,
    label="PDFormer"
)
axes[1].plot(
    h, df["Ours_abs_error"],
    marker="^", linewidth=2.2, markersize=6,
    linestyle="--",
    label="Ours"
)

axes[1].set_title("(b) Absolute prediction error", fontweight="bold", pad=8)
axes[1].set_xlabel("Prediction Horizon")
axes[1].set_ylabel("Absolute Error")
axes[1].set_xticks(h)
axes[1].set_xticklabels(h_labels)
axes[1].grid(True, linewidth=0.6, alpha=0.28)
axes[1].legend(frameon=False, loc="upper right")

# Clean style
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.0)

png_path = out_dir / "Figure4_qualitative_forecasting_case_MTD300.png"
svg_path = out_dir / "Figure4_qualitative_forecasting_case_MTD300.svg"
pdf_path = out_dir / "Figure4_qualitative_forecasting_case_MTD300.pdf"

plt.savefig(png_path, dpi=600, bbox_inches="tight")
plt.savefig(svg_path, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("Saved:")
print(png_path)
print(svg_path)
print(pdf_path)
