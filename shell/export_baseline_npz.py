import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
RAW_ROOT = ROOT / "raw_data"
OUT_ROOT = ROOT / "baseline_data"

DATASETS = {
    "PeMS04": {
        "data_col": "traffic_flow",
        "weight_col": "cost",
        "time_interval": 300
    },
    "PeMS07": {
        "data_col": "traffic_flow",
        "weight_col": "cost",
        "time_interval": 300
    },
    "PeMS08": {
        "data_col": "traffic_flow",
        "weight_col": "cost",
        "time_interval": 300
    },
    "MadridCTX": {
        "data_col": "traffic_intensity",
        "weight_col": "weight",
        "time_interval": 3600
    }
}

EXT_COLS = [
    "wind",
    "temperature",
    "precipitation",
    "is_holiday",
    "is_saturday",
    "is_sunday",
    "is_working_day"
]

def build_adj(rel_path, num_nodes, weight_col):
    rel = pd.read_csv(rel_path)
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    for _, row in rel.iterrows():
        i = int(row["origin_id"])
        j = int(row["destination_id"])

        if weight_col in rel.columns:
            w = float(row[weight_col])
        elif "cost" in rel.columns:
            w = float(row["cost"])
        elif "weight" in rel.columns:
            w = float(row["weight"])
        else:
            w = 1.0

        # 对 cost 类距离，先保留原始值；后续不同 baseline 可自行归一化
        adj[i, j] = w

    return adj

def export_dataset(ds, cfg):
    print(f"\n========== Exporting {ds} ==========")

    ds_dir = RAW_ROOT / ds
    out_dir = OUT_ROOT / ds
    out_dir.mkdir(parents=True, exist_ok=True)

    dyna_path = ds_dir / f"{ds}.dyna"
    ext_path = ds_dir / f"{ds}.ext"
    geo_path = ds_dir / f"{ds}.geo"
    rel_path = ds_dir / f"{ds}.rel"

    if not dyna_path.exists():
        print(f"[SKIP] {dyna_path} not found")
        return

    geo = pd.read_csv(geo_path)
    num_nodes = geo["geo_id"].nunique()
    print(f"num_nodes = {num_nodes}")

    usecols = ["time", "entity_id", cfg["data_col"]]
    dyna = pd.read_csv(dyna_path, usecols=usecols)

    dyna["time"] = dyna["time"].astype(str)
    dyna["entity_id"] = dyna["entity_id"].astype(int)

    times = sorted(dyna["time"].unique())
    time_to_idx = {t: i for i, t in enumerate(times)}

    T = len(times)
    N = num_nodes

    print(f"T = {T}, N = {N}")

    data = np.zeros((T, N, 1), dtype=np.float32)

    dyna["t_idx"] = dyna["time"].map(time_to_idx)
    for chunk_start in range(0, len(dyna), 1000000):
        chunk = dyna.iloc[chunk_start:chunk_start + 1000000]
        data[
            chunk["t_idx"].values,
            chunk["entity_id"].values,
            0
        ] = chunk[cfg["data_col"]].values.astype(np.float32)

    np.savez_compressed(out_dir / "data.npz", data=data)
    print(f"Saved data: {out_dir / 'data.npz'}, shape={data.shape}")

    adj = build_adj(rel_path, N, cfg["weight_col"])
    np.save(out_dir / "adj.npy", adj)
    print(f"Saved adj: {out_dir / 'adj.npy'}, shape={adj.shape}")

    if ext_path.exists():
        ext = pd.read_csv(ext_path)
        ext["time"] = ext["time"].astype(str)

        missing_cols = [c for c in EXT_COLS if c not in ext.columns]
        if missing_cols:
            print(f"[WARN] Missing ext cols: {missing_cols}")
            ext_arr = None
        else:
            ext = ext.set_index("time").loc[times].reset_index()
            ext_arr = ext[EXT_COLS].values.astype(np.float32)
            np.save(out_dir / "ext.npy", ext_arr)
            print(f"Saved ext: {out_dir / 'ext.npy'}, shape={ext_arr.shape}")

    meta = {
        "dataset": ds,
        "num_nodes": int(N),
        "num_timesteps": int(T),
        "data_shape": list(data.shape),
        "input_window": 12,
        "output_window": 12,
        "train_rate": 0.6,
        "val_rate": 0.2,
        "test_rate": 0.2,
        "data_col": cfg["data_col"],
        "time_interval": cfg["time_interval"],
        "ext_cols": EXT_COLS
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved meta: {out_dir / 'meta.json'}")

def main():
    OUT_ROOT.mkdir(exist_ok=True)

    for ds, cfg in DATASETS.items():
        export_dataset(ds, cfg)

    print("\nAll done. Please run:")
    print("find baseline_data -maxdepth 2 -type f -print")
    print("python check_baseline_npz.py")

if __name__ == "__main__":
    main()
