import json
import numpy as np
from pathlib import Path

ROOT = Path("baseline_data")

for ds_dir in sorted(ROOT.iterdir()):
    if not ds_dir.is_dir():
        continue

    print("\n" + "=" * 80)
    print(ds_dir.name)

    data_path = ds_dir / "data.npz"
    adj_path = ds_dir / "adj.npy"
    ext_path = ds_dir / "ext.npy"
    meta_path = ds_dir / "meta.json"

    if data_path.exists():
        data = np.load(data_path)["data"]
        print("data:", data.shape, data.dtype, "min:", np.nanmin(data), "max:", np.nanmax(data), "nan:", np.isnan(data).sum())

    if adj_path.exists():
        adj = np.load(adj_path)
        print("adj:", adj.shape, adj.dtype, "nonzero:", np.count_nonzero(adj), "min:", np.nanmin(adj), "max:", np.nanmax(adj), "nan:", np.isnan(adj).sum())

    if ext_path.exists():
        ext = np.load(ext_path)
        print("ext:", ext.shape, ext.dtype, "min:", np.nanmin(ext, axis=0), "max:", np.nanmax(ext, axis=0), "nan:", np.isnan(ext).sum())

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print("meta:", meta)
