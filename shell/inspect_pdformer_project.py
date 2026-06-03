import os
import json
import sys
import subprocess
from pathlib import Path

REPORT = []
ROOT = Path.cwd()

DATASETS = ["PeMS04", "PeMS07", "PeMS08", "PeMS03", "MadridCTX", "MadridMTD"]

def add(text=""):
    REPORT.append(str(text))

def safe_json_load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"__error__": str(e)}

def sizeof_fmt(num):
    try:
        num = float(num)
    except Exception:
        return "NA"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(num) < 1024.0:
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num:.2f} PB"

def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=20)
        return out.strip()
    except Exception as e:
        return f"[ERROR running {cmd}] {e}"

def list_dir(path, max_items=80):
    path = Path(path)
    if not path.exists():
        return [f"{path} does not exist"]
    items = []
    for p in sorted(path.iterdir()):
        try:
            size = sizeof_fmt(p.stat().st_size) if p.is_file() else "<DIR>"
        except Exception:
            size = "NA"
        items.append(f"{p.name}\t{size}")
        if len(items) >= max_items:
            items.append(f"... truncated after {max_items} items")
            break
    return items

def inspect_npy(path):
    path = Path(path)
    if not path.exists():
        return [f"{path} not found"]
    lines = [f"File: {path} ({sizeof_fmt(path.stat().st_size)})"]
    try:
        import numpy as np
        arr = np.load(path, allow_pickle=True, mmap_mode="r")
        if hasattr(arr, "files"):
            lines.append(f"NPZ keys: {arr.files}")
            for k in arr.files:
                try:
                    v = arr[k]
                    lines.append(f"  - {k}: shape={getattr(v, 'shape', None)}, dtype={getattr(v, 'dtype', None)}")
                except Exception as e:
                    lines.append(f"  - {k}: error reading key: {e}")
        else:
            lines.append(f"NPY shape: {getattr(arr, 'shape', None)}")
            lines.append(f"NPY dtype: {getattr(arr, 'dtype', None)}")
    except Exception as e:
        lines.append(f"Error loading npy/npz: {e}")
    return lines

def try_read_csv_head(path, n=5):
    path = Path(path)
    lines = []
    if not path.exists():
        return [f"{path} not found"]
    lines.append(f"File: {path} ({sizeof_fmt(path.stat().st_size)})")
    try:
        import pandas as pd
        df = pd.read_csv(path, nrows=n)
        lines.append(f"Columns: {list(df.columns)}")
        lines.append(f"Head {n}:")
        lines.append(df.to_string(index=False))
    except Exception as e1:
        try:
            import pandas as pd
            df = pd.read_csv(path, sep="\t", nrows=n)
            lines.append("Read with tab separator.")
            lines.append(f"Columns: {list(df.columns)}")
            lines.append(f"Head {n}:")
            lines.append(df.to_string(index=False))
        except Exception as e2:
            lines.append(f"Error reading csv: comma={e1}; tab={e2}")
    return lines

def count_csv_basic(path):
    path = Path(path)
    if not path.exists():
        return [f"{path} not found"]
    lines = []
    try:
        import pandas as pd
        df0 = pd.read_csv(path, nrows=5)
        cols = list(df0.columns)
        lines.append(f"Columns: {cols}")

        # Count rows efficiently
        total_rows = 0
        unique_times = set()
        unique_entities = set()

        time_col = None
        entity_col = None

        for cand in ["time", "timestamp", "time_index"]:
            if cand in cols:
                time_col = cand
                break

        for cand in ["entity_id", "geo_id", "geo_id_int", "sensor_id"]:
            if cand in cols:
                entity_col = cand
                break

        usecols = []
        if time_col:
            usecols.append(time_col)
        if entity_col:
            usecols.append(entity_col)

        if usecols:
            for chunk in pd.read_csv(path, usecols=usecols, chunksize=200000):
                total_rows += len(chunk)
                if time_col:
                    unique_times.update(chunk[time_col].dropna().astype(str).unique().tolist())
                if entity_col:
                    unique_entities.update(chunk[entity_col].dropna().astype(str).unique().tolist())
        else:
            for chunk in pd.read_csv(path, chunksize=200000):
                total_rows += len(chunk)

        lines.append(f"Rows: {total_rows}")
        if time_col:
            lines.append(f"Unique {time_col}: {len(unique_times)}")
            if len(unique_times) > 0:
                sample_times = list(sorted(unique_times))[:3] + list(sorted(unique_times))[-3:]
                lines.append(f"Sample {time_col}: {sample_times}")
        if entity_col:
            lines.append(f"Unique {entity_col}: {len(unique_entities)}")
            if len(unique_entities) > 0:
                sample_entities = list(sorted(unique_entities))[:5]
                lines.append(f"Sample {entity_col}: {sample_entities}")
    except Exception as e:
        lines.append(f"Error counting csv: {e}")
    return lines

def summarize_config(path):
    path = Path(path)
    lines = []
    if not path.exists():
        return [f"{path} not found"]
    cfg = safe_json_load(path)
    lines.append(f"Config: {path}")

    important_keys = [
        "dataset", "model", "task",
        "input_window", "output_window",
        "train_rate", "eval_rate",
        "batch_size", "learning_rate",
        "epochs", "max_epoch",
        "load_external", "add_time_in_day", "add_day_in_week",
        "normal_external", "ext_col", "feature_dim",
        "context_dim", "use_context_gate", "context_fusion_type",
        "context_hidden_dim", "late_context_alpha_start", "late_context_alpha_end",
        "use_structural_prior", "structural_hops", "structural_alpha",
        "structural_dtw_topk", "structural_use_topo",
        "structural_use_dtw", "structural_use_self",
        "scaler", "metric", "metrics"
    ]

    for k in important_keys:
        if k in cfg:
            lines.append(f"  {k}: {cfg[k]}")

    lines.append(f"  Total config keys: {len(cfg.keys()) if isinstance(cfg, dict) else 'NA'}")
    return lines

def inspect_dataset(ds):
    add("")
    add("=" * 90)
    add(f"DATASET: {ds}")
    add("=" * 90)

    # Root config and root npy
    add("")
    add("[Root config]")
    for line in summarize_config(ROOT / f"{ds}.json"):
        add(line)

    add("")
    add("[Root npy]")
    for line in inspect_npy(ROOT / f"{ds}.npy"):
        add(line)

    raw_dir = ROOT / "raw_data" / ds
    add("")
    add(f"[raw_data/{ds} listing]")
    for line in list_dir(raw_dir):
        add(line)

    if not raw_dir.exists():
        return

    # Common raw files
    candidate_files = [
        f"{ds}.geo", f"{ds}.rel", f"{ds}.dyna", f"{ds}.ext",
        "config.json"
    ]

    for fname in candidate_files:
        p = raw_dir / fname
        if p.exists():
            add("")
            add(f"[Head: raw_data/{ds}/{fname}]")
            if fname.endswith(".json"):
                cfg = safe_json_load(p)
                add(json.dumps(cfg, ensure_ascii=False, indent=2)[:4000])
            else:
                for line in try_read_csv_head(p, n=5):
                    add(line)

    # Count dyna/ext/geo/rel
    for fname in [f"{ds}.dyna", f"{ds}.ext", f"{ds}.geo", f"{ds}.rel"]:
        p = raw_dir / fname
        if p.exists():
            add("")
            add(f"[Basic count: raw_data/{ds}/{fname}]")
            for line in count_csv_basic(p):
                add(line)

def inspect_libcity_models():
    add("")
    add("=" * 90)
    add("LIBCITY MODEL FILES")
    add("=" * 90)

    model_dir = ROOT / "libcity" / "model"
    if not model_dir.exists():
        add("libcity/model not found")
        return

    for sub in sorted(model_dir.iterdir()):
        if sub.is_dir():
            py_files = sorted([p.name for p in sub.glob("*.py")])
            add(f"{sub.relative_to(ROOT)}: {py_files[:50]}")
        elif sub.suffix == ".py":
            add(str(sub.relative_to(ROOT)))

def inspect_logs():
    add("")
    add("=" * 90)
    add("RECENT LOG FILES")
    add("=" * 90)

    log_dir = ROOT / "libcity" / "log"
    if not log_dir.exists():
        add("libcity/log not found")
        return

    logs = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    for p in logs:
        add(f"{p.relative_to(ROOT)}\t{sizeof_fmt(p.stat().st_size)}")
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                tail = f.readlines()[-25:]
            add("--- tail ---")
            add("".join(tail))
            add("--- end tail ---")
        except Exception as e:
            add(f"Error reading log: {e}")

def main():
    add("=" * 90)
    add("PDFORMER BASELINE INSPECTION REPORT")
    add("=" * 90)
    add(f"Root: {ROOT}")
    add(f"Python: {sys.version}")
    add("")
    add("[Git status]")
    add(run_cmd("git status --short"))
    add("")
    add("[Top-level files]")
    for line in list_dir(ROOT):
        add(line)

    add("")
    add("[raw_data listing]")
    for line in list_dir(ROOT / "raw_data"):
        add(line)

    add("")
    add("[Environment]")
    add(run_cmd("python -c \"import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('cuda_device_count', torch.cuda.device_count())\""))
    add(run_cmd("python -c \"import numpy, pandas; print('numpy', numpy.__version__); print('pandas', pandas.__version__)\""))

    inspect_libcity_models()

    for ds in DATASETS:
        if (ROOT / f"{ds}.json").exists() or (ROOT / "raw_data" / ds).exists() or (ROOT / f"{ds}.npy").exists():
            inspect_dataset(ds)

    inspect_logs()

    out_path = ROOT / "baseline_inspection_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))

    print(f"Report saved to: {out_path}")
    print("Please send me baseline_inspection_report.txt content, or at least the sections for PeMS04, PeMS07, PeMS08, MadridCTX.")

if __name__ == "__main__":
    main()
