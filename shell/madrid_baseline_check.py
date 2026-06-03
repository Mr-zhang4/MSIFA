# madrid_baseline_check.py
# 用途：
# 1. 检查 MadridCTX baseline 数据是否存在
# 2. 读取 baseline_ready 中已生成的 DCRNN / GraphWaveNet / STGCN 数据
# 3. 自动为 DCRNN、Graph-WaveNet、MTGNN 生成 train.npz / val.npz / test.npz
# 4. 检查官方 baseline 仓库的训练入口
# 5. 把所有输出保存到 madrid_baseline_check_output.txt

import os
import sys
import json
import pickle
import shutil
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path("/home/zhangqun/PDFormer")
DATASET = "MadridCTX"

INPUT_WINDOW = 12
OUTPUT_WINDOW = 12
TRAIN_RATE = 0.6
VAL_RATE = 0.2

OUTPUT_LOG = ROOT / "madrid_baseline_check_output.txt"


def log(msg=""):
    print(msg)
    with open(OUTPUT_LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def reset_log():
    with open(OUTPUT_LOG, "w", encoding="utf-8") as f:
        f.write("MadridCTX baseline check output\n")
        f.write("=" * 100 + "\n\n")


def run_cmd(cmd, cwd=None):
    log("\n" + "=" * 100)
    log(f"[CMD] {cmd}")
    if cwd is not None:
        log(f"[CWD] {cwd}")
    log("=" * 100)

    try:
        p = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        log(p.stdout)
        log(f"[Return code] {p.returncode}")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        log("[TIMEOUT]")
        log(str(e))
        return -1, str(e)
    except Exception as e:
        log("[ERROR]")
        log(str(e))
        return -1, str(e)


def describe_npy(path):
    path = Path(path)
    if not path.exists():
        log(f"[MISSING] {path}")
        return None

    try:
        arr = np.load(path, allow_pickle=True)
        if isinstance(arr, np.lib.npyio.NpzFile):
            log(f"[NPZ] {path}")
            log(f"  keys: {arr.files}")
            for k in arr.files:
                log(f"  - {k}: shape={arr[k].shape}, dtype={arr[k].dtype}")
        else:
            log(f"[NPY] {path}")
            log(f"  shape={arr.shape}, dtype={arr.dtype}")
        return arr
    except Exception as e:
        log(f"[FAILED] {path}: {e}")
        return None


def describe_pkl(path):
    path = Path(path)
    if not path.exists():
        log(f"[MISSING] {path}")
        return None

    try:
        with open(path, "rb") as f:
            obj = pickle.load(f, encoding="latin1")
        log(f"[PKL] {path}")
        log(f"  type={type(obj)}")
        if isinstance(obj, tuple):
            log(f"  tuple length={len(obj)}")
            for i, item in enumerate(obj):
                if hasattr(item, "shape"):
                    log(f"  item[{i}]: shape={item.shape}, dtype={getattr(item, 'dtype', None)}")
                elif isinstance(item, list):
                    log(f"  item[{i}]: list len={len(item)}, first={item[:5]}")
                elif isinstance(item, dict):
                    log(f"  item[{i}]: dict len={len(item)}, first keys={list(item.keys())[:5]}")
                else:
                    log(f"  item[{i}]: type={type(item)}")
        return obj
    except Exception as e:
        log(f"[FAILED] {path}: {e}")
        return None


def make_samples(data, start, end):
    xs, ys = [], []
    last = end - INPUT_WINDOW - OUTPUT_WINDOW + 1

    for i in range(start, last):
        x = data[i:i + INPUT_WINDOW]
        y = data[i + INPUT_WINDOW:i + INPUT_WINDOW + OUTPUT_WINDOW]
        xs.append(x)
        ys.append(y)

    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)
    return xs, ys


def save_split_npz(out_dir, data):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_t = data.shape[0]
    train_end = int(total_t * TRAIN_RATE)
    val_end = int(total_t * (TRAIN_RATE + VAL_RATE))

    x_train, y_train = make_samples(data, 0, train_end)
    x_val, y_val = make_samples(data, train_end, val_end)
    x_test, y_test = make_samples(data, val_end, total_t)

    x_offsets = np.arange(-(INPUT_WINDOW - 1), 1, 1)
    y_offsets = np.arange(1, OUTPUT_WINDOW + 1, 1)

    np.savez_compressed(
        out_dir / "train.npz",
        x=x_train,
        y=y_train,
        x_offsets=x_offsets,
        y_offsets=y_offsets,
    )
    np.savez_compressed(
        out_dir / "val.npz",
        x=x_val,
        y=y_val,
        x_offsets=x_offsets,
        y_offsets=y_offsets,
    )
    np.savez_compressed(
        out_dir / "test.npz",
        x=x_test,
        y=y_test,
        x_offsets=x_offsets,
        y_offsets=y_offsets,
    )

    log(f"[SAVED SPLITS] {out_dir}")
    log(f"  train x/y: {x_train.shape} / {y_train.shape}")
    log(f"  val   x/y: {x_val.shape} / {y_val.shape}")
    log(f"  test  x/y: {x_test.shape} / {y_test.shape}")


def copy_file(src, dst):
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        log(f"[COPY MISSING] {src}")
        return

    shutil.copy2(src, dst)
    log(f"[COPIED] {src} -> {dst}")


def prepare_madrid_official_data():
    log("\n" + "#" * 100)
    log("# Prepare MadridCTX official baseline data")
    log("#" * 100)

    src_data = ROOT / "baseline_ready" / "DCRNN_format" / DATASET / "data.npy"
    src_adj_pkl = ROOT / "baseline_ready" / "DCRNN_format" / DATASET / "adj_mx.pkl"

    if not src_data.exists():
        log(f"[ERROR] Missing source data: {src_data}")
        return

    data = np.load(src_data).astype(np.float32)
    log(f"[LOAD] {src_data}")
    log(f"  data shape = {data.shape}")

    # DCRNN
    save_split_npz(ROOT / "baseline_official" / "DCRNN" / "data" / DATASET, data)
    copy_file(
        src_adj_pkl,
        ROOT / "baseline_official" / "DCRNN" / "data" / "sensor_graph" / "adj_mx.pkl",
    )
    copy_file(
        src_adj_pkl,
        ROOT / "baseline_official" / "DCRNN" / "data" / "sensor_graph" / "adj_mx_MadridCTX.pkl",
    )

    # Graph WaveNet
    save_split_npz(ROOT / "baseline_official" / "Graph-WaveNet" / "data" / DATASET, data)
    copy_file(
        src_adj_pkl,
        ROOT / "baseline_official" / "Graph-WaveNet" / "data" / "sensor_graph" / "adj_mx.pkl",
    )
    copy_file(
        src_adj_pkl,
        ROOT / "baseline_official" / "Graph-WaveNet" / "data" / "sensor_graph" / "adj_mx_MadridCTX.pkl",
    )

    # MTGNN
    save_split_npz(ROOT / "baseline_official" / "MTGNN" / "data" / DATASET, data)

    # Common copy
    save_split_npz(ROOT / "baseline_official" / "common_data" / DATASET, data)


def check_existing_data():
    log("\n" + "#" * 100)
    log("# Check existing MadridCTX data")
    log("#" * 100)

    paths = [
        ROOT / "baseline_data" / DATASET / "data.npz",
        ROOT / "baseline_data" / DATASET / "adj.npy",
        ROOT / "baseline_data" / DATASET / "ext.npy",
        ROOT / "baseline_ready" / "DCRNN_format" / DATASET / "data.npy",
        ROOT / "baseline_ready" / "DCRNN_format" / DATASET / "adj_mx.pkl",
        ROOT / "baseline_ready" / "GraphWaveNet_format" / DATASET / "data.npy",
        ROOT / "baseline_ready" / "GraphWaveNet_format" / DATASET / "adj_mx.pkl",
        ROOT / "baseline_ready" / "STGCN_format" / DATASET / "data.npy",
        ROOT / "baseline_ready" / "STGCN_format" / DATASET / "adj_norm_sym.npy",
    ]

    for p in paths:
        if p.suffix in [".npy", ".npz"]:
            describe_npy(p)
        elif p.suffix == ".pkl":
            describe_pkl(p)
        else:
            log(f"[CHECK] {p}: exists={p.exists()}")

    meta = ROOT / "baseline_data" / DATASET / "meta.json"
    if meta.exists():
        log(f"\n[META] {meta}")
        with open(meta, "r", encoding="utf-8") as f:
            obj = json.load(f)
        log(json.dumps(obj, indent=2, ensure_ascii=False))


def check_official_repos():
    log("\n" + "#" * 100)
    log("# Check official baseline repositories")
    log("#" * 100)

    repos = [
        ROOT / "baseline_official" / "DCRNN",
        ROOT / "baseline_official" / "STGCN_IJCAI-18",
        ROOT / "baseline_official" / "Graph-WaveNet",
        ROOT / "baseline_official" / "AGCRN",
        ROOT / "baseline_official" / "MTGNN",
        ROOT / "baseline_official" / "STID",
        ROOT / "baseline" / "STAEformer",
    ]

    for r in repos:
        log(f"{r}: exists={r.exists()}")

    log("\n[Useful files]")
    for base in [ROOT / "baseline_official", ROOT / "baseline" / "STAEformer"]:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file():
                name = str(p.relative_to(ROOT))
                lower = name.lower()
                if any(k in lower for k in ["readme", "train", "main", "run", "config", "yaml", "yml", "json", "requirements"]):
                    log(name)


def check_help_commands():
    log("\n" + "#" * 100)
    log("# Check --help outputs")
    log("#" * 100)

    commands = [
        ("python train.py --help", ROOT / "baseline" / "STAEformer"),
        ("python train.py --help", ROOT / "baseline_official" / "Graph-WaveNet"),
        ("python dcrnn_train.py --help", ROOT / "baseline_official" / "DCRNN"),
        ("python train_multi_step.py --help", ROOT / "baseline_official" / "MTGNN"),
        ("python main.py --help", ROOT / "baseline_official" / "STGCN_IJCAI-18"),
        ("python experiments/train.py --help", ROOT / "baseline_official" / "STID"),
        ("python model/Run.py --help", ROOT / "baseline_official" / "AGCRN"),
    ]

    for cmd, cwd in commands:
        if cwd.exists():
            run_cmd(cmd, cwd=cwd)
        else:
            log(f"[SKIP] cwd not found: {cwd}")


def main():
    reset_log()

    log(f"ROOT = {ROOT}")
    log(f"DATASET = {DATASET}")

    check_existing_data()
    prepare_madrid_official_data()
    check_official_repos()
    check_help_commands()

    log("\n" + "=" * 100)
    log(f"DONE. Full output saved to: {OUTPUT_LOG}")
    log("=" * 100)


if __name__ == "__main__":
    main()
