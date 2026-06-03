import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
RAW_ROOT = ROOT / "raw_data"
BASELINE_ROOT = ROOT / "baseline_data"

DATASETS = {
    "MadridCTX": {
        "data_col": "traffic_intensity",
        "time_interval_seconds": 3600,
        "expected_ext_dim": 7,
        "expected_nodes": 300,
        "time_freq": "1H",
    },
    "PeMS04": {
        "data_col": "traffic_flow",
        "time_interval_seconds": 300,
        "expected_ext_dim": 7,
        "expected_nodes": 307,
        "time_freq": "5min",
    },
    "PeMS07": {
        "data_col": "traffic_flow",
        "time_interval_seconds": 300,
        "expected_ext_dim": 7,
        "expected_nodes": 883,
        "time_freq": "5min",
    },
    "PeMS08": {
        "data_col": "traffic_flow",
        "time_interval_seconds": 300,
        "expected_ext_dim": 7,
        "expected_nodes": 170,
        "time_freq": "5min",
    },
}

EXT_COLS = [
    "wind",
    "temperature",
    "precipitation",
    "is_holiday",
    "is_saturday",
    "is_sunday",
    "is_working_day",
]


REPORT = []


def add(msg=""):
    REPORT.append(str(msg))
    print(msg)


def section(title):
    add("\n" + "=" * 100)
    add(title)
    add("=" * 100)


def passmsg(msg):
    add("[PASS] " + msg)


def warnmsg(msg):
    add("[WARN] " + msg)


def failmsg(msg):
    add("[FAIL] " + msg)


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        failmsg(f"Cannot read json {path}: {e}")
        return None


def count_csv_rows(path):
    total = 0
    for chunk in pd.read_csv(path, chunksize=500000):
        total += len(chunk)
    return total


def check_file_exists(path, required=True):
    if path.exists():
        passmsg(f"Exists: {path}")
        return True
    else:
        if required:
            failmsg(f"Missing: {path}")
        else:
            warnmsg(f"Missing optional file: {path}")
        return False


def get_unique_values_csv(path, col):
    vals = set()
    for chunk in pd.read_csv(path, usecols=[col], chunksize=500000):
        vals.update(chunk[col].dropna().astype(str).unique().tolist())
    return sorted(vals)


def check_raw_dataset(ds, cfg):
    section(f"RAW DATASET CHECK: {ds}")

    ds_dir = RAW_ROOT / ds

    dyna_path = ds_dir / f"{ds}.dyna"
    ext_path = ds_dir / f"{ds}.ext"
    geo_path = ds_dir / f"{ds}.geo"
    rel_path = ds_dir / f"{ds}.rel"
    raw_config_path = ds_dir / "config.json"
    root_json_path = ROOT / f"{ds}.json"
    root_npy_path = ROOT / f"{ds}.npy"

    for p in [ds_dir, dyna_path, ext_path, geo_path, rel_path, raw_config_path, root_json_path]:
        check_file_exists(p)

    # root npy 对 PeMS07/08 之前没有，不作为强制要求，因为可从 rel 生成
    check_file_exists(root_npy_path, required=False)

    if not dyna_path.exists() or not ext_path.exists() or not geo_path.exists():
        return

    add("\n--- GEO CHECK ---")
    geo = pd.read_csv(geo_path)
    add(f"geo shape: {geo.shape}")
    if "geo_id" not in geo.columns:
        failmsg("geo missing geo_id column")
        return

    n_nodes = geo["geo_id"].nunique()
    add(f"unique geo_id: {n_nodes}")

    if n_nodes == cfg["expected_nodes"]:
        passmsg(f"node count matches expected: {n_nodes}")
    else:
        failmsg(f"node count mismatch: got {n_nodes}, expected {cfg['expected_nodes']}")

    geo_ids = sorted(geo["geo_id"].astype(int).unique())
    expected_geo_ids = list(range(n_nodes))
    if geo_ids == expected_geo_ids:
        passmsg("geo_id is continuous from 0 to N-1")
    else:
        failmsg("geo_id is not continuous from 0 to N-1")

    add("\n--- DYNA BASIC CHECK ---")
    dyna_head = pd.read_csv(dyna_path, nrows=5)
    add(f"dyna columns: {list(dyna_head.columns)}")

    required_dyna_cols = ["dyna_id", "type", "time", "entity_id", cfg["data_col"]]
    for c in required_dyna_cols:
        if c in dyna_head.columns:
            passmsg(f"dyna has column: {c}")
        else:
            failmsg(f"dyna missing column: {c}")

    dyna_rows = count_csv_rows(dyna_path)
    dyna_times = get_unique_values_csv(dyna_path, "time")
    dyna_entities = get_unique_values_csv(dyna_path, "entity_id")

    add(f"dyna rows: {dyna_rows}")
    add(f"dyna unique times: {len(dyna_times)}")
    add(f"dyna unique entities: {len(dyna_entities)}")

    expected_rows = len(dyna_times) * n_nodes
    if dyna_rows == expected_rows:
        passmsg(f"dyna rows = unique_times * nodes = {expected_rows}")
    else:
        failmsg(f"dyna rows mismatch: got {dyna_rows}, expected {expected_rows}")

    if len(dyna_entities) == n_nodes:
        passmsg("dyna entity count matches geo node count")
    else:
        failmsg(f"dyna entity count mismatch: got {len(dyna_entities)}, expected {n_nodes}")

    # 时间间隔检查
    dyna_time_dt = pd.to_datetime(pd.Series(dyna_times), utc=True)
    dyna_diff = dyna_time_dt.sort_values().diff().dropna()
    if len(dyna_diff) > 0:
        mode_diff = dyna_diff.value_counts().idxmax()
        add(f"dyna most common interval: {mode_diff}")
        expected_td = pd.Timedelta(seconds=cfg["time_interval_seconds"])
        if mode_diff == expected_td:
            passmsg(f"dyna time interval matches expected: {expected_td}")
        else:
            failmsg(f"dyna time interval mismatch: got {mode_diff}, expected {expected_td}")

        if dyna_diff.nunique() == 1:
            passmsg("dyna time interval is continuous and uniform")
        else:
            failmsg(f"dyna time interval has gaps or irregular intervals: {dyna_diff.value_counts().head()}")

    add("\n--- EXT CHECK ---")
    ext = pd.read_csv(ext_path)
    add(f"ext shape: {ext.shape}")
    add(f"ext columns: {list(ext.columns)}")

    required_ext_cols = ["ext_id", "time"] + EXT_COLS
    for c in required_ext_cols:
        if c in ext.columns:
            passmsg(f"ext has column: {c}")
        else:
            failmsg(f"ext missing column: {c}")

    if len(ext) == len(dyna_times):
        passmsg("ext rows match dyna unique times")
    else:
        failmsg(f"ext rows mismatch: ext={len(ext)}, dyna unique times={len(dyna_times)}")

    if ext["time"].nunique() == len(ext):
        passmsg("ext time is unique")
    else:
        failmsg("ext time has duplicates")

    ext_times = sorted(ext["time"].astype(str).unique())
    if ext_times == dyna_times:
        passmsg("ext times exactly match dyna unique times")
    else:
        failmsg("ext times do not exactly match dyna unique times")
        only_dyna = sorted(set(dyna_times) - set(ext_times))
        only_ext = sorted(set(ext_times) - set(dyna_times))
        add(f"times only in dyna: {len(only_dyna)} sample={only_dyna[:5]}")
        add(f"times only in ext: {len(only_ext)} sample={only_ext[:5]}")

    nan_counts = ext[required_ext_cols].isna().sum() if all(c in ext.columns for c in required_ext_cols) else ext.isna().sum()
    if nan_counts.sum() == 0:
        passmsg("ext has no NaN in required columns")
    else:
        failmsg(f"ext has NaN:\n{nan_counts}")

    # ext_id 检查
    if "ext_id" in ext.columns:
        ext_id_ok = ext["ext_id"].astype(int).tolist() == list(range(len(ext)))
        if ext_id_ok:
            passmsg("ext_id is continuous from 0 to T-1")
        else:
            failmsg("ext_id is not continuous from 0 to T-1")

    # 日历逻辑检查，按 UTC
    if all(c in ext.columns for c in ["time", "is_saturday", "is_sunday", "is_working_day", "is_holiday"]):
        dt = pd.to_datetime(ext["time"], utc=True)
        weekday = dt.dt.weekday
        calc_sat = (weekday == 5).astype(int)
        calc_sun = (weekday == 6).astype(int)
        calc_work = ((weekday < 5) & (ext["is_holiday"].astype(int) == 0)).astype(int)

        sat_mis = int((ext["is_saturday"].astype(int).values != calc_sat.values).sum())
        sun_mis = int((ext["is_sunday"].astype(int).values != calc_sun.values).sum())
        work_mis = int((ext["is_working_day"].astype(int).values != calc_work.values).sum())

        add(f"calendar mean: {ext[['is_holiday','is_saturday','is_sunday','is_working_day']].mean().to_dict()}")
        add(f"calendar mismatch UTC: saturday={sat_mis}, sunday={sun_mis}, working_day={work_mis}")

        if sat_mis == 0:
            passmsg("is_saturday matches UTC timestamp")
        else:
            failmsg("is_saturday mismatch with UTC timestamp")

        if sun_mis == 0:
            passmsg("is_sunday matches UTC timestamp")
        else:
            failmsg("is_sunday mismatch with UTC timestamp")

        if work_mis == 0:
            passmsg("is_working_day matches UTC timestamp and is_holiday")
        else:
            failmsg("is_working_day mismatch with UTC timestamp and is_holiday")

    # weather 只做范围和重复模式提醒，不判 fail
    if all(c in ext.columns for c in ["wind", "temperature", "precipitation"]):
        add("\nWeather/context summary:")
        add(str(ext[["wind", "temperature", "precipitation"]].describe().T))

        if ds == "MadridCTX":
            warnmsg("MadridCTX weather is from original MTD-provided contextual attributes; do not describe it as newly collected hourly raw meteorology unless rebuilt separately.")

    add("\n--- REL CHECK ---")
    if rel_path.exists():
        rel = pd.read_csv(rel_path)
        add(f"rel shape: {rel.shape}")
        add(f"rel columns: {list(rel.columns)}")

        if "origin_id" in rel.columns and "destination_id" in rel.columns:
            max_origin = rel["origin_id"].max()
            max_dest = rel["destination_id"].max()
            min_origin = rel["origin_id"].min()
            min_dest = rel["destination_id"].min()

            if min_origin >= 0 and min_dest >= 0 and max_origin < n_nodes and max_dest < n_nodes:
                passmsg("rel origin/destination ids are within [0, N-1]")
            else:
                failmsg(f"rel ids out of range: origin [{min_origin},{max_origin}], dest [{min_dest},{max_dest}], N={n_nodes}")

    add("\n--- RAW CONFIG CHECK ---")
    raw_cfg = read_json(raw_config_path)
    if raw_cfg is not None:
        info = raw_cfg.get("info", {})
        data_col = info.get("data_col", [])
        ext_col = info.get("ext_col", [])

        if cfg["data_col"] in data_col:
            passmsg(f"config data_col includes {cfg['data_col']}")
        else:
            failmsg(f"config data_col does not include {cfg['data_col']}: {data_col}")

        if ds == "MadridCTX":
            if ext_col == EXT_COLS:
                passmsg("MadridCTX config ext_col matches expected 7 context columns")
            else:
                failmsg(f"MadridCTX config ext_col mismatch: {ext_col}")

        ti = info.get("time_intervals", None)
        if ti == cfg["time_interval_seconds"]:
            passmsg("config time_intervals matches expected")
        else:
            failmsg(f"config time_intervals mismatch: got {ti}, expected {cfg['time_interval_seconds']}")

    add("\n--- ROOT JSON CHECK ---")
    root_cfg = read_json(root_json_path)
    if root_cfg is not None:
        if root_cfg.get("input_window") == 12 and root_cfg.get("output_window") == 12:
            passmsg("root json input/output window = 12/12")
        else:
            failmsg(f"root json window mismatch: input={root_cfg.get('input_window')}, output={root_cfg.get('output_window')}")

        if root_cfg.get("load_external") is True:
            passmsg("root json load_external = true")
        else:
            failmsg("root json load_external is not true")

        if root_cfg.get("context_dim") == cfg["expected_ext_dim"]:
            passmsg("root json context_dim = 7")
        else:
            failmsg(f"root json context_dim mismatch: {root_cfg.get('context_dim')}")

        # 只提示当前开关，不判错
        add(f"use_context_gate: {root_cfg.get('use_context_gate')}")
        add(f"use_structural_prior: {root_cfg.get('use_structural_prior')}")

    add("\n--- ROOT NPY CHECK ---")
    if root_npy_path.exists():
        arr = np.load(root_npy_path, allow_pickle=True)
        add(f"root npy shape: {arr.shape}, dtype={arr.dtype}, min={np.nanmin(arr)}, max={np.nanmax(arr)}, nonzero={np.count_nonzero(arr)}, nan={np.isnan(arr).sum()}")
        if arr.shape == (n_nodes, n_nodes):
            passmsg("root npy shape matches node count")
        else:
            failmsg(f"root npy shape mismatch: {arr.shape}, expected {(n_nodes, n_nodes)}")
        if np.isnan(arr).sum() == 0:
            passmsg("root npy has no NaN")
        else:
            failmsg("root npy has NaN")
    else:
        warnmsg(f"{ds}.npy missing. If MGSP relies on .rel only, okay; if external baseline needs adj.npy, use baseline_data/adj.npy or generate root npy.")


def check_baseline_data(ds, cfg):
    section(f"BASELINE_DATA CHECK: {ds}")

    ds_dir = BASELINE_ROOT / ds
    if not ds_dir.exists():
        warnmsg(f"baseline_data missing for {ds}. Run export_baseline_npz.py if needed.")
        return

    data_path = ds_dir / "data.npz"
    adj_path = ds_dir / "adj.npy"
    ext_path = ds_dir / "ext.npy"
    meta_path = ds_dir / "meta.json"

    for p in [data_path, adj_path, ext_path, meta_path]:
        check_file_exists(p)

    if data_path.exists():
        data = np.load(data_path)["data"]
        add(f"data shape: {data.shape}, dtype={data.dtype}, min={np.nanmin(data)}, max={np.nanmax(data)}, nan={np.isnan(data).sum()}")
        if data.ndim == 3 and data.shape[1] == cfg["expected_nodes"] and data.shape[2] == 1:
            passmsg("baseline data shape is [T, N, 1] and N matches")
        else:
            failmsg(f"baseline data shape wrong: {data.shape}")

        if np.isnan(data).sum() == 0:
            passmsg("baseline data has no NaN")
        else:
            failmsg("baseline data has NaN")

    if adj_path.exists():
        adj = np.load(adj_path)
        add(f"adj shape: {adj.shape}, dtype={adj.dtype}, min={np.nanmin(adj)}, max={np.nanmax(adj)}, nonzero={np.count_nonzero(adj)}, nan={np.isnan(adj).sum()}")
        if adj.shape == (cfg["expected_nodes"], cfg["expected_nodes"]):
            passmsg("baseline adj shape matches nodes")
        else:
            failmsg(f"baseline adj shape mismatch: {adj.shape}")

    if ext_path.exists():
        ext = np.load(ext_path)
        add(f"ext shape: {ext.shape}, dtype={ext.dtype}, min={np.nanmin(ext, axis=0)}, max={np.nanmax(ext, axis=0)}, nan={np.isnan(ext).sum()}")
        if ext.ndim == 2 and ext.shape[1] == cfg["expected_ext_dim"]:
            passmsg("baseline ext shape is [T, 7]")
        else:
            failmsg(f"baseline ext shape wrong: {ext.shape}")

    if meta_path.exists():
        meta = read_json(meta_path)
        if meta:
            add(f"meta: {meta}")


def main():
    section("FINAL DATASET INTEGRITY CHECK")
    add(f"Project root: {ROOT}")

    for ds, cfg in DATASETS.items():
        check_raw_dataset(ds, cfg)

    for ds, cfg in DATASETS.items():
        check_baseline_data(ds, cfg)

    section("SUMMARY")
    text = "\n".join(REPORT)
    fail_count = text.count("[FAIL]")
    warn_count = text.count("[WARN]")
    pass_count = text.count("[PASS]")

    add(f"PASS count: {pass_count}")
    add(f"WARN count: {warn_count}")
    add(f"FAIL count: {fail_count}")

    if fail_count == 0:
        add("FINAL RESULT: PASS. No blocking data integrity errors found.")
    else:
        add("FINAL RESULT: FAIL. Please inspect [FAIL] items above.")

    out_path = ROOT / "final_all_datasets_check_report.txt"
    out_path.write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nSaved report to: {out_path}")


if __name__ == "__main__":
    main()
