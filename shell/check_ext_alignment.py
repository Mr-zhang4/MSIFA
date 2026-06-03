#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check whether generated PeMS .ext file is correct.

This script verifies:
1. .ext and .dyna timestamps are one-to-one aligned.
2. .ext has required columns.
3. No duplicated timestamps.
4. No missing values.
5. Weather value ranges are reasonable.
6. Calendar variables are logically correct.
7. ext_id is continuous.
8. Optional: JSON config ext_col and context_dim match .ext.

Usage examples:

# PeMS04, 6-variable ext
python3 check_pems_ext_quality.py \
  --dyna_path ./raw_data/PeMS04/PeMS04.dyna \
  --ext_path ./raw_data/PeMS04/PeMS04.ext \
  --dataset PeMS04

# PeMS04 with JSON config check
python3 check_pems_ext_quality.py \
  --dyna_path ./raw_data/PeMS04/PeMS04.dyna \
  --ext_path ./raw_data/PeMS04/PeMS04.ext \
  --config_path ./PeMS04.json \
  --dataset PeMS04

# PeMS07
python3 check_pems_ext_quality.py \
  --dyna_path ./raw_data/PeMS07/PeMS07.dyna \
  --ext_path ./raw_data/PeMS07/PeMS07.ext \
  --config_path ./PeMS07.json \
  --dataset PeMS07
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


US_HOLIDAYS = {
    # 2016
    "2016-01-01", "2016-01-18", "2016-02-15", "2016-05-30",
    "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-25",
    "2016-12-26",

    # 2017
    "2017-01-01", "2017-01-02", "2017-01-16", "2017-02-20",
    "2017-05-29", "2017-07-04", "2017-09-04", "2017-11-23",
    "2017-12-25",

    # 2018
    "2018-01-01", "2018-01-15", "2018-02-19", "2018-05-28",
    "2018-07-04", "2018-09-03", "2018-11-22", "2018-12-25",
}

US_HOLIDAYS = {pd.Timestamp(x).date() for x in US_HOLIDAYS}


def read_unique_dyna_times(dyna_path: Path) -> pd.DatetimeIndex:
    dyna = pd.read_csv(dyna_path)

    if "time" not in dyna.columns:
        raise ValueError(f"No 'time' column found in {dyna_path}. Columns: {list(dyna.columns)}")

    times = pd.to_datetime(dyna["time"].drop_duplicates(), errors="coerce", utc=True)
    times = times.dropna().sort_values().reset_index(drop=True)

    if len(times) == 0:
        raise ValueError("No valid timestamps found in .dyna file.")

    return pd.DatetimeIndex(times)


def read_ext_times(ext: pd.DataFrame) -> pd.DatetimeIndex:
    if "time" not in ext.columns:
        raise ValueError("No 'time' column found in .ext file.")

    times = pd.to_datetime(ext["time"], errors="coerce", utc=True)
    times = times.dropna().reset_index(drop=True)

    if len(times) == 0:
        raise ValueError("No valid timestamps found in .ext file.")

    return pd.DatetimeIndex(times)


def detect_ext_format(ext: pd.DataFrame):
    """
    Detect whether ext is 6-variable or 7-variable format.
    """

    cols = list(ext.columns)

    six_var_cols = [
        "temperature",
        "wind",
        "precipitation",
        "is_holiday",
        "is_weekend",
        "is_working_day",
    ]

    seven_var_cols = [
        "wind",
        "temperature",
        "precipitation",
        "is_holiday",
        "is_saturday",
        "is_sunday",
        "is_working_day",
    ]

    if all(c in cols for c in seven_var_cols):
        return "7var", seven_var_cols

    if all(c in cols for c in six_var_cols):
        return "6var", six_var_cols

    raise ValueError(
        "Cannot detect ext format.\n"
        f"Columns in ext: {cols}\n"
        f"Expected either 6-variable columns: {six_var_cols}\n"
        f"or 7-variable columns: {seven_var_cols}"
    )


def check_required_columns(ext: pd.DataFrame, ext_cols):
    required = ["ext_id", "time"] + ext_cols
    missing = [c for c in required if c not in ext.columns]

    if missing:
        raise ValueError(f"Missing columns in .ext: {missing}")

    print("[OK] Required columns exist.")


def check_time_alignment(dyna_times: pd.DatetimeIndex, ext_times: pd.DatetimeIndex):
    print("\n[Time alignment]")
    print("unique dyna times:", len(dyna_times))
    print("ext rows         :", len(ext_times))

    if len(dyna_times) != len(ext_times):
        raise ValueError(
            f"Length mismatch: dyna unique times={len(dyna_times)}, ext rows={len(ext_times)}"
        )

    dyna_ns = dyna_times.asi8
    ext_ns = ext_times.asi8

    if not np.array_equal(dyna_ns, ext_ns):
        mismatch = np.where(dyna_ns != ext_ns)[0]
        print("First mismatch indices:", mismatch[:10])

        for i in mismatch[:5]:
            print(f"idx={i}, dyna={dyna_times[i]}, ext={ext_times[i]}")

        raise ValueError("Time sequence mismatch between .dyna and .ext.")

    print("[OK] .dyna and .ext timestamps are one-to-one aligned.")


def check_duplicates(ext: pd.DataFrame):
    dup = ext["time"].duplicated().sum()
    print("\n[Duplicate time]")
    print("duplicated ext time:", dup)

    if dup > 0:
        raise ValueError("Duplicated time found in .ext.")

    print("[OK] No duplicated time.")


def check_missing_values(ext: pd.DataFrame, ext_cols):
    print("\n[Missing values]")
    missing = ext[ext_cols].isna().sum()
    print(missing)

    if missing.sum() > 0:
        raise ValueError("Missing values found in .ext.")

    print("[OK] No missing values.")


def check_weather_ranges(ext: pd.DataFrame):
    print("\n[Weather value ranges]")
    weather_cols = ["temperature", "wind", "precipitation"]
    print(ext[weather_cols].describe())

    temp_min = ext["temperature"].min()
    temp_max = ext["temperature"].max()
    wind_min = ext["wind"].min()
    wind_max = ext["wind"].max()
    prcp_min = ext["precipitation"].min()
    prcp_max = ext["precipitation"].max()

    if not (-40 <= temp_min <= 60 and -40 <= temp_max <= 60):
        raise ValueError(f"Suspicious temperature range: {temp_min} to {temp_max}")

    if wind_min < 0 or wind_max > 120:
        raise ValueError(f"Suspicious wind range: {wind_min} to {wind_max}")

    if prcp_min < 0 or prcp_max > 300:
        raise ValueError(f"Suspicious precipitation range: {prcp_min} to {prcp_max}")

    print("[OK] Weather value ranges look reasonable.")


def check_calendar_logic(ext: pd.DataFrame, ext_times: pd.DatetimeIndex, ext_format: str, local_timezone: str):
    print("\n[Calendar logic]")

    local_times = ext_times.tz_convert(local_timezone)
    weekdays = local_times.weekday
    dates = local_times.date

    expected_holiday = np.array([d in US_HOLIDAYS for d in dates]).astype(int)

    actual_holiday = ext["is_holiday"].astype(int).values

    if not np.array_equal(expected_holiday, actual_holiday):
        mismatch = np.where(expected_holiday != actual_holiday)[0]
        print("Holiday mismatch indices:", mismatch[:10])
        for i in mismatch[:5]:
            print(i, local_times[i], "expected:", expected_holiday[i], "actual:", actual_holiday[i])
        raise ValueError("is_holiday mismatch.")

    print("[OK] is_holiday is correct.")

    if ext_format == "6var":
        expected_weekend = np.isin(weekdays, [5, 6]).astype(int)
        actual_weekend = ext["is_weekend"].astype(int).values

        if not np.array_equal(expected_weekend, actual_weekend):
            mismatch = np.where(expected_weekend != actual_weekend)[0]
            print("Weekend mismatch indices:", mismatch[:10])
            raise ValueError("is_weekend mismatch.")

        expected_working = ((expected_weekend == 0) & (expected_holiday == 0)).astype(int)
        actual_working = ext["is_working_day"].astype(int).values

        if not np.array_equal(expected_working, actual_working):
            mismatch = np.where(expected_working != actual_working)[0]
            print("Working-day mismatch indices:", mismatch[:10])
            raise ValueError("is_working_day mismatch.")

        print("[OK] is_weekend is correct.")
        print("[OK] is_working_day is correct.")

    elif ext_format == "7var":
        expected_saturday = (weekdays == 5).astype(int)
        expected_sunday = (weekdays == 6).astype(int)

        actual_saturday = ext["is_saturday"].astype(int).values
        actual_sunday = ext["is_sunday"].astype(int).values

        if not np.array_equal(expected_saturday, actual_saturday):
            mismatch = np.where(expected_saturday != actual_saturday)[0]
            print("Saturday mismatch indices:", mismatch[:10])
            raise ValueError("is_saturday mismatch.")

        if not np.array_equal(expected_sunday, actual_sunday):
            mismatch = np.where(expected_sunday != actual_sunday)[0]
            print("Sunday mismatch indices:", mismatch[:10])
            raise ValueError("is_sunday mismatch.")

        expected_working = (
            (expected_saturday == 0)
            & (expected_sunday == 0)
            & (expected_holiday == 0)
        ).astype(int)

        actual_working = ext["is_working_day"].astype(int).values

        if not np.array_equal(expected_working, actual_working):
            mismatch = np.where(expected_working != actual_working)[0]
            print("Working-day mismatch indices:", mismatch[:10])
            raise ValueError("is_working_day mismatch.")

        print("[OK] is_saturday is correct.")
        print("[OK] is_sunday is correct.")
        print("[OK] is_working_day is correct.")


def check_ext_id(ext: pd.DataFrame):
    print("\n[ext_id]")

    if "ext_id" not in ext.columns:
        raise ValueError("No ext_id column found.")

    expected = np.arange(len(ext))
    actual = ext["ext_id"].astype(int).values

    if not np.array_equal(expected, actual):
        raise ValueError("ext_id is not continuous from 0 to N-1.")

    print("[OK] ext_id is continuous from 0 to N-1.")


def check_json_config(config_path: Path, ext_format: str, ext_cols):
    print("\n[JSON config check]")

    if config_path is None:
        print("No config_path provided. Skip JSON config check.")
        return

    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg.get("load_external", False) is not True:
        raise ValueError("JSON config load_external is not true.")

    json_ext_col = cfg.get("ext_col", None)
    json_context_dim = cfg.get("context_dim", None)

    if json_ext_col is None:
        print("Warning: JSON has no ext_col. LibCity may rely on raw_data config.json.")
    else:
        if json_ext_col != ext_cols:
            raise ValueError(
                "JSON ext_col does not match detected ext columns.\n"
                f"json ext_col: {json_ext_col}\n"
                f"ext columns : {ext_cols}"
            )
        print("[OK] JSON ext_col matches .ext columns.")

    if json_context_dim is None:
        print("Warning: JSON has no context_dim.")
    else:
        if int(json_context_dim) != len(ext_cols):
            raise ValueError(
                f"JSON context_dim={json_context_dim}, but ext variables={len(ext_cols)}"
            )
        print("[OK] JSON context_dim matches number of external variables.")

    expected_last_dim = 1 + 1 + 7 + len(ext_cols)
    print(f"Expected model input last dimension: {expected_last_dim}")
    print("If LibCity loads external variables correctly, log should show:")
    print(f"train x: (..., 12, num_nodes, {expected_last_dim})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dyna_path", type=str, required=True)
    parser.add_argument("--ext_path", type=str, required=True)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--local_timezone", type=str, default="America/Los_Angeles")
    args = parser.parse_args()

    dyna_path = Path(args.dyna_path)
    ext_path = Path(args.ext_path)
    config_path = Path(args.config_path) if args.config_path else None

    print("=" * 80)
    print("Checking generated external context data")
    print("dyna:", dyna_path)
    print("ext :", ext_path)
    if config_path:
        print("json:", config_path)

    ext = pd.read_csv(ext_path)

    print("\n[Basic shape]")
    dyna_rows = sum(1 for _ in open(dyna_path, "r", encoding="utf-8")) - 1
    print("dyna rows:", dyna_rows)
    print("ext shape:", ext.shape)

    ext_format, ext_cols = detect_ext_format(ext)
    print("\n[Detected ext format]")
    print("format:", ext_format)
    print("external variables:", ext_cols)
    print("num external variables:", len(ext_cols))

    check_required_columns(ext, ext_cols)

    dyna_times = read_unique_dyna_times(dyna_path)
    ext_times = read_ext_times(ext)

    check_time_alignment(dyna_times, ext_times)
    check_duplicates(ext)
    check_missing_values(ext, ext_cols)
    check_weather_ranges(ext)
    check_calendar_logic(ext, ext_times, ext_format, args.local_timezone)
    check_ext_id(ext)
    check_json_config(config_path, ext_format, ext_cols)

    print("\n" + "=" * 80)
    print("All checks passed.")
    print("Conclusion: generated .ext data is aligned, complete, numerically reasonable, and config-compatible.")


if __name__ == "__main__":
    main()
