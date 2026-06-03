#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate LibCity atomic .ext files for PeMS03 / PeMS04 / PeMS07 / PeMS08.

This v4 script fixes the tz-aware vs tz-naive timestamp error:
- .dyna timestamps are parsed as UTC-aware timestamps.
- Open-Meteo weather is requested in UTC.
- weather is aligned to traffic timestamps in UTC.
- calendar features are generated using local California time.
- output .ext keeps the original time strings from .dyna as much as possible.

Usage:
    python3 generate_pems_ext_from_dyna_v4.py --dataset PeMS04 --dyna_path ./raw_data/PeMS04/PeMS04.dyna

Optional:
    python3 generate_pems_ext_from_dyna_v4.py --dataset all
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests


DATASET_INFO = {
    # PeMS03 / PeMSD3 is commonly associated with Caltrans District 3,
    # approximated here by Sacramento / North Central California.
    "PeMS03": {
        "lat": 38.5816,
        "lon": -121.4944,
        "timezone": "America/Los_Angeles",
    },

    "PeMS04": {
        "lat": 37.7749,
        "lon": -122.4194,
        "timezone": "America/Los_Angeles",
    },
    "PeMS07": {
        "lat": 34.0522,
        "lon": -118.2437,
        "timezone": "America/Los_Angeles",
    },
    "PeMS08": {
        "lat": 34.1083,
        "lon": -117.2898,
        "timezone": "America/Los_Angeles",
    },
}


US_HOLIDAYS = {
    "2016-01-01", "2016-01-18", "2016-02-15", "2016-05-30",
    "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-25",
    "2016-12-26",
    "2017-01-01", "2017-01-02", "2017-01-16", "2017-02-20",
    "2017-05-29", "2017-07-04", "2017-09-04", "2017-11-23",
    "2017-12-25",
    "2018-01-01", "2018-01-15", "2018-02-19", "2018-05-28",
    "2018-07-04", "2018-09-03", "2018-11-22", "2018-12-25",
}
US_HOLIDAYS = {pd.Timestamp(x).date() for x in US_HOLIDAYS}


def canonical_dataset_name(name: str) -> str:
    alias = {k.lower(): k for k in DATASET_INFO.keys()}
    out = alias.get(name.lower())
    if out is None:
        raise ValueError(f"Unsupported dataset: {name}. Supported: {list(DATASET_INFO.keys())} or all")
    return out


def find_dyna_file(dataset_name: str, base_dir: Path) -> Path:
    candidates = [
        base_dir / "raw_data" / dataset_name / f"{dataset_name}.dyna",
        base_dir / "libcity" / "raw_data" / dataset_name / f"{dataset_name}.dyna",
        base_dir / "data" / dataset_name / f"{dataset_name}.dyna",
        base_dir / dataset_name / f"{dataset_name}.dyna",
    ]

    for p in candidates:
        if p.exists():
            return p

    matches = list(base_dir.rglob(f"{dataset_name}.dyna"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {dataset_name}.dyna under {base_dir}.\n"
        f"Please pass --dyna_path explicitly, for example:\n"
        f"python3 generate_pems_ext_from_dyna_v4.py --dataset {dataset_name} "
        f"--dyna_path ./raw_data/{dataset_name}/{dataset_name}.dyna"
    )


def infer_output_path(dataset_name: str, dyna_path: Path) -> Path:
    return dyna_path.parent / f"{dataset_name}.ext"


def read_times_from_dyna(dyna_path: Path):
    """Return UTC-aware traffic timestamps and original sorted time strings."""
    if not dyna_path.exists():
        raise FileNotFoundError(f"Missing dyna file: {dyna_path}")

    dyna = pd.read_csv(dyna_path)

    if "time" not in dyna.columns:
        raise ValueError(
            f"No 'time' column found in {dyna_path}. "
            f"Columns are: {list(dyna.columns)}"
        )

    time_df = dyna[["time"]].drop_duplicates().copy()
    time_df["time_raw"] = time_df["time"].astype(str)
    time_df["time_utc"] = pd.to_datetime(time_df["time"], errors="coerce", utc=True)
    time_df = time_df.dropna(subset=["time_utc"]).sort_values("time_utc")

    if len(time_df) == 0:
        raise ValueError(f"No valid timestamps found in {dyna_path}")

    traffic_times_utc = pd.DatetimeIndex(time_df["time_utc"])
    time_raw_sorted = time_df["time_raw"].tolist()

    return traffic_times_utc, time_raw_sorted


def fetch_open_meteo_hourly_utc(start_date: str, end_date: str, lat: float, lon: float) -> pd.DataFrame:
    """Fetch hourly historical weather from Open-Meteo in UTC."""
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "timezone": "UTC",
    }

    print("[Weather] Requesting Open-Meteo data in UTC...")
    print("[Weather] Params:", params)

    response = requests.get(url, params=params, timeout=90)
    response.raise_for_status()
    data = response.json()

    if "hourly" not in data:
        raise RuntimeError(f"Open-Meteo response has no hourly field: {data}")

    hourly = data["hourly"]

    weather = pd.DataFrame({
        "time": pd.to_datetime(hourly["time"], errors="coerce", utc=True),
        "temperature": hourly["temperature_2m"],
        "precipitation": hourly["precipitation"],
        "wind": hourly["wind_speed_10m"],
    })

    weather = weather.dropna(subset=["time"])
    weather = weather.set_index("time").sort_index()

    for col in ["temperature", "precipitation", "wind"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    weather = weather.interpolate(limit_direction="both").ffill().bfill()
    return weather


def add_calendar_features(df: pd.DataFrame, local_timezone: str) -> pd.DataFrame:
    """Add holiday / Saturday / Sunday / working-day features using local calendar dates.

    The output is designed to be consistent with MadridCTX external variables:
        wind, temperature, precipitation, is_holiday, is_saturday, is_sunday, is_working_day
    """
    local_index = df.index.tz_convert(local_timezone)

    weekdays = local_index.weekday  # Monday=0, Saturday=5, Sunday=6
    dates = local_index.date

    is_saturday = (weekdays == 5).astype(int)
    is_sunday = (weekdays == 6).astype(int)
    is_holiday = np.array([d in US_HOLIDAYS for d in dates]).astype(int)

    is_working_day = (
        (is_saturday == 0)
        & (is_sunday == 0)
        & (is_holiday == 0)
    ).astype(int)

    df["is_holiday"] = is_holiday
    df["is_saturday"] = is_saturday
    df["is_sunday"] = is_sunday
    df["is_working_day"] = is_working_day

    return df


def generate_ext_from_dyna(dataset_name: str, dyna_path: Path, output_path: Path) -> None:
    dataset_name = canonical_dataset_name(dataset_name)
    info = DATASET_INFO[dataset_name]

    traffic_times_utc, time_raw_sorted = read_times_from_dyna(dyna_path)

    start_date = traffic_times_utc.min().strftime("%Y-%m-%d")
    end_date = traffic_times_utc.max().strftime("%Y-%m-%d")

    print("=" * 80)
    print(f"[{dataset_name}] dyna_path   : {dyna_path}")
    print(f"[{dataset_name}] output_path : {output_path}")
    print(f"[{dataset_name}] time range  : {traffic_times_utc.min()} -> {traffic_times_utc.max()}")
    print(f"[{dataset_name}] n_times     : {len(traffic_times_utc)}")
    print(f"[{dataset_name}] lat/lon     : {info['lat']}, {info['lon']}")

    weather_hourly = fetch_open_meteo_hourly_utc(
        start_date=start_date,
        end_date=end_date,
        lat=info["lat"],
        lon=info["lon"],
    )

    # Now both indices are UTC-aware, so reindex will not raise tz-aware/tz-naive errors.
    weather_aligned = (
        weather_hourly
        .reindex(traffic_times_utc, method="ffill")
        .interpolate(limit_direction="both")
        .ffill()
        .bfill()
    )

    ext = add_calendar_features(weather_aligned, local_timezone=info["timezone"])

    ext = ext.reset_index(drop=True)
    ext.insert(0, "time", time_raw_sorted)
    ext.insert(0, "ext_id", np.arange(len(ext)))

    # Keep the external variable order consistent with MadridCTX:
    # wind, temperature, precipitation, is_holiday, is_saturday, is_sunday, is_working_day
    ext = ext[
        [
            "ext_id",
            "time",
            "wind",
            "temperature",
            "precipitation",
            "is_holiday",
            "is_saturday",
            "is_sunday",
            "is_working_day",
        ]
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext.to_csv(output_path, index=False)

    print(f"[{dataset_name}] Saved ext file: {output_path}")
    print(f"[{dataset_name}] ext shape: {ext.shape}")
    print(f"[{dataset_name}] head:")
    print(ext.head())
    print(f"[{dataset_name}] tail:")
    print(ext.tail())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="PeMS03, PeMS03, PeMS04, PeMS07, PeMS08, or all")
    parser.add_argument("--dyna_path", type=str, default=None, help="Optional explicit path to .dyna. Only valid when dataset is not all.")
    parser.add_argument("--output_path", type=str, default=None, help="Optional explicit output path to .ext. Only valid when dataset is not all.")
    parser.add_argument("--base_dir", type=str, default=".", help="Project base directory used for automatic .dyna search.")

    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()

    if args.dataset.lower() == "all":
        datasets = ["PeMS03", "PeMS04", "PeMS07", "PeMS08"]
        if args.dyna_path or args.output_path:
            raise ValueError("--dyna_path and --output_path are not supported when --dataset all")
    else:
        datasets = [canonical_dataset_name(args.dataset)]

    for dataset_name in datasets:
        if args.dyna_path:
            dyna_path = Path(args.dyna_path).resolve()
        else:
            dyna_path = find_dyna_file(dataset_name, base_dir)

        if args.output_path:
            output_path = Path(args.output_path).resolve()
        else:
            output_path = infer_output_path(dataset_name, dyna_path)

        generate_ext_from_dyna(dataset_name, dyna_path, output_path)

    print("=" * 80)
    print("Done.")
    print("Remember to remove old LibCity dataset cache after creating .ext:")
    print("  rm -f ./libcity/cache/dataset_cache/*PeMS03*")
    print("  rm -f ./libcity/cache/dataset_cache/*PeMS04*")
    print("  rm -f ./libcity/cache/dataset_cache/*PeMS07*")
    print("  rm -f ./libcity/cache/dataset_cache/*PeMS08*")


if __name__ == "__main__":
    main()

