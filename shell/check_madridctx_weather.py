import pandas as pd
import numpy as np
from pathlib import Path

EXT_PATH = Path("raw_data/MadridCTX/MadridCTX.ext")
DYNA_PATH = Path("raw_data/MadridCTX/MadridCTX.dyna")
BACKUP_EXT_PATH = Path("raw_data/MadridMTD/MadridMTD.ext.bak")

WEATHER_COLS = [
    "wind",
    "temperature",
    "precipitation",
    "is_holiday",
    "is_saturday",
    "is_sunday",
    "is_working_day"
]

def print_section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def basic_stats(df, name):
    print_section(f"{name} basic information")
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    print("\nhead:")
    print(df.head())
    print("\ntail:")
    print(df.tail())

    print("\nmissing values:")
    print(df.isna().sum())

    numeric_cols = [c for c in WEATHER_COLS if c in df.columns]
    print("\nsummary statistics:")
    print(df[numeric_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T)

    print("\nunique value counts:")
    for c in numeric_cols:
        print(f"{c}: {df[c].nunique()} unique values")

def time_stats(df, name):
    print_section(f"{name} time range and interval check")

    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"])

    print("start:", df["time_dt"].min())
    print("end:", df["time_dt"].max())
    print("number of rows:", len(df))
    print("unique times:", df["time"].nunique())
    print("duplicated times:", df["time"].duplicated().sum())

    diff = df["time_dt"].sort_values().diff().dropna()
    print("\ntime interval counts:")
    print(diff.value_counts().head(10))

def extreme_samples(df, name):
    print_section(f"{name} extreme weather samples")

    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"])

    for col in ["wind", "temperature", "precipitation"]:
        if col not in df.columns:
            continue

        print(f"\n--- {col} minimum samples ---")
        print(df.sort_values(col).head(10)[["time", col]])

        print(f"\n--- {col} maximum samples ---")
        print(df.sort_values(col, ascending=False).head(10)[["time", col]])

def monthly_stats(df, name):
    print_section(f"{name} monthly weather statistics")

    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"])
    df["month"] = df["time_dt"].dt.to_period("M").astype(str)

    cols = [c for c in ["wind", "temperature", "precipitation"] if c in df.columns]
    monthly = df.groupby("month")[cols].agg(["min", "mean", "max", "std"])
    print(monthly)

def repeated_value_check(df, name):
    print_section(f"{name} repeated-value check")

    for col in ["wind", "temperature", "precipitation"]:
        if col not in df.columns:
            continue

        s = df[col].values
        changes = np.sum(s[1:] != s[:-1])
        print(f"{col}: changes={changes}, rows={len(s)}, change_rate={changes / max(len(s)-1, 1):.6f}")

        # 连续相同值长度
        run_lengths = []
        current_len = 1
        for i in range(1, len(s)):
            if s[i] == s[i-1]:
                current_len += 1
            else:
                run_lengths.append(current_len)
                current_len = 1
        run_lengths.append(current_len)

        print(
            f"{col}: max_repeat_length={max(run_lengths)}, "
            f"median_repeat_length={np.median(run_lengths)}, "
            f"mean_repeat_length={np.mean(run_lengths):.2f}"
        )

def compare_with_dyna(ext_df):
    print_section("Compare ext time with dyna time")

    if not DYNA_PATH.exists():
        print("dyna file not found")
        return

    dyna_time = pd.read_csv(DYNA_PATH, usecols=["time"])
    dyna_unique = pd.Index(sorted(dyna_time["time"].astype(str).unique()))
    ext_unique = pd.Index(sorted(ext_df["time"].astype(str).unique()))

    print("dyna unique times:", len(dyna_unique))
    print("ext unique times:", len(ext_unique))
    print("same length:", len(dyna_unique) == len(ext_unique))
    print("exactly same:", dyna_unique.equals(ext_unique))

    only_dyna = dyna_unique.difference(ext_unique)
    only_ext = ext_unique.difference(dyna_unique)

    print("times only in dyna:", len(only_dyna))
    print("times only in ext:", len(only_ext))

    if len(only_dyna) > 0:
        print("sample only in dyna:", list(only_dyna[:5]))
    if len(only_ext) > 0:
        print("sample only in ext:", list(only_ext[:5]))

def compare_backup():
    print_section("Compare with possible backup/ext.bak")

    if not BACKUP_EXT_PATH.exists():
        print(f"backup file not found: {BACKUP_EXT_PATH}")
        return

    try:
        bak = pd.read_csv(BACKUP_EXT_PATH)
        print("backup path:", BACKUP_EXT_PATH)
        print("backup shape:", bak.shape)
        print("backup columns:", list(bak.columns))
        print(bak.head())

        common_cols = [c for c in ["wind", "temperature", "precipitation"] if c in bak.columns]
        if common_cols:
            print("\nbackup weather summary:")
            print(bak[common_cols].describe().T)
        else:
            print("\nbackup has no standard weather columns.")
    except Exception as e:
        print("error reading backup:", e)

def suspicious_rule_check(df):
    print_section("Suspicious rule check")

    issues = []

    if "temperature" in df.columns:
        temp_min = df["temperature"].min()
        temp_max = df["temperature"].max()
        if temp_max <= 10:
            issues.append(f"temperature max is only {temp_max}, likely scaled, clipped, or generated incorrectly.")
        if temp_min < -30 or temp_max > 60:
            issues.append(f"temperature range [{temp_min}, {temp_max}] is physically suspicious.")

    if "wind" in df.columns:
        wind_min = df["wind"].min()
        wind_max = df["wind"].max()
        if wind_max <= 3:
            issues.append(f"wind max is only {wind_max}, likely scaled or using wrong unit/column.")
        if wind_min < 0:
            issues.append(f"wind has negative values: min={wind_min}.")

    if "precipitation" in df.columns:
        pr_min = df["precipitation"].min()
        if pr_min < 0:
            issues.append(f"precipitation has negative values: min={pr_min}.")

    if issues:
        print("Potential issues:")
        for i, issue in enumerate(issues, 1):
            print(f"{i}. {issue}")
    else:
        print("No obvious suspicious rule triggered.")

def main():
    if not EXT_PATH.exists():
        print(f"File not found: {EXT_PATH}")
        return

    ext = pd.read_csv(EXT_PATH)

    basic_stats(ext, "MadridCTX.ext")
    time_stats(ext, "MadridCTX.ext")
    extreme_samples(ext, "MadridCTX.ext")
    monthly_stats(ext, "MadridCTX.ext")
    repeated_value_check(ext, "MadridCTX.ext")
    compare_with_dyna(ext)
    compare_backup()
    suspicious_rule_check(ext)

if __name__ == "__main__":
    main()
