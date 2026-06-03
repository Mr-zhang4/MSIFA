import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


EXT_PATH = Path("raw_data/MadridCTX/MadridCTX.ext")
BACKUP_EXT_PATH = Path("raw_data/MadridMTD/MadridMTD.ext.bak")

SCRIPT_CANDIDATES = [
    Path("generate_pems_ext_from_dyna_v2.py"),
    Path("raw_data/MadridCTX/covent.py"),
    Path("raw_data/MadridCTX/convert.py"),
    Path("raw_data/MadridMTD/convert.py"),
    Path("raw_data/MadridMTD/day_type_mapping.json"),
    Path("MadridCTX.json"),
    Path("raw_data/MadridCTX/config.json"),
]

WEATHER_COLS = ["wind", "temperature", "precipitation"]
CAL_COLS = ["is_holiday", "is_saturday", "is_sunday", "is_working_day"]


def section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def load_ext():
    if not EXT_PATH.exists():
        raise FileNotFoundError(f"Not found: {EXT_PATH}")
    df = pd.read_csv(EXT_PATH)
    df["time_dt_utc"] = pd.to_datetime(df["time"], utc=True)
    try:
        df["time_dt_madrid"] = df["time_dt_utc"].dt.tz_convert("Europe/Madrid")
    except Exception as e:
        print("[WARN] Cannot convert timezone to Europe/Madrid:", e)
        df["time_dt_madrid"] = df["time_dt_utc"]
    return df


def basic_overview(df):
    section("1. Basic overview")

    print("Path:", EXT_PATH)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nHead:")
    print(df.head(10).to_string(index=False))
    print("\nTail:")
    print(df.tail(10).to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nTime range UTC:")
    print("start:", df["time_dt_utc"].min())
    print("end:  ", df["time_dt_utc"].max())
    print("rows:", len(df))
    print("unique time:", df["time"].nunique())
    print("duplicated time:", df["time"].duplicated().sum())

    print("\nTime interval distribution:")
    diff = df["time_dt_utc"].sort_values().diff().dropna()
    print(diff.value_counts().head(20))


def weather_stats(df):
    section("2. Weather variable statistics")

    cols = [c for c in WEATHER_COLS if c in df.columns]
    if not cols:
        print("No weather columns found.")
        return

    print("\nDescribe:")
    print(df[cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T)

    print("\nUnique value count:")
    for c in cols:
        s = df[c]
        print(f"{c}: unique={s.nunique()}, min={s.min()}, max={s.max()}")
        vals = np.sort(s.dropna().unique())
        if len(vals) <= 60:
            print(f"  values: {vals}")
        else:
            print(f"  first 20 values: {vals[:20]}")
            print(f"  last  20 values: {vals[-20:]}")

    print("\nExtreme samples:")
    for c in cols:
        print(f"\n--- {c} min samples ---")
        print(df.sort_values(c).head(12)[["time", c]].to_string(index=False))
        print(f"\n--- {c} max samples ---")
        print(df.sort_values(c, ascending=False).head(12)[["time", c]].to_string(index=False))


def repeated_value_check(df):
    section("3. Repeated-value and hourly/daily pattern check")

    for c in WEATHER_COLS:
        if c not in df.columns:
            continue

        s = df[c].to_numpy()
        changes = int(np.sum(s[1:] != s[:-1]))
        change_rate = changes / max(len(s) - 1, 1)

        run_lengths = []
        cur = 1
        for i in range(1, len(s)):
            if s[i] == s[i - 1]:
                cur += 1
            else:
                run_lengths.append(cur)
                cur = 1
        run_lengths.append(cur)

        print(f"\n{c}:")
        print("  changes:", changes)
        print("  change_rate:", round(change_rate, 6))
        print("  max_repeat_length:", max(run_lengths))
        print("  median_repeat_length:", float(np.median(run_lengths)))
        print("  mean_repeat_length:", float(np.mean(run_lengths)))

    tmp = df.copy()
    tmp["date_utc"] = tmp["time_dt_utc"].dt.date
    tmp["date_madrid"] = tmp["time_dt_madrid"].dt.date

    for date_col in ["date_utc", "date_madrid"]:
        print(f"\nDaily unique values by {date_col}:")
        for c in WEATHER_COLS:
            if c not in tmp.columns:
                continue
            nuniq_by_day = tmp.groupby(date_col)[c].nunique()
            print(f"  {c}: daily n_unique distribution:")
            print(nuniq_by_day.value_counts().sort_index().to_string())
            print(f"  {c}: percentage of days with exactly 1 value = {(nuniq_by_day == 1).mean():.4f}")


def month_and_day_pattern_check(df):
    section("4. Monthly and day-of-month pattern check")

    tmp = df.copy()
    tmp["date_utc"] = tmp["time_dt_utc"].dt.date
    tmp["month"] = tmp["time_dt_utc"].dt.to_period("M").astype(str)
    tmp["day"] = tmp["time_dt_utc"].dt.day

    # 每天取第一个小时，看是否每月同一天数值重复
    daily = tmp.sort_values("time_dt_utc").groupby("date_utc").first().reset_index()
    daily["month"] = pd.to_datetime(daily["date_utc"]).dt.to_period("M").astype(str)
    daily["day"] = pd.to_datetime(daily["date_utc"]).dt.day

    print("\nMonthly statistics:")
    monthly = daily.groupby("month")[WEATHER_COLS].agg(["min", "mean", "max", "std"])
    print(monthly.to_string())

    print("\nDay-of-month consistency check:")
    print("If std across the same day-of-month is close to 0, weather may be generated by repeated monthly template.")

    for c in WEATHER_COLS:
        if c not in daily.columns:
            continue

        by_day = daily.groupby("day")[c].agg(["count", "min", "mean", "max", "std"])
        print(f"\n--- {c} by day-of-month ---")
        print(by_day.to_string())

        valid = by_day[by_day["count"] >= 3]
        if len(valid) > 0:
            std_median = valid["std"].fillna(0).median()
            std_max = valid["std"].fillna(0).max()
            zero_std_ratio = (valid["std"].fillna(0) < 1e-8).mean()
            print(f"\n{c} day-of-month pattern score:")
            print("  median std:", std_median)
            print("  max std:", std_max)
            print("  zero std ratio:", zero_std_ratio)


def calendar_check(df):
    section("5. Calendar logic check: UTC vs Europe/Madrid")

    tmp = df.copy()

    tmp["weekday_utc"] = tmp["time_dt_utc"].dt.weekday
    tmp["weekday_madrid"] = tmp["time_dt_madrid"].dt.weekday

    tmp["calc_sat_utc"] = (tmp["weekday_utc"] == 5).astype(int)
    tmp["calc_sun_utc"] = (tmp["weekday_utc"] == 6).astype(int)
    tmp["calc_sat_madrid"] = (tmp["weekday_madrid"] == 5).astype(int)
    tmp["calc_sun_madrid"] = (tmp["weekday_madrid"] == 6).astype(int)

    if "is_holiday" in tmp.columns:
        tmp["calc_work_utc"] = ((tmp["weekday_utc"] < 5) & (tmp["is_holiday"] == 0)).astype(int)
        tmp["calc_work_madrid"] = ((tmp["weekday_madrid"] < 5) & (tmp["is_holiday"] == 0)).astype(int)

    print("\nWeekday distribution UTC, Monday=0, Sunday=6:")
    print(tmp["weekday_utc"].value_counts().sort_index())
    print((tmp["weekday_utc"].value_counts().sort_index() / len(tmp)).round(4))

    print("\nWeekday distribution Europe/Madrid, Monday=0, Sunday=6:")
    print(tmp["weekday_madrid"].value_counts().sort_index())
    print((tmp["weekday_madrid"].value_counts().sort_index() / len(tmp)).round(4))

    print("\nOriginal calendar means:")
    print(tmp[[c for c in CAL_COLS if c in tmp.columns]].mean())

    print("\nCalculated means:")
    print("UTC:")
    print(tmp[["calc_sat_utc", "calc_sun_utc"] + (["calc_work_utc"] if "calc_work_utc" in tmp.columns else [])].mean())
    print("Europe/Madrid:")
    print(tmp[["calc_sat_madrid", "calc_sun_madrid"] + (["calc_work_madrid"] if "calc_work_madrid" in tmp.columns else [])].mean())

    print("\nMismatch counts:")
    if "is_saturday" in tmp.columns:
        print("is_saturday vs UTC saturday:", int((tmp["is_saturday"] != tmp["calc_sat_utc"]).sum()))
        print("is_saturday vs Madrid saturday:", int((tmp["is_saturday"] != tmp["calc_sat_madrid"]).sum()))
    if "is_sunday" in tmp.columns:
        print("is_sunday vs UTC sunday:", int((tmp["is_sunday"] != tmp["calc_sun_utc"]).sum()))
        print("is_sunday vs Madrid sunday:", int((tmp["is_sunday"] != tmp["calc_sun_madrid"]).sum()))
    if "is_working_day" in tmp.columns and "is_holiday" in tmp.columns:
        print("is_working_day vs UTC workday:", int((tmp["is_working_day"] != tmp["calc_work_utc"]).sum()))
        print("is_working_day vs Madrid workday:", int((tmp["is_working_day"] != tmp["calc_work_madrid"]).sum()))

    print("\nDates where original is_saturday=1:")
    if "is_saturday" in tmp.columns:
        sat_rows = tmp[tmp["is_saturday"] == 1].copy()
        sat_rows["date_utc"] = sat_rows["time_dt_utc"].dt.date
        sat_rows["date_madrid"] = sat_rows["time_dt_madrid"].dt.date
        print("count rows:", len(sat_rows))
        print("unique UTC dates:", sorted(sat_rows["date_utc"].unique())[:50])
        print("unique Madrid dates:", sorted(sat_rows["date_madrid"].unique())[:50])
        print("\nFirst 80 rows with original is_saturday=1:")
        print(
            sat_rows[
                ["time", "weekday_utc", "weekday_madrid", "is_saturday", "is_sunday", "is_working_day"]
            ].head(80).to_string(index=False)
        )

    print("\nExamples where original is_saturday mismatches calculated Madrid saturday:")
    if "is_saturday" in tmp.columns:
        mis = tmp[tmp["is_saturday"] != tmp["calc_sat_madrid"]].copy()
        print(
            mis[
                ["time", "weekday_utc", "weekday_madrid", "is_saturday", "calc_sat_madrid", "is_sunday", "is_working_day"]
            ].head(80).to_string(index=False)
        )


def compare_backup(df):
    section("6. Compare with backup ext file")

    if not BACKUP_EXT_PATH.exists():
        print("Backup not found:", BACKUP_EXT_PATH)
        return

    bak = pd.read_csv(BACKUP_EXT_PATH)
    print("Backup path:", BACKUP_EXT_PATH)
    print("Backup shape:", bak.shape)
    print("Backup columns:", list(bak.columns))
    print("\nBackup head:")
    print(bak.head(10).to_string(index=False))

    common = [c for c in WEATHER_COLS if c in bak.columns and c in df.columns]
    if common:
        print("\nBackup weather describe:")
        print(bak[common].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T)

        print("\nExact comparison with current MadridCTX.ext:")
        if len(bak) == len(df):
            for c in common:
                same = np.allclose(bak[c].to_numpy(), df[c].to_numpy(), equal_nan=True)
                max_abs_diff = np.nanmax(np.abs(bak[c].to_numpy() - df[c].to_numpy()))
                print(f"{c}: same={same}, max_abs_diff={max_abs_diff}")
        else:
            print("Length differs, cannot compare row-wise.")

    if "day_type_code" in bak.columns:
        print("\nBackup day_type_code distribution:")
        print(bak["day_type_code"].value_counts().sort_index())


def search_generation_scripts():
    section("7. Search generation/config scripts for normalization and calendar logic")

    keywords = [
        "normalize", "normal", "scaler", "MinMax", "StandardScaler", "max", "min",
        "wind", "temperature", "precipitation",
        "holiday", "saturday", "sunday", "working", "weekday", "day_type",
        "is_saturday", "is_sunday", "is_working_day"
    ]

    pattern = re.compile("|".join([re.escape(k) for k in keywords]), re.IGNORECASE)

    for path in SCRIPT_CANDIDATES:
        print("\n" + "-" * 100)
        print("File:", path)

        if not path.exists():
            print("Not found.")
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print("Cannot read:", e)
            continue

        lines = text.splitlines()

        if path.suffix == ".json":
            print("JSON preview:")
            try:
                obj = json.loads(text)
                print(json.dumps(obj, ensure_ascii=False, indent=2)[:5000])
            except Exception:
                print(text[:5000])
            continue

        matches = []
        for idx, line in enumerate(lines, start=1):
            if pattern.search(line):
                matches.append((idx, line))

        if not matches:
            print("No keyword matches.")
            continue

        print(f"Matched lines: {len(matches)}")
        for idx, line in matches[:200]:
            print(f"{idx:04d}: {line}")


def auto_conclusion(df):
    section("8. Automatic diagnostic conclusion")

    messages = []

    if "temperature" in df.columns:
        tmax = df["temperature"].max()
        tmin = df["temperature"].min()
        if tmax <= 10:
            messages.append(
                f"[WEATHER] temperature range is {tmin}–{tmax}. "
                "This is unlikely to be raw Celsius for Madrid summer. "
                "It may be normalized/scaled, synthetic/template-based, or generated from a wrong source."
            )

    if "wind" in df.columns:
        wmax = df["wind"].max()
        wmin = df["wind"].min()
        if wmax <= 3:
            messages.append(
                f"[WEATHER] wind range is {wmin}–{wmax}. "
                "This is unlikely to be raw wind speed unless the unit/scale was transformed."
            )

    # 日重复
    tmp = df.copy()
    tmp["date_utc"] = tmp["time_dt_utc"].dt.date
    for c in WEATHER_COLS:
        if c in tmp.columns:
            daily_nuniq = tmp.groupby("date_utc")[c].nunique()
            one_value_ratio = (daily_nuniq == 1).mean()
            if one_value_ratio > 0.8:
                messages.append(
                    f"[WEATHER] {c} has only one unique value per day on {one_value_ratio:.1%} of days. "
                    "It looks like daily weather values repeated to hourly timestamps, not true hourly weather."
                )

    # day-of-month 模式
    daily = tmp.sort_values("time_dt_utc").groupby("date_utc").first().reset_index()
    daily["day"] = pd.to_datetime(daily["date_utc"]).dt.day
    for c in WEATHER_COLS:
        if c in daily.columns:
            by_day = daily.groupby("day")[c].agg(["count", "std"])
            valid = by_day[by_day["count"] >= 3]
            if len(valid) > 0:
                zero_std_ratio = (valid["std"].fillna(0) < 1e-8).mean()
                if zero_std_ratio > 0.8:
                    messages.append(
                        f"[WEATHER] {c} is highly consistent for the same day-of-month "
                        f"(zero-std ratio={zero_std_ratio:.1%}). "
                        "This suggests a repeated monthly template rather than real chronological weather."
                    )

    # 日历
    tmp["weekday_madrid"] = tmp["time_dt_madrid"].dt.weekday
    tmp["calc_sat_madrid"] = (tmp["weekday_madrid"] == 5).astype(int)
    tmp["calc_sun_madrid"] = (tmp["weekday_madrid"] == 6).astype(int)

    if "is_saturday" in tmp.columns:
        mismatch_sat = int((tmp["is_saturday"] != tmp["calc_sat_madrid"]).sum())
        if mismatch_sat > 100:
            messages.append(
                f"[CALENDAR] is_saturday mismatches Europe/Madrid timestamp-derived Saturday in {mismatch_sat} rows. "
                "This field is very likely wrong and should be recalculated."
            )

    if "is_sunday" in tmp.columns:
        mismatch_sun = int((tmp["is_sunday"] != tmp["calc_sun_madrid"]).sum())
        if mismatch_sun > 100:
            messages.append(
                f"[CALENDAR] is_sunday mismatches Europe/Madrid timestamp-derived Sunday in {mismatch_sun} rows. "
                "This field may also need recalculation."
            )

    if not messages:
        print("No major issues detected by automatic rules.")
    else:
        for i, m in enumerate(messages, 1):
            print(f"{i}. {m}")


def main():
    df = load_ext()

    basic_overview(df)
    weather_stats(df)
    repeated_value_check(df)
    month_and_day_pattern_check(df)
    calendar_check(df)
    compare_backup(df)
    search_generation_scripts()
    auto_conclusion(df)


if __name__ == "__main__":
    main()
