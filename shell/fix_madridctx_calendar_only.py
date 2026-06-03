import pandas as pd
from pathlib import Path

EXT_PATH = Path("raw_data/MadridCTX/MadridCTX.ext")
BACKUP_PATH = Path("raw_data/MadridCTX/MadridCTX.ext.before_calendar_fix")

df = pd.read_csv(EXT_PATH)

# 备份原始 ext
df.to_csv(BACKUP_PATH, index=False)

# 你的时间戳是 Z 结尾，按 UTC 计算最稳
dt = pd.to_datetime(df["time"], utc=True)
weekday = dt.dt.weekday  # Monday=0, Saturday=5, Sunday=6

# 保留原始 weather 和 is_holiday，只重算这三个日历变量
df["is_saturday"] = (weekday == 5).astype(int)
df["is_sunday"] = (weekday == 6).astype(int)
df["is_working_day"] = ((weekday < 5) & (df["is_holiday"] == 0)).astype(int)

# 保持原始列顺序
cols = [
    "ext_id", "time",
    "wind", "temperature", "precipitation",
    "is_holiday", "is_saturday", "is_sunday", "is_working_day"
]
df = df[cols]

df.to_csv(EXT_PATH, index=False)

print("Saved fixed file:", EXT_PATH)
print("Backup saved:", BACKUP_PATH)
print("\nCalendar means after fix:")
print(df[["is_holiday", "is_saturday", "is_sunday", "is_working_day"]].mean())

print("\nCheck rows / unique time:")
print("rows:", len(df))
print("unique time:", df["time"].nunique())
print("duplicated time:", df["time"].duplicated().sum())
print("nan count:")
print(df.isna().sum())
