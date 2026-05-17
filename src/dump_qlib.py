"""
Re-dump qlib binary data from qlib_data.csv into the proper per-stock structure.
All parameters are in config.py.
"""

import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from config import QLIB_DIR, CSV_PATH, FEATURE_COLS


def load_calendar(qlib_dir: Path) -> list[pd.Timestamp]:
    cal_file = qlib_dir / "calendars" / "day.txt"
    return sorted(pd.to_datetime(pd.read_csv(cal_file, header=None)[0].tolist()))


def dump_stock(code: str, df: pd.DataFrame, calendar: list[pd.Timestamp], features_dir: Path):
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    start, end = df.index.min(), df.index.max()
    active_cal = [d for d in calendar if start <= d <= end]
    if not active_cal:
        return
    df_aligned = df.reindex(active_cal)
    cal_offset = calendar.index(active_cal[0])
    stock_dir = features_dir / code.lower()
    stock_dir.mkdir(parents=True, exist_ok=True)
    for col in FEATURE_COLS:
        if col not in df_aligned.columns:
            continue
        bin_path = stock_dir / f"{col}.day.bin"
        np.array([cal_offset], dtype=np.float32).tofile(str(bin_path))
        with open(bin_path, "ab") as f:
            df_aligned[col].values.astype(np.float32).tofile(f)


def main():
    print("Loading calendar...")
    calendar = load_calendar(QLIB_DIR)

    print(f"Loading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH, parse_dates=["date"], low_memory=False)
    df = df[["symbol", "date"] + FEATURE_COLS].rename(columns={"symbol": "code"})
    print(f"  Rows: {len(df):,}  |  Stocks: {df['code'].nunique():,}")

    features_dir = QLIB_DIR / "features"
    old_dir = features_dir / "qlib_data"
    if old_dir.exists():
        print(f"Removing old {old_dir} ...")
        shutil.rmtree(old_dir)

    print("Dumping per-stock binary files...")
    instruments = []
    for code, group in tqdm(df.groupby("code"), total=df["code"].nunique()):
        dump_stock(code, group[["date"] + FEATURE_COLS], calendar, features_dir)
        instruments.append(
            f"{code.upper()}\t{group['date'].min().strftime('%Y-%m-%d')}"
            f"\t{group['date'].max().strftime('%Y-%m-%d')}"
        )

    instruments_path = QLIB_DIR / "instruments" / "all.txt"
    instruments_path.write_text("\n".join(sorted(instruments)) + "\n", encoding="utf-8")
    print(f"Wrote {len(instruments)} instruments to {instruments_path}")


if __name__ == "__main__":
    main()
