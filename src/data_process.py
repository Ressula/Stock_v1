"""
Data preparation pipeline for Stock project.
Steps:
  1. Build stock universe: exclude BJ exchange and ST stocks (per date)
  2. Build trading calendar from trade_cal.csv
  3. Merge daily price files; fill suspension gaps with NaN
  4. Output a single processed.csv keyed by (ts_code, trade_date)
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR  = Path(__file__).parent.parent / "data"
DAILY_DIR = DATA_DIR / "daily"
ST_DIR    = DATA_DIR / "stock_st"
OUTPUT    = DATA_DIR / "processed.csv"


def load_universe(basic_path: Path) -> pd.DataFrame:
    """Return non-BJ stocks with ts_code and list_date."""
    basic = pd.read_csv(basic_path, dtype=str)
    universe = basic[~basic["ts_code"].str.endswith(".BJ")][["ts_code", "list_date"]].copy()
    print(f"Universe: {len(universe)} stocks (excluded {len(basic) - len(universe)} BJ stocks)")
    return universe


def load_st_set(st_dir: Path) -> set[tuple[str, str]]:
    """Return a set of (ts_code, trade_date) pairs where the stock is ST."""
    dfs = [
        pd.read_csv(f, dtype=str, usecols=["ts_code", "trade_date"])
        for f in st_dir.glob("*.csv")
    ]
    if not dfs:
        return set()
    st_df = pd.concat(dfs, ignore_index=True).drop_duplicates()
    st_set = set(zip(st_df["ts_code"], st_df["trade_date"]))
    print(f"ST records: {len(st_set)} (ts_code, date) pairs across {len(dfs)} files")
    return st_set


def load_trading_days(cal_path: Path) -> list[str]:
    """Return sorted list of trading day strings (YYYYMMDD) where is_open=1."""
    cal = pd.read_csv(cal_path, dtype=str, usecols=["cal_date", "is_open"])
    days = sorted(cal.loc[cal["is_open"] == "1", "cal_date"].unique().tolist())
    print(f"Trading calendar: {len(days)} days ({days[0]} → {days[-1]})")
    return days


def load_daily_data(daily_dir: Path, trading_days: list[str]) -> pd.DataFrame:
    """Read all daily CSV files that exist and concatenate."""
    dfs = []
    missing_files = 0
    for date_str in trading_days:
        f = daily_dir / f"{date_str}.csv"
        if not f.exists():
            missing_files += 1
            continue
        dfs.append(pd.read_csv(f, dtype={"ts_code": str, "trade_date": str}))

    if missing_files:
        print(f"  {missing_files} trading days have no daily file (skipped)")

    daily = pd.concat(dfs, ignore_index=True)
    print(f"Raw daily rows loaded: {len(daily):,}")
    return daily


def build_full_index(universe: pd.DataFrame, trading_days: list[str]) -> pd.DataFrame:
    """
    Cross-join universe × trading_days, keeping only dates >= each stock's list_date.
    Returns a DataFrame with columns [ts_code, trade_date].
    """
    td_df = pd.DataFrame({"trade_date": trading_days})

    # Cross join via merge on a dummy key
    universe = universe.assign(_key=1)
    td_df    = td_df.assign(_key=1)
    full     = universe.merge(td_df, on="_key").drop(columns="_key")

    # Keep only dates on or after listing date
    full = full[full["trade_date"] >= full["list_date"]][["ts_code", "trade_date"]].copy()
    print(f"Full index after list_date filter: {len(full):,} rows")
    return full


def main():
    print("=== Step 1: Stock universe ===")
    universe = load_universe(DATA_DIR / "basic.csv")

    print("\n=== Step 2: ST records ===")
    st_set = load_st_set(ST_DIR)

    print("\n=== Step 3: Trading calendar ===")
    trading_days = load_trading_days(DATA_DIR / "trade_cal.csv")
    # Only keep days that have an actual daily file
    available_days = [d for d in trading_days if (DAILY_DIR / f"{d}.csv").exists()]
    print(f"Days with daily data: {len(available_days)} ({available_days[0]} → {available_days[-1]})")

    print("\n=== Step 4: Load daily price data ===")
    daily = load_daily_data(DAILY_DIR, available_days)

    print("\n=== Step 5: Filter universe and ST stocks ===")
    universe_codes = set(universe["ts_code"])
    daily = daily[daily["ts_code"].isin(universe_codes)].copy()

    # Remove ST observations (per date)
    st_mask = daily.apply(lambda r: (r["ts_code"], r["trade_date"]) in st_set, axis=1)
    daily = daily[~st_mask].copy()
    print(f"Rows after universe + ST filter: {len(daily):,}")

    print("\n=== Step 6: Build complete index (suspension → NaN) ===")
    full_idx = build_full_index(universe, available_days)

    # Remove ST (ts_code, trade_date) pairs from the full index
    st_df = pd.DataFrame(list(st_set), columns=["ts_code", "trade_date"])
    full_idx = full_idx.merge(st_df.assign(_st=True), on=["ts_code", "trade_date"], how="left")
    full_idx = full_idx[full_idx["_st"].isna()].drop(columns="_st").copy()
    print(f"Full index after ST filter: {len(full_idx):,} rows")

    print("\n=== Step 7: Left join to fill suspension gaps with NaN ===")
    result = full_idx.merge(daily, on=["ts_code", "trade_date"], how="left")
    result.sort_values(["ts_code", "trade_date"], inplace=True)
    result.reset_index(drop=True, inplace=True)

    suspended = result["close"].isna().sum()
    print(f"Final shape: {result.shape}  |  Suspension (NaN close) rows: {suspended:,}")

    print(f"\n=== Step 8: Save to {OUTPUT} ===")
    result.to_csv(OUTPUT, index=False)
    print("Done.")


if __name__ == "__main__":
    main()
