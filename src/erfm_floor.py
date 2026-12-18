#!/usr/bin/env python3
"""Empirical Realized Floor Model (ERFM) for Bitcoin — simplified.

Public ERFM formula:
    ERFM = ((Realized Cap - Smoothed Transfer Volume) / 21_000_000) * 0.85

Transfer volume (TxTfrValAdjUSD / Glassnode BTC_TOTALVOLUME) is not available
on the free Coin Metrics community API, so this version uses the simplified
form that only needs Realized Cap:

    ERFM = (Realized Cap / 21_000_000) * 0.85

This is equivalent to a 0.85-scaled Realized Price. It tracks the network's
aggregate cost basis and is still useful as a structural floor reference.

Requires:
- Realized Cap cache from src/cm_get_realized_cap.py
- BTC daily price cache from analyst_get_daily_data.py or demo_get_daily_data.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import pandas as pd

from analyst_get_daily_data import daily_cache_path, load_daily
from cm_get_realized_cap import load_realized_cap

# --- config ---
SUPPLY = 21_000_000
SIGMA = 0.15  # 0.85 multiplier

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "cm_data"
ERFM_CACHE = DATA_DIR / "BTC_erfm_daily.csv"


def _naive_day_index(df: pd.DataFrame) -> pd.DataFrame:
    """Force a naive UTC-midnight DatetimeIndex so joins don't fail on tz."""
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.floor("D")
    out.index.name = "time"
    return out[~out.index.duplicated(keep="last")].sort_index()


def compute_erfm(rcap: pd.DataFrame) -> pd.DataFrame:
    """Simplified ERFM from Realized Cap only."""
    out = rcap.copy()
    if "realized_cap" not in out.columns:
        raise ValueError("realized_cap column missing — run cm_get_realized_cap.py first")
    out["erfm"] = (out["realized_cap"] / SUPPLY) * (1 - SIGMA)
    out["erfm"] = out["erfm"].clip(lower=0)
    return out


def save_erfm(df: pd.DataFrame) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ["realized_cap", "erfm", "PriceUSD"] if c in df.columns]
    df[cols].to_csv(ERFM_CACHE)
    return ERFM_CACHE


def load_erfm() -> pd.DataFrame:
    if not ERFM_CACHE.exists():
        return pd.DataFrame()
    df = pd.read_csv(ERFM_CACHE, index_col=0, parse_dates=True)
    return _naive_day_index(df)


def get_erfm(force_refresh: bool = True) -> pd.DataFrame:
    if not force_refresh and ERFM_CACHE.exists():
        df = load_erfm()
        print(f"Using existing ERFM cache: {df.index.min().date()} → {df.index.max().date()} ({len(df)} rows)")
        return df

    rcap = _naive_day_index(load_realized_cap())
    if rcap.empty:
        raise SystemExit(
            "No realized cap cache. Run src/cm_get_realized_cap.py first."
        )

    erfm_df = compute_erfm(rcap)
    path = save_erfm(erfm_df)
    print(f"Saved {len(erfm_df)} rows → {path}")
    print(f"Range: {erfm_df.index.min().date()} → {erfm_df.index.max().date()}")
    if not erfm_df.empty:
        latest = erfm_df.iloc[-1]
        print(f"Latest ERFM (simplified): ${latest['erfm']:,.0f}")
        print(f"Latest realized price: ${latest['realized_cap']/SUPPLY:,.0f}")
    return erfm_df


def load_price() -> pd.DataFrame:
    path = daily_cache_path("BTC")
    if not path.exists():
        raise FileNotFoundError(
            f"No BTC daily price cache at {path}. "
            "Run analyst_get_daily_data.py or demo_get_daily_data.py first."
        )
    return _naive_day_index(load_daily("BTC"))


def plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(df.index, df["close"], color="#ff7f0e", linewidth=1.0, label="BTC Price", alpha=0.9)
    ax.plot(df.index, df["erfm"], color="#1f77b4", linewidth=1.6, label="ERFM Floor (simplified)")
    ax.set_yscale("log")
    ax.set_ylabel("USD (log)")
    ax.set_title("Bitcoin Price vs Simplified Empirical Realized Floor Model")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()


def main() -> None:
    erfm = get_erfm(force_refresh=True)
    if erfm.empty:
        raise SystemExit("No ERFM data.")

    price = load_price()
    if price.empty:
        raise SystemExit("No BTC price data.")

    df = erfm.join(price[["close"]], how="inner").sort_index()
    if df.empty:
        raise SystemExit("No overlapping dates between realized cap and price.")

    # Drop early sparse period
    df = df[df.index >= "2011-08-01"]

    print(f"Plotting {len(df)} days: {df.index.min().date()} → {df.index.max().date()}")
    plot(df)


if __name__ == "__main__":
    main()
