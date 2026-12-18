#!/usr/bin/env python3
"""Empirical Realized Floor Model (ERFM) for Bitcoin.

Based on the publicly described ERFM:
    ERFM = ((Realized Cap - Smoothed Transfer Volume) / 21_000_000) * 0.85

Data sources (free Coin Metrics community API):
- Realized Cap derived from CapMrktCurUSD / CapMVRVCur
- Transfer volume: TxTfrValAdjUSD (adjusted USD transfer value)

Smoothing: 500-day SMA on transfer volume (matches common public implementations).

Caches results and plots ERFM vs spot price.
Requires local BTC daily price cache from analyst_get_daily_data.py / demo_get_daily_data.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import pandas as pd
import requests

from analyst_get_daily_data import daily_cache_path, load_daily

# --- config ---
CM_BASE = "https://community-api.coinmetrics.io/v4"
METRICS = "CapMrktCurUSD,CapMVRVCur,TxTfrValAdjUSD,PriceUSD"
PAGE_SIZE = 10000
REQUEST_TIMEOUT = 60
SUPPLY = 21_000_000
SIGMA = 0.15  # 0.85 multiplier
VOLUME_SMA = 500  # days

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "cm_data"
ERFM_CACHE = DATA_DIR / "BTC_erfm_daily.csv"


def _naive_day_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.floor("D")
    out.index.name = "time"
    return out[~out.index.duplicated(keep="last")].sort_index()


def _fetch_page(next_page_token: str | None = None) -> dict:
    params = {
        "assets": "btc",
        "metrics": METRICS,
        "frequency": "1d",
        "page_size": PAGE_SIZE,
    }
    if next_page_token:
        params["next_page_token"] = next_page_token
    url = f"{CM_BASE}/timeseries/asset-metrics"
    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_cm_data() -> pd.DataFrame:
    print(f"Fetching from {CM_BASE}")
    rows = []
    token = None
    page = 0
    while True:
        page += 1
        payload = _fetch_page(token)
        data = payload.get("data") or []
        rows.extend(data)
        print(f"  page {page}: {len(data)} rows (total {len(rows)})")
        token = payload.get("next_page_token")
        if not token:
            break
    if not rows:
        raise RuntimeError("Coin Metrics community API returned no data")

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"]).dt.floor("D")
    df = df.set_index("time").sort_index()
    df.index.name = "time"
    df = df[~df.index.duplicated(keep="last")]

    for col in ["CapMrktCurUSD", "CapMVRVCur", "TxTfrValAdjUSD", "PriceUSD"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = (
        df["CapMrktCurUSD"].notna()
        & df["CapMVRVCur"].notna()
        & (df["CapMVRVCur"] > 0)
    )
    out = df.loc[mask].copy()
    out["realized_cap"] = out["CapMrktCurUSD"] / out["CapMVRVCur"]
    return out


def compute_erfm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tfr_vol_sma"] = out["TxTfrValAdjUSD"].rolling(VOLUME_SMA, min_periods=1).mean()
    residual = out["realized_cap"] - out["tfr_vol_sma"]
    out["erfm"] = (residual / SUPPLY) * (1 - SIGMA)
    # Floor can't reasonably go negative for plotting purposes
    out["erfm"] = out["erfm"].clip(lower=0)
    return out


def save_erfm(df: pd.DataFrame) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["realized_cap", "TxTfrValAdjUSD", "tfr_vol_sma", "erfm", "PriceUSD"]
    available = [c for c in cols if c in df.columns]
    df[available].to_csv(ERFM_CACHE)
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
    raw = fetch_cm_data()
    erfm_df = compute_erfm(raw)
    path = save_erfm(erfm_df)
    print(f"Saved {len(erfm_df)} rows → {path}")
    print(f"Range: {erfm_df.index.min().date()} → {erfm_df.index.max().date()}")
    if not erfm_df.empty:
        latest = erfm_df.iloc[-1]
        print(f"Latest ERFM: ${latest['erfm']:,.0f}")
        print(f"Latest realized price approx: ${latest['realized_cap']/SUPPLY:,.0f}")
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
    ax.plot(df.index, df["erfm"], color="#1f77b4", linewidth=1.6, label="ERFM Floor")
    ax.set_yscale("log")
    ax.set_ylabel("USD (log)")
    ax.set_title("Bitcoin Price vs Empirical Realized Floor Model (ERFM)")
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
        raise SystemExit("No overlapping dates.")

    # Drop early sparse period
    df = df[df.index >= "2011-08-01"]

    print(f"Plotting {len(df)} days: {df.index.min().date()} → {df.index.max().date()}")
    plot(df)


if __name__ == "__main__":
    main()
