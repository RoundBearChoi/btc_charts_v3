#!/usr/bin/env python3
"""FARTCOINUSDT open interest + cached daily price.

Price is cache-only:
    src/cg_data/FARTCOIN_data_daily.csv
Seed that with analyst_get_daily_data.py first.

Open interest is fetched from Binance public futures (no API key) and cached at:
    src/cg_data/FARTCOIN_open_interest_binance.csv
Binance only provides ~30 days of historical OI (strict boundary).

Three panels: FARTCOIN close + SMA50/SMA111, OI value (USD), OI z-score.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import requests

from analyst_get_daily_data import daily_cache_path, load_daily

# ====================== CONFIG ======================
SYMBOL = "FARTCOINUSDT"
PRICE_SYMBOL = "FARTCOIN"
LOOKBACK_DAYS = 27          # Binance OI hist is strictly ~30 days; stay safely inside
STALE_AFTER_HOURS = 6
REQUEST_PAUSE_SEC = 0.2

SMA_FAST = 50
SMA_SLOW = 111
ZSCORE_WINDOW = 14          # days (short, because we only have ~30 days)

BLOCK_WINDOW = True
SHOW_GRID = True
FIGURE_SIZE = (14, 11)
HEIGHT_RATIOS = (2.5, 1.8, 1.2)

PRICE_COLOR = "#1f77b4"
SMA50_COLOR = "#2ca02c"
SMA111_COLOR = "#ff7f0e"
OI_COLOR = "#1f77b4"
ZSCORE_COLOR = "#d62728"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "cg_data"
CACHE_FILE = DATA_DIR / "FARTCOIN_open_interest_binance.csv"
BINANCE_URL = "https://fapi.binance.com/futures/data/openInterestHist"
# ====================================================


def _backend_is_interactive() -> bool:
    backend = matplotlib.get_backend().lower()
    return backend not in {"agg", "svg", "pdf", "ps", "cairo", "template"}


def format_month_year(x, _p=None) -> str:
    return mdates.num2date(x).strftime("%b %Y")


def add_quarter_date_formatters(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator())
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_month_year))
    ax.tick_params(axis="x", which="major", labelsize=8, rotation=30)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")


def format_price(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    abs_v = abs(value)
    if abs_v >= 100:
        return f"${value:,.0f}"
    if abs_v >= 1:
        return f"${value:,.2f}"
    if abs_v >= 0.01:
        return f"${value:,.4f}"
    return f"${value:.6f}"


def _as_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _naive_utc_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def lookback_start(days: int = LOOKBACK_DAYS) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


def fetch_binance_oi(
    symbol: str = SYMBOL,
    start: datetime | None = None,
    days: int = LOOKBACK_DAYS,
    period: str = "1d",
) -> pd.DataFrame:
    start = _as_utc(start or lookback_start(days))
    end = datetime.now(timezone.utc)
    earliest_allowed = end - timedelta(days=29)
    if start < earliest_allowed:
        start = earliest_allowed
        print(f"Clamped start time to {start.strftime('%Y-%m-%d %H:%M')} UTC (Binance 30-day limit)")

    current_start = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    rows: list[dict] = []

    print(f"Fetching {symbol} open interest from {start.strftime('%Y-%m-%d %H:%M')} UTC...")
    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "period": period,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": 500,
        }
        try:
            resp = requests.get(BINANCE_URL, params=params, timeout=20)
            if resp.status_code == 429:
                print("Binance 429 \u2014 sleeping 2s")
                time.sleep(2)
                continue
            if resp.status_code == 400:
                print("Binance 400 (likely lookback too long); retrying with shorter window...")
                shorter = end - timedelta(days=25)
                current_start = int(shorter.timestamp() * 1000)
                params["startTime"] = current_start
                resp = requests.get(BINANCE_URL, params=params, timeout=20)
            resp.raise_for_status()
            batch = resp.json()
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Binance OI request failed: {exc}") from exc

        if not isinstance(batch, list) or not batch:
            break

        rows.extend(batch)
        last_ts = int(batch[-1]["timestamp"])
        current_start = last_ts + 1
        if len(batch) < 500:
            break
        if REQUEST_PAUSE_SEC > 0:
            time.sleep(REQUEST_PAUSE_SEC)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "oi_value"])

    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame["oi_value"] = pd.to_numeric(frame["sumOpenInterestValue"], errors="coerce")
    frame = frame[["timestamp", "oi_value"]].dropna()
    frame = frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    return frame.reset_index(drop=True)


def load_oi_cache() -> pd.DataFrame:
    if not CACHE_FILE.exists():
        return pd.DataFrame(columns=["timestamp", "oi_value"])
    df = pd.read_csv(CACHE_FILE, parse_dates=["timestamp"])
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "oi_value"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True)
    df["oi_value"] = pd.to_numeric(df["oi_value"], errors="coerce")
    df = df.dropna(subset=["timestamp", "oi_value"])
    return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def save_oi_cache(df: pd.DataFrame) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    out[["timestamp", "oi_value"]].to_csv(CACHE_FILE, index=False)
    return CACHE_FILE


def load_or_update_oi(days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    cutoff = lookback_start(days)
    cached = load_oi_cache()
    if not cached.empty:
        cached = cached[cached["timestamp"] >= cutoff].reset_index(drop=True)

    now = datetime.now(timezone.utc)
    if cached.empty:
        fresh = fetch_binance_oi(SYMBOL, start=cutoff, days=days)
        if fresh.empty:
            raise RuntimeError("Binance returned no open interest data.")
        path = save_oi_cache(fresh)
        print(f"Saved {len(fresh)} OI rows \u2192 {path}")
        return fresh

    latest = _as_utc(cached["timestamp"].max().to_pydatetime())
    gap_hours = (now - latest).total_seconds() / 3600
    if gap_hours <= STALE_AFTER_HOURS:
        print(
            f"OI cache current through {latest.strftime('%Y-%m-%d %H:%M')} UTC "
            f"({len(cached)} rows)."
        )
        return cached

    print(f"OI cache is {gap_hours:.1f} hours behind; fetching tail...")
    fresh = fetch_binance_oi(SYMBOL, start=latest, days=days)
    if fresh.empty:
        print("No new OI rows; using existing cache.")
        return cached
    combined = pd.concat([cached, fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    combined = combined[combined["timestamp"] >= cutoff].reset_index(drop=True)
    path = save_oi_cache(combined)
    print(f"Saved {len(combined)} OI rows \u2192 {path}")
    return combined


def add_oi_zscore(series: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
    min_periods = max(5, window // 2)
    mean = series.rolling(window=window, min_periods=min_periods).mean()
    std = series.rolling(window=window, min_periods=min_periods).std().replace(0, np.nan)
    return (series - mean) / std


def _require_daily(symbol: str) -> pd.DataFrame:
    path = daily_cache_path(symbol)
    raw = load_daily(symbol)
    if raw.empty or "close" not in raw.columns:
        raise FileNotFoundError(
            f"No {symbol} daily cache at {path}.\n"
            "Run analyst_get_daily_data.py first."
        )
    raw = raw.sort_index()
    raw = raw[raw["close"].notna()]
    if raw.empty:
        raise ValueError(f"{path} has no usable close prices.")
    print(
        f"Using cached {symbol} daily: {raw.index.min().date()} \u2192 "
        f"{raw.index.max().date()} ({len(raw)} rows)\n  {path}"
    )
    return raw


def print_stats(df: pd.DataFrame) -> None:
    if df.empty:
        return
    print("=" * 55)
    print("FARTCOINUSDT Open Interest + Price Context (Last ~27 days)")
    print("=" * 55)
    print(f"Period:           {df['timestamp'].min().date()} \u2192 {df['timestamp'].max().date()}")
    print(f"# OI prints:      {len(df):,}")
    print(f"Latest OI value:  ${df['oi_value'].iloc[-1]:,.0f}")
    print(f"Mean / Max / Min: ${df['oi_value'].mean():,.0f} / ${df['oi_value'].max():,.0f} / ${df['oi_value'].min():,.0f}")
    print("=" * 55)
    print()


def draw(block_window: bool = BLOCK_WINDOW) -> None:
    oi_df = load_or_update_oi()
    if oi_df.empty:
        raise RuntimeError("No open interest data available.")
    print_stats(oi_df)

    oi = oi_df.set_index("timestamp").sort_index()
    oi.index = pd.to_datetime(oi.index, utc=True)
    daily_oi = oi["oi_value"].resample("D").last()
    daily_oi.index = _naive_utc_index(daily_oi.index)
    daily_z = add_oi_zscore(daily_oi)

    price = _require_daily(PRICE_SYMBOL)
    price = price.copy()
    price.index = _naive_utc_index(price.index)
    price[f"SMA{SMA_FAST}"] = price["close"].rolling(window=SMA_FAST).mean()
    price[f"SMA{SMA_SLOW}"] = price["close"].rolling(window=SMA_SLOW).mean()
    start = daily_oi.index.min() - pd.Timedelta(days=5)
    end = daily_oi.index.max() + pd.Timedelta(days=5)
    price = price.loc[start:end]
    if price.empty:
        raise ValueError(
            "FARTCOIN daily cache does not overlap the OI window. "
            "Run analyst_get_daily_data.py first."
        )

    fig = plt.figure(figsize=FIGURE_SIZE)
    plt.style.use("fast")
    gs = fig.add_gridspec(3, 1, height_ratios=list(HEIGHT_RATIOS), hspace=0.08)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    ax1.plot(price.index, price["close"], color=PRICE_COLOR, linewidth=1.3, label="FARTCOIN Close")
    ax1.plot(
        price.index, price[f"SMA{SMA_FAST}"],
        color=SMA50_COLOR, linewidth=1.15, label=f"{SMA_FAST}-Day SMA",
    )
    ax1.plot(
        price.index, price[f"SMA{SMA_SLOW}"],
        color=SMA111_COLOR, linewidth=1.15, label=f"{SMA_SLOW}-Day SMA",
    )
    ax1.set_ylabel("FARTCOIN Price (USD)")
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _p: format_price(x)))
    ax1.set_title("FARTCOIN Price + Open Interest (USD) | Last ~27 Days", fontsize=14, pad=12)
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.92)
    if SHOW_GRID:
        ax1.grid(True, alpha=0.3)

    ax2.plot(daily_oi.index, daily_oi, color=OI_COLOR, linewidth=1.4, label="Open Interest (USD)")
    ax2.fill_between(daily_oi.index, daily_oi, daily_oi.min(), color=OI_COLOR, alpha=0.15)
    ax2.set_ylabel("Open Interest (USD)")
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _p: f"${x/1e6:.1f}M"))
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.92)
    if SHOW_GRID:
        ax2.grid(True, alpha=0.3)

    ax3.plot(daily_oi.index, daily_z, color=ZSCORE_COLOR, linewidth=1.4, label=f"OI Z-Score ({ZSCORE_WINDOW}d)")
    ax3.axhline(0, color="black", linewidth=0.9, alpha=0.8)
    ax3.axhline(2, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.85, label="+2\u03c3")
    ax3.axhline(-2, color="#2ca02c", linestyle="--", linewidth=1.2, alpha=0.85, label="-2\u03c3")
    ax3.set_ylabel("Z-Score")
    ax3.set_xlabel("Date")
    ax3.legend(loc="upper left", fontsize=8, framealpha=0.92)
    if SHOW_GRID:
        ax3.grid(True, alpha=0.3)

    add_quarter_date_formatters(ax1)
    add_quarter_date_formatters(ax2)
    add_quarter_date_formatters(ax3)
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    ax1.tick_params(axis="x", labelbottom=False)
    ax2.tick_params(axis="x", labelbottom=False)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=0.08)

    if not _backend_is_interactive():
        out = "fartcoin_open_interest.png"
        plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"Chart saved to: {out}")
        plt.close(fig)
        return

    print(f"Using interactive backend: {matplotlib.get_backend()}")
    plt.show(block=block_window)
    if block_window:
        plt.close(fig)


if __name__ == "__main__":
    draw()
