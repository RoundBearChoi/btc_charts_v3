#!/usr/bin/env python3
"""Bitcoin Price-to-Volatility (P2V) approximation.

Reads the existing CoinGecko daily cache:
    src/cg_data/BTC_data_daily.csv

Does not download. Seed with analyst_get_daily_data.py first.

Updated to Plan C's improved formula (Dec 2026):
    V = [ m × ln(P / A) + ln(P / ATH) ] / σ

Where:
- A  = half-age average (causal)
- ATH = all-time high so far (causal)
- σ  = volatility (EW std of daily log returns, ~2y half-life)
- m  = weight on the half-age log-distance term

Then percentile-ranked (causal) against all history up to that point.

Outputs:
- Price chart with half-age average
- P2V percentile oscillator (0-100) with blue-to-red gradient
- Rolling z-score panel
- Snapshot of the latest reading
"""

from __future__ import annotations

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
from matplotlib.colors import LinearSegmentedColormap

from analyst_get_daily_data import load_daily

# ====================== CONFIG ======================
DAYS_BACK = None          # None = full history, or e.g. 360*5
BLOCK_WINDOW = True
SHOW_GRID = True
FIGURE_SIZE = (14, 11)
HEIGHT_RATIOS = (3, 1, 1)

# Volatility (exponentially weighted std of daily log returns)
VOL_HALFLIFE_DAYS = 365 * 2   # ~2 years (Plan C's stated setting)
VOL_MIN_PERIODS = 60

# Half-age average starts after this many days of history
MIN_HISTORY_DAYS = 365

# Weight on the half-age log-distance term (m in Plan C's formula)
# Adjust this once more precise guidance is available.
M_HALFAGE = 1.0

# Z-score
ZSCORE_WINDOW = 360

# Plot colors
PRICE_COLOR = "#1f77b4"
HALFAGE_COLOR = "#ff7f0e"
ZSCORE_COLOR = "#d62728"

# Blue (lows) → green → yellow → orange → red (highs)
P2V_CMAP = LinearSegmentedColormap.from_list(
    "p2v",
    [
        "#0a2a6b",   # deep blue
        "#1e6bb8",   # blue
        "#2ca02c",   # green
        "#ffd700",   # yellow
        "#ff7f0e",   # orange
        "#d62728",   # red
        "#8b0000",   # dark red
    ],
    N=256,
)
# ====================================================


def _backend_is_interactive() -> bool:
    backend = matplotlib.get_backend().lower()
    return backend not in {"agg", "svg", "pdf", "ps", "cairo", "template"}


def format_price(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    abs_v = abs(value)
    if abs_v >= 100:
        return f"${value:,.0f}"
    if abs_v >= 1:
        return f"${value:,.2f}"
    return f"${value:.4f}"


def add_year_date_formatters(ax) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", which="major", labelsize=9)
    ax.tick_params(axis="x", which="minor", labelsize=7)


def plot_p2v_gradient(ax, x, y, cmap=P2V_CMAP, ymin: float = 0.0) -> None:
    """Filled area colored by percentile value (blue low → red high)."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    norm = plt.Normalize(0, 100)

    # Thin vertical strips so the color tracks the value
    for i in range(len(y) - 1):
        if np.isnan(y[i]) or np.isnan(y[i + 1]):
            continue
        color = cmap(norm(y[i]))
        ax.fill_between(
            [x[i], x[i + 1]],
            [y[i], y[i + 1]],
            ymin,
            color=color,
            linewidth=0,
            alpha=0.92,
            zorder=1,
        )

    # Thin edge line for definition
    ax.plot(x, y, color="black", linewidth=0.4, alpha=0.7, zorder=2)


def add_zscore(df: pd.DataFrame, window: int = ZSCORE_WINDOW) -> pd.DataFrame:
    """Rolling z-score of close."""
    min_periods = max(30, window // 2)
    mean = df["close"].rolling(window=window, min_periods=min_periods).mean()
    std = df["close"].rolling(window=window, min_periods=min_periods).std().replace(0, np.nan)
    df["zscore"] = (df["close"] - mean) / std
    return df


def compute_p2v(df: pd.DataFrame) -> pd.DataFrame:
    """Add P2V components to a daily close series.

    Implements Plan C's updated formula:
        V = [ m × ln(P / A) + ln(P / ATH) ] / σ
    """
    out = df.copy()
    close = out["close"]

    # Log returns for volatility
    log_ret = np.log(close / close.shift(1))

    # Exponentially weighted std of log returns (volatility σ)
    vol = log_ret.ewm(
        halflife=VOL_HALFLIFE_DAYS,
        min_periods=VOL_MIN_PERIODS,
        adjust=False,
    ).std()
    out["vol"] = vol

    # Running age in days (from first valid close)
    age_days = pd.Series((out.index - out.index[0]).days, index=out.index)
    half_age = np.maximum(age_days // 2, MIN_HISTORY_DAYS)
    half_age = pd.Series(half_age, index=out.index)

    # Half-age average (causal rolling mean) — A
    halfage_avg = pd.Series(index=out.index, dtype="float64")
    for i in range(len(out)):
        window = int(half_age.iloc[i])
        start = max(0, i - window + 1)
        halfage_avg.iloc[i] = close.iloc[start:i + 1].mean()
    out["halfage_avg"] = halfage_avg

    # All-time high so far (causal) — ATH
    out["ath"] = close.cummax()

    # Log distances
    # ln(P / A) and ln(P / ATH); protect against non-positive values
    with np.errstate(divide="ignore", invalid="ignore"):
        log_halfage = np.log(close / halfage_avg)
        log_ath = np.log(close / out["ath"])

    log_halfage = pd.Series(log_halfage, index=out.index).replace([np.inf, -np.inf], np.nan)
    log_ath = pd.Series(log_ath, index=out.index).replace([np.inf, -np.inf], np.nan)

    # Scale the weighted sum by volatility
    vol_safe = vol.replace(0, np.nan)
    score = (M_HALFAGE * log_halfage + log_ath) / vol_safe
    out["p2v_score"] = score

    # Percentile rank against all history up to this point
    # (causal version — matches Plan C's live-style test)
    percentile = pd.Series(index=out.index, dtype="float64")
    for i in range(len(out)):
        past = score.iloc[:i + 1].dropna()
        if len(past) < 2:
            percentile.iloc[i] = np.nan
            continue
        current = score.iloc[i]
        if pd.isna(current):
            percentile.iloc[i] = np.nan
            continue
        # Percentile of current value within past scores
        percentile.iloc[i] = (past < current).mean() * 100.0
    out["p2v_percentile"] = percentile

    # Z-score
    out = add_zscore(out)

    return out


def print_snapshot(df: pd.DataFrame) -> None:
    last = df.iloc[-1]
    print("=" * 64)
    print("Bitcoin P2V snapshot (log formula)")
    print("=" * 64)
    print(f"Date:               {df.index[-1].date()}")
    print(f"Close:              {format_price(last['close'])}")
    print(f"Half-age average:   {format_price(last['halfage_avg'])}")
    print(f"ATH so far:         {format_price(last['ath'])}")
    print(f"Vol (EW std):       {last['vol']:.4f}" if pd.notna(last["vol"]) else "Vol: n/a")
    print(f"P2V percentile:     {last['p2v_percentile']:.2f}" if pd.notna(last["p2v_percentile"]) else "P2V: n/a")
    z = last.get("zscore")
    print(f"Z-Score ({ZSCORE_WINDOW}d):   {z:.2f}" if pd.notna(z) else f"Z-Score ({ZSCORE_WINDOW}d): n/a")
    print(f"Rows:               {len(df)}")
    print("=" * 64)
    print()


def draw(block_window: bool = BLOCK_WINDOW) -> None:
    raw = load_daily("BTC")
    if raw.empty or "close" not in raw.columns:
        raise FileNotFoundError(
            "No BTC daily cache. Run analyst_get_daily_data.py first."
        )

    df = raw.sort_index()
    df = df[df["close"].notna()].copy()
    print(
        f"Using cached BTC daily: {df.index.min().date()} → "
        f"{df.index.max().date()} ({len(df)} rows)"
    )

    df = compute_p2v(df)

    if DAYS_BACK is not None:
        df = df.iloc[-DAYS_BACK:]

    print_snapshot(df)

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1,
        figsize=FIGURE_SIZE,
        gridspec_kw={"height_ratios": list(HEIGHT_RATIOS)},
        sharex=True,
    )
    plt.style.use("fast")

    # Price + half-age average
    ax1.plot(df.index, df["close"], label="BTC Close", color=PRICE_COLOR, linewidth=1.1)
    ax1.plot(
        df.index, df["halfage_avg"],
        label="Half-age average",
        color=HALFAGE_COLOR, linewidth=1.4, linestyle="--",
    )
    ax1.set_title("Bitcoin Price + Half-Age Average", fontsize=14, pad=12)
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _p: format_price(x)))
    if SHOW_GRID:
        ax1.grid(True, alpha=0.5, linestyle=":")

    # P2V percentile with gradient fill (blue low → red high)
    plot_p2v_gradient(ax2, df.index, df["p2v_percentile"], cmap=P2V_CMAP, ymin=0)
    ax2.axhline(99, color="red", linestyle="--", alpha=0.55, linewidth=0.8, zorder=3)
    ax2.axhline(1, color="#1e6bb8", linestyle="--", alpha=0.55, linewidth=0.8, zorder=3)
    ax2.set_ylabel("P2V percentile")
    ax2.set_ylim(-2, 102)
    if SHOW_GRID:
        ax2.grid(True, alpha=0.35, linestyle=":", zorder=0)

    # Z-score panel
    ax3.plot(
        df.index, df["zscore"],
        color=ZSCORE_COLOR, linewidth=1.3,
        label=f"Z-Score ({ZSCORE_WINDOW}d)",
    )
    ax3.axhline(0, color="black", linewidth=0.8, alpha=0.7)
    ax3.axhline(2, color="red", linestyle="--", alpha=0.6, label="+2σ")
    ax3.axhline(-2, color="green", linestyle="--", alpha=0.6, label="-2σ")
    ax3.axhline(3, color="darkred", linestyle=":", alpha=0.5)
    ax3.axhline(-3, color="darkgreen", linestyle=":", alpha=0.5)
    ax3.set_ylabel("Z-Score")
    ax3.set_xlabel("Date")
    ax3.legend(loc="upper left", fontsize=8)
    if SHOW_GRID:
        ax3.grid(True, alpha=0.35, linestyle=":")

    add_year_date_formatters(ax1)
    add_year_date_formatters(ax2)
    add_year_date_formatters(ax3)
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    ax1.tick_params(axis="x", labelbottom=False)
    ax2.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()

    if not _backend_is_interactive():
        plt.savefig("btc_p2v.png", dpi=150, bbox_inches="tight", facecolor="white")
        print("Chart saved to: btc_p2v.png")
        plt.close(fig)
        return

    print(f"Using interactive backend: {matplotlib.get_backend()}")
    plt.show(block=block_window)
    if block_window:
        plt.close(fig)


if __name__ == "__main__":
    draw()
