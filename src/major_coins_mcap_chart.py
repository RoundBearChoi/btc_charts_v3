#!/usr/bin/env python3
"""Interactive market-cap chart for selected major coins.

BTC, ETH, SOL, Pump.fun (PUMP), Hyperliquid (HYPE), Fartcoin.

Uses CoinGecko public /coins/markets. No API key required for light use.
Coins are ordered by market cap (highest first). Chart uses a linear scale.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.pyplot as plt
import pandas as pd
import requests

CG_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"

# CoinGecko id -> short label
COINS = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "solana": "SOL",
    "pump-fun": "PUMP",
    "hyperliquid": "HYPE",
    "fartcoin": "FARTCOIN",
}


def fetch_markets() -> pd.DataFrame:
    ids = ",".join(COINS.keys())
    params = {
        "vs_currency": "usd",
        "ids": ids,
        "order": "market_cap_desc",
        "per_page": 20,
        "page": 1,
        "sparkline": "false",
        "price_change_percentage": "24h",
    }
    print("Fetching market data from CoinGecko...")
    r = requests.get(CG_MARKETS, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    if not data:
        raise SystemExit("No data returned")

    df = pd.DataFrame(data)
    df["label"] = df["id"].map(COINS)
    # Ensure sorted by market cap descending (API already does this, but be explicit)
    df = df.sort_values("market_cap", ascending=False).reset_index(drop=True)
    return df


def format_mcap(v: float) -> str:
    if pd.isna(v):
        return "n/a"
    if v >= 1e12:
        return f"${v / 1e12:.2f}T"
    if v >= 1e9:
        return f"${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"${v / 1e6:.1f}M"
    if v >= 1e3:
        return f"${v / 1e3:.0f}K"
    return f"${v:,.0f}"


def format_price(v: float) -> str:
    if pd.isna(v):
        return "n/a"
    if abs(v) >= 1000:
        return f"${v:,.0f}"
    if abs(v) >= 1:
        return f"${v:,.2f}"
    if abs(v) >= 0.01:
        return f"${v:.4f}"
    return f"${v:.6f}"


def print_table(df: pd.DataFrame) -> None:
    print()
    print(f"{'Rank':<5} {'Coin':<12} {'Name':<20} {'Price':>14} {'MCap':>14} {'24h%':>8}")
    print("-" * 78)
    for i, (_, row) in enumerate(df.iterrows(), 1):
        chg = row.get("price_change_percentage_24h")
        chg_str = f"{chg:+.1f}%" if pd.notna(chg) else "n/a"
        print(
            f"{i:<5} "
            f"{str(row['label']):<12} "
            f"{str(row['name'])[:19]:<20} "
            f"{format_price(row['current_price']):>14} "
            f"{format_mcap(row['market_cap']):>14} "
            f"{chg_str:>8}"
        )
    print()
    print(f"Source: CoinGecko  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")


def plot_mcaps(df: pd.DataFrame) -> None:
    # Highest at top for barh
    plot_df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    bars = ax.barh(plot_df["label"], plot_df["market_cap"], color="#4d4d4d")
    ax.set_xlabel("Market Cap (USD)")
    ax.set_title("Market Cap Comparison (ordered by market cap)")
    ax.grid(True, axis="x", alpha=0.3)

    # Annotate with formatted mcap (offset a bit so labels sit outside small bars)
    max_mcap = plot_df["market_cap"].max()
    offset = max_mcap * 0.01 if pd.notna(max_mcap) else 0
    for bar, val in zip(bars, plot_df["market_cap"]):
        if pd.notna(val):
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                format_mcap(val),
                va="center",
                ha="left",
                fontsize=9,
            )

    # Give a little headroom for the longest label
    if pd.notna(max_mcap):
        ax.set_xlim(0, max_mcap * 1.15)

    fig.tight_layout()
    print("Opening chart...")
    plt.show(block=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Market cap chart for selected coins")
    parser.add_argument("--no-chart", action="store_true", help="Skip the interactive chart")
    args = parser.parse_args()

    df = fetch_markets()
    print_table(df)

    if not args.no_chart:
        plot_mcaps(df)


if __name__ == "__main__":
    main()
