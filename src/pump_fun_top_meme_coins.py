#!/usr/bin/env python3
"""Top 50 Pump.fun Ecosystem coins by market cap.

Uses CoinGecko's public /coins/markets endpoint with category=pump-fun.
No API key required for light use (demo rate limits apply).

Fartcoin is currently #1.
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
CATEGORY = "pump-fun"


def fetch_top(n: int = 50) -> pd.DataFrame:
    params = {
        "vs_currency": "usd",
        "category": CATEGORY,
        "order": "market_cap_desc",
        "per_page": min(n, 250),
        "page": 1,
        "sparkline": "false",
        "price_change_percentage": "24h",
    }
    print(f"Fetching top {n} from CoinGecko category '{CATEGORY}'...")
    r = requests.get(CG_MARKETS, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    if not data:
        raise SystemExit("No coins returned")

    df = pd.DataFrame(data)
    # Keep only useful columns and add rank
    cols = [
        "id", "symbol", "name", "current_price", "market_cap",
        "market_cap_rank", "total_volume", "price_change_percentage_24h",
        "circulating_supply", "image",
    ]
    df = df[[c for c in cols if c in df.columns]].copy()
    df["rank"] = range(1, len(df) + 1)
    df = df.head(n)
    return df


def format_mcap(v: float) -> str:
    if pd.isna(v):
        return "n/a"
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
    if abs(v) >= 1:
        return f"${v:,.4f}"
    if abs(v) >= 0.01:
        return f"${v:.6f}"
    return f"${v:.8f}"


def print_table(df: pd.DataFrame) -> None:
    print()
    print(f"{'Rank':<5} {'Symbol':<12} {'Name':<28} {'Price':>12} {'MCap':>12} {'24h%':>8} {'Vol 24h':>12}")
    print("-" * 95)
    for _, row in df.iterrows():
        chg = row.get("price_change_percentage_24h")
        chg_str = f"{chg:+.1f}%" if pd.notna(chg) else "n/a"
        print(
            f"{int(row['rank']):<5} "
            f"{str(row['symbol']).upper():<12} "
            f"{str(row['name'])[:27]:<28} "
            f"{format_price(row['current_price']):>12} "
            f"{format_mcap(row['market_cap']):>12} "
            f"{chg_str:>8} "
            f"{format_mcap(row['total_volume']):>12}"
        )
    print()
    print(f"Total coins returned: {len(df)}")
    print(f"Source: CoinGecko category '{CATEGORY}'  |  "
          f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")


def plot_top(df: pd.DataFrame, top_n: int = 20) -> None:
    plot_df = df.head(top_n).iloc[::-1]  # highest at top
    fig, ax = plt.subplots(figsize=(10, 8), dpi=120)
    ax.barh(plot_df["name"], plot_df["market_cap"] / 1e6, color="#4d4d4d")
    ax.set_xlabel("Market Cap (USD millions)")
    ax.set_title(f"Top {top_n} Pump.fun Ecosystem coins by Market Cap")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    print(f"Opening chart for top {top_n}...")
    plt.show(block=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Top Pump.fun coins by market cap")
    parser.add_argument("--n", type=int, default=50, help="Number of coins (default 50)")
    parser.add_argument("--csv", default="", help="Optional CSV output path")
    parser.add_argument("--no-chart", action="store_true", help="Skip the interactive chart")
    args = parser.parse_args()

    df = fetch_top(args.n)
    print_table(df)

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Saved CSV: {args.csv}")

    if not args.no_chart:
        plot_top(df)


if __name__ == "__main__":
    main()
