#!/usr/bin/env python3
"""Backtest a quantifiable proxy for the Cambricon Crocodile method.

This script does not fetch data. It expects point-in-time price and
fundamental CSV files supplied by the user or a trusted data vendor.
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover - startup guard
    raise SystemExit("Missing dependency: pandas. Run this script with a Python environment that has pandas installed.") from exc


DEFAULT_KEYWORDS = [
    "资源",
    "化工",
    "有色",
    "煤炭",
    "能源",
    "石油",
    "天然气",
    "黄金",
    "白银",
    "稀土",
    "钼",
    "锡",
    "锑",
    "军工",
    "民爆",
    "矿",
    "农产品",
    "chemical",
    "coal",
    "energy",
    "metal",
    "mining",
]


def truthy(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "央企", "国企", "国资", "地方国资", "state", "soe"}


def falsy(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"0", "false", "no", "n", "否", "非st", "normal"}


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_prices(path: Path, price_col: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"code": str})
    required = {"date", "code", price_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"prices missing columns: {sorted(missing)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str)
    df[price_col] = to_number(df[price_col])
    df = df.dropna(subset=["date", "code", price_col])
    return df.sort_values(["date", "code"])


def normalize_fundamentals(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"code": str})
    required = {"date", "code"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"fundamentals missing columns: {sorted(missing)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str)
    for col in ["market_cap_yi", "pb", "net_profit_ttm", "profit_yoy", "main_revenue_pct"]:
        if col in df.columns:
            df[col] = to_number(df[col])
    return df.sort_values(["date", "code"])


def period_rebalance_dates(dates: pd.DatetimeIndex, freq: str, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    filtered = pd.Series(dates[(dates >= start) & (dates <= end)], index=dates[(dates >= start) & (dates <= end)])
    if filtered.empty:
        return []
    period = {"M": "M", "Q": "Q", "A": "Y", "Y": "Y"}[freq]
    return filtered.groupby(filtered.index.to_period(period)).max().dropna().tolist()


def latest_fundamentals(fund: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    view = fund[fund["date"] <= date].copy()
    if view.empty:
        return view
    return view.sort_values(["code", "date"]).groupby("code", as_index=False).tail(1)


def series_until(pivot: pd.DataFrame, code: str, date: pd.Timestamp) -> pd.Series:
    if code not in pivot.columns:
        return pd.Series(dtype=float)
    return pivot.loc[pivot.index <= date, code].dropna()


def industry_match(value: object, keywords: list[str]) -> bool:
    text = str(value or "").lower()
    return any(k.lower() in text for k in keywords)


def is_st_row(row: pd.Series) -> bool:
    if "is_st" in row.index:
        value = row["is_st"]
        if truthy(value):
            return True
        if falsy(value):
            return False
    name = str(row.get("name", "")).upper()
    return name.startswith("ST") or name.startswith("*ST")


def score_row(row: pd.Series, hist: pd.Series, keywords: list[str], args: argparse.Namespace) -> dict[str, object] | None:
    if len(hist) < args.min_history_days:
        return None

    close = float(hist.iloc[-1])
    hist_3y = hist.tail(min(len(hist), 750))
    hist_2y = hist.tail(min(len(hist), 500))
    hist_1y = hist.tail(min(len(hist), 250))
    max_3y = float(hist_3y.max())
    min_3y = float(hist_3y.min())
    max_2y = float(hist_2y.max())
    min_2y = float(hist_2y.min())
    ret_1y = close / float(hist_1y.iloc[0]) - 1 if len(hist_1y) > 30 else 0.0

    if is_st_row(row):
        return None
    if "net_profit_ttm" in row.index and pd.notna(row["net_profit_ttm"]) and row["net_profit_ttm"] <= 0:
        return None
    if "market_cap_yi" in row.index and pd.notna(row["market_cap_yi"]) and row["market_cap_yi"] > args.max_market_cap_yi:
        return None
    state_owned = truthy(row.get("is_state_owned", ""))
    if args.require_state_owned and not state_owned:
        return None
    matched_industry = industry_match(row.get("industry", ""), keywords)
    if args.require_industry_match and not matched_industry:
        return None
    if ret_1y > args.max_one_year_return:
        return None

    score = 0.0
    reasons = []

    if state_owned:
        score += 2
        reasons.append("国资")
    if matched_industry:
        score += 2
        reasons.append("周期资源")

    market_cap = row.get("market_cap_yi")
    if pd.notna(market_cap):
        if market_cap <= 200:
            score += 2
            reasons.append("200亿以下")
        elif market_cap <= 500:
            score += 1
            reasons.append("500亿以下")

    pb = row.get("pb")
    if pd.notna(pb) and pb > 0:
        if pb <= 1.0:
            score += 2
            reasons.append("PB<=1")
        elif pb <= 1.5:
            score += 1
            reasons.append("PB<=1.5")

    profit = row.get("net_profit_ttm")
    if pd.notna(profit) and profit > 0:
        score += 1
        reasons.append("盈利")

    yoy = row.get("profit_yoy")
    if pd.notna(yoy):
        if yoy >= 1.0:
            score += 2
            reasons.append("利润翻倍")
        elif yoy >= 0.3:
            score += 1
            reasons.append("利润改善")

    main_pct = row.get("main_revenue_pct")
    if pd.notna(main_pct) and main_pct >= 0.7:
        score += 1
        reasons.append("主营集中")

    low_vs_high = close / max_3y if max_3y else 1.0
    near_low = close / min_3y if min_3y else 999.0
    range_2y = max_2y / min_2y if min_2y else 999.0
    if near_low <= 1.4:
        score += 2
        reasons.append("接近三年低位")
    if low_vs_high <= 0.6:
        score += 1
        reasons.append("低于三年高点较多")
    if range_2y <= 2.0:
        score += 1
        reasons.append("两年区间未大扩张")
    if ret_1y <= 0.8:
        score += 1
        reasons.append("近一年未明显透支")
    if ret_1y > 1.5:
        score -= 2
        reasons.append("近一年涨幅过大")

    if score < args.min_score:
        return None

    return {
        "code": row["code"],
        "name": row.get("name", ""),
        "score": score,
        "reasons": ",".join(reasons),
        "close": close,
        "market_cap_yi": market_cap,
        "pb": pb,
        "profit_yoy": yoy,
        "one_year_return": ret_1y,
        "three_year_position": low_vs_high,
        "two_year_range": range_2y,
    }


def pick_holdings(fund: pd.DataFrame, pivot: pd.DataFrame, date: pd.Timestamp, keywords: list[str], args: argparse.Namespace) -> pd.DataFrame:
    current_fund = latest_fundamentals(fund, date)
    picks = []
    for _, row in current_fund.iterrows():
        hist = series_until(pivot, row["code"], date)
        scored = score_row(row, hist, keywords, args)
        if scored:
            scored["rebalance_date"] = date
            picks.append(scored)
    if not picks:
        return pd.DataFrame()
    out = pd.DataFrame(picks)
    out = out.sort_values(["score", "market_cap_yi"], ascending=[False, True], na_position="last")
    return out.head(args.holdings).reset_index(drop=True)


def price_at_or_before(pivot: pd.DataFrame, code: str, date: pd.Timestamp) -> float | None:
    if code not in pivot.columns:
        return None
    series = pivot.loc[pivot.index <= date, code].dropna()
    if series.empty:
        return None
    return float(series.iloc[-1])


def max_drawdown(equity: pd.Series) -> float:
    high = equity.cummax()
    dd = equity / high - 1
    return float(dd.min())


def cagr(total_return: float, start: pd.Timestamp, end: pd.Timestamp) -> float:
    years = max((end - start).days / 365.25, 1e-9)
    return (1 + total_return) ** (1 / years) - 1


def run_backtest(prices: pd.DataFrame, fund: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pivot = prices.pivot_table(index="date", columns="code", values=args.price_col, aggfunc="last").sort_index()
    start = pd.to_datetime(args.start) if args.start else pivot.index.min()
    end = pd.to_datetime(args.end) if args.end else pivot.index.max()
    rebalance_dates = period_rebalance_dates(pivot.index, args.rebalance, start, end)
    if len(rebalance_dates) < 2:
        raise ValueError("not enough rebalance dates in the selected period")

    keywords = [k.strip() for k in args.industry_keywords.split(",") if k.strip()] if args.industry_keywords else DEFAULT_KEYWORDS
    equity = 1.0
    equity_rows = [{"date": rebalance_dates[0], "equity": equity}]
    trade_rows = []

    for i in range(len(rebalance_dates) - 1):
        buy_date = rebalance_dates[i]
        sell_date = rebalance_dates[i + 1]
        picks = pick_holdings(fund, pivot, buy_date, keywords, args)
        if picks.empty:
            equity_rows.append({"date": sell_date, "equity": equity})
            continue

        returns = []
        for _, pick in picks.iterrows():
            code = pick["code"]
            buy_price = price_at_or_before(pivot, code, buy_date)
            sell_price = price_at_or_before(pivot, code, sell_date)
            missing_sell = False
            if buy_price is None or buy_price <= 0:
                continue
            if sell_price is None:
                missing_sell = True
                stock_return = -1.0 if args.missing_sell == "zero" else 0.0
            else:
                stock_return = sell_price / buy_price - 1
            returns.append(stock_return)
            trade_rows.append(
                {
                    "buy_date": buy_date.date(),
                    "sell_date": sell_date.date(),
                    "code": code,
                    "name": pick.get("name", ""),
                    "score": pick["score"],
                    "reasons": pick["reasons"],
                    "buy_price": buy_price,
                    "sell_price": sell_price,
                    "return": stock_return,
                    "missing_sell": missing_sell,
                }
            )

        if returns:
            period_return = sum(returns) / len(returns)
            period_return = period_return - args.cost * 2
            equity *= 1 + period_return
        equity_rows.append({"date": sell_date, "equity": equity})

    curve = pd.DataFrame(equity_rows)
    trades = pd.DataFrame(trade_rows)
    total = float(curve["equity"].iloc[-1] - 1)
    summary: dict[str, object] = {
        "start": str(curve["date"].iloc[0].date()),
        "end": str(curve["date"].iloc[-1].date()),
        "periods": len(curve) - 1,
        "holdings": args.holdings,
        "total_return": total,
        "cagr": cagr(total, curve["date"].iloc[0], curve["date"].iloc[-1]),
        "max_drawdown": max_drawdown(curve["equity"]),
        "trade_count": len(trades),
    }
    if args.benchmark_code:
        b0 = price_at_or_before(pivot, args.benchmark_code, curve["date"].iloc[0])
        b1 = price_at_or_before(pivot, args.benchmark_code, curve["date"].iloc[-1])
        if b0 and b1:
            summary["benchmark_code"] = args.benchmark_code
            summary["benchmark_total_return"] = b1 / b0 - 1
    return curve, trades, summary


def write_outputs(curve: pd.DataFrame, trades: pd.DataFrame, summary: dict[str, object], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(outdir / "equity_curve.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(outdir / "trades.csv", index=False, encoding="utf-8-sig")

    def pct(value: object) -> str:
        if isinstance(value, (int, float)):
            return f"{value:.2%}"
        return str(value)

    lines = [
        "# 鳄鱼投资法代理策略回测摘要",
        "",
        "本报告只代表机械代理策略，不代表完整主观方法。",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
    ]
    for key in ["start", "end", "periods", "holdings", "total_return", "cagr", "max_drawdown", "trade_count", "benchmark_code", "benchmark_total_return"]:
        if key in summary:
            lines.append(f"| {key} | {pct(summary[key])} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, type=Path, help="CSV with columns: date, code, close or adjusted close")
    parser.add_argument("--fundamentals", required=True, type=Path, help="CSV with date, code and optional factor columns")
    parser.add_argument("--outdir", required=True, type=Path, help="Output directory")
    parser.add_argument("--price-col", default="close", help="Price column in prices CSV")
    parser.add_argument("--start", help="Backtest start date, e.g. 2015-01-01")
    parser.add_argument("--end", help="Backtest end date")
    parser.add_argument("--rebalance", choices=["M", "Q", "A", "Y"], default="Q", help="Rebalance frequency")
    parser.add_argument("--holdings", type=int, default=3, help="Number of equal-weight holdings")
    parser.add_argument("--cost", type=float, default=0.002, help="One-way transaction cost")
    parser.add_argument("--max-market-cap-yi", type=float, default=500, help="Hard max market cap in 100m CNY")
    parser.add_argument("--min-score", type=float, default=7, help="Minimum score required")
    parser.add_argument("--max-one-year-return", type=float, default=1.5, help="Exclude stocks above this 1y return")
    parser.add_argument("--min-history-days", type=int, default=500, help="Minimum price history before selection")
    parser.add_argument("--require-state-owned", action="store_true", help="Require SOE/state-owned flag")
    parser.add_argument("--require-industry-match", action="store_true", help="Require industry keyword match")
    parser.add_argument("--industry-keywords", help="Comma-separated industry keywords")
    parser.add_argument("--missing-sell", choices=["zero", "flat"], default="zero", help="How to treat missing sell price")
    parser.add_argument("--benchmark-code", help="Benchmark code if present in prices CSV")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    prices = normalize_prices(args.prices, args.price_col)
    fund = normalize_fundamentals(args.fundamentals)
    curve, trades, summary = run_backtest(prices, fund, args)
    write_outputs(curve, trades, summary, args.outdir)
    print(f"wrote outputs to {args.outdir}")
    print(f"total_return={summary['total_return']:.2%}, cagr={summary['cagr']:.2%}, max_drawdown={summary['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
