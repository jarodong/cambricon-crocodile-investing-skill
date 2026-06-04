#!/usr/bin/env python3
"""Run a Wind-backed proxy test for the Cambricon Crocodile method.

The full method contains subjective industrial research. This script only tests
an executable proxy: SOE-controlled A-share resource/cyclical companies with
small market cap, low PB, positive profit, limited one-year appreciation, and
low-ish price position.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


WIND_SKILL_DIR = Path.home() / ".agents/skills/wind-mcp-skill"
BACKTEST_EVAL = Path.home() / ".agents/skills/backtest-expert/scripts/evaluate_backtest.py"
BASE_QUERY = (
    "截至{date_cn}筛选A股化工能源有色煤炭钢铁矿业民爆行业中国资控股"
    "总市值小于500亿元市净率小于1.5净利润为正非ST近一年涨幅小于80股票"
)
TARGET_INDUSTRY_KEYWORDS = [
    "能源",
    "石油",
    "天然气",
    "煤炭",
    "燃料",
    "化工",
    "化肥",
    "农用化工",
    "基础化工",
    "特种化工",
    "化纤",
    "金属",
    "非金属",
    "采矿",
    "矿业",
    "钢铁",
    "铝",
    "黄金",
    "电力",
    "新能源发电",
    "民爆",
]


@dataclass
class KlinePoint:
    date: str
    close: float
    turnover: float | None


def ymd_to_cn(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}年{int(yyyymmdd[4:6])}月{int(yyyymmdd[6:])}日"


def ymd_to_dt(yyyymmdd: str) -> datetime:
    return datetime.strptime(yyyymmdd, "%Y%m%d")


def dt_to_ymd(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")


def three_years_before(yyyymmdd: str) -> str:
    return dt_to_ymd(ymd_to_dt(yyyymmdd) - timedelta(days=365 * 3 + 10))


def clean_number(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).replace(",", "").strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def call_wind(server_type: str, tool_name: str, params: dict[str, Any], timeout: int = 45) -> dict[str, Any]:
    cmd = ["node", "scripts/cli.mjs", "call", server_type, tool_name, json.dumps(params, ensure_ascii=False)]
    proc = subprocess.run(
        cmd,
        cwd=WIND_SKILL_DIR,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout.strip() or proc.stderr.strip())
    outer = json.loads(proc.stdout)
    text = outer["content"][0]["text"]
    inner = json.loads(text)
    if inner.get("error"):
        raise RuntimeError(json.dumps(inner["error"], ensure_ascii=False))
    return inner["data"]


def parse_table(data: dict[str, Any]) -> list[dict[str, Any]]:
    blocks = data.get("data", [])
    if not blocks:
        return []
    block = blocks[0]
    columns = [c["name"] for c in block.get("columns", [])]
    rows = []
    for raw in block.get("rows", []):
        rows.append({columns[i]: raw[i] if i < len(raw) else None for i in range(len(columns))})
    return rows


def value_by_name(row: dict[str, Any], contains: list[str], excludes: list[str] | None = None) -> Any:
    excludes = excludes or []
    for key, value in row.items():
        if all(s in key for s in contains) and not any(s in key for s in excludes):
            return value
    return None


def normalize_stock_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": value_by_name(row, ["Wind代码"]) or value_by_name(row, ["代码"]),
        "name": value_by_name(row, ["证券简称"]) or value_by_name(row, ["简称"]),
        "market_cap_yi": clean_number(value_by_name(row, ["总市值"])),
        "pb": clean_number(value_by_name(row, ["市净率"])),
        "net_profit": clean_number(value_by_name(row, ["净利润"])),
        "one_year_return_pct": clean_number(value_by_name(row, ["近一年涨跌幅"])),
        "controller": value_by_name(row, ["控制人类型"])
        or value_by_name(row, ["公司属性"])
        or value_by_name(row, ["实际控制人属性"]),
        "industry": value_by_name(row, ["WIND行业"])
        or value_by_name(row, ["所属WIND行业明细"])
        or value_by_name(row, ["行业"]),
    }


def base_score(row: dict[str, Any]) -> float:
    score = 0.0
    if row.get("controller"):
        score += 2.0
    if industry_allowed(row.get("industry")):
        score += 2.0

    cap = row.get("market_cap_yi")
    if cap is not None:
        if cap <= 50:
            score += 2.0
        elif cap <= 100:
            score += 1.5
        elif cap <= 200:
            score += 1.0
        elif cap <= 500:
            score += 0.5

    pb = row.get("pb")
    if pb is not None and pb > 0:
        if pb <= 0.7:
            score += 2.0
        elif pb <= 1.0:
            score += 1.5
        elif pb <= 1.5:
            score += 1.0

    profit = row.get("net_profit")
    if profit is not None and profit > 0:
        score += 1.0

    ret = row.get("one_year_return_pct")
    if ret is not None:
        if ret <= -20:
            score += 2.0
        elif ret <= 0:
            score += 1.5
        elif ret <= 30:
            score += 1.0
        elif ret <= 80:
            score += 0.5
    return score


def industry_allowed(industry: Any) -> bool:
    text = str(industry or "")
    return any(keyword in text for keyword in TARGET_INDUSTRY_KEYWORDS)


def parse_kline(data: dict[str, Any]) -> list[KlinePoint]:
    columns = data.get("columns", [])
    rows = data.get("rows", [])
    names = [c["name"] for c in columns]
    idx_date = names.index("_DATE") if "_DATE" in names else names.index("TIME")
    idx_close = names.index("MATCH")
    idx_turnover = names.index("TURNOVER") if "TURNOVER" in names else None
    points: list[KlinePoint] = []
    for row in rows:
        date_raw = str(row[idx_date])
        date = date_raw[:10].replace("-", "") if "-" in date_raw else date_raw[:8]
        close = clean_number(row[idx_close])
        turnover = clean_number(row[idx_turnover]) if idx_turnover is not None else None
        if close is not None:
            points.append(KlinePoint(date=date, close=close, turnover=turnover))
    return sorted(points, key=lambda x: x.date)


def get_kline(code: str, begin_date: str, end_date: str) -> list[KlinePoint]:
    data = call_wind(
        "stock_data",
        "get_stock_kline",
        {
            "windcode": code,
            "begin_date": begin_date,
            "end_date": end_date,
            "period": "10",
            "aftime": "0",
            "issusp": "1",
        },
        timeout=45,
    )
    return parse_kline(data)


def point_at_or_before(points: list[KlinePoint], date: str) -> KlinePoint | None:
    out = None
    for point in points:
        if point.date <= date:
            out = point
        else:
            break
    return out


def price_features(points: list[KlinePoint], asof: str) -> dict[str, Any]:
    history = [p for p in points if p.date <= asof]
    if not history:
        return {}
    latest = history[-1]
    closes = [p.close for p in history]
    high = max(closes)
    low = min(closes)
    position = (latest.close - low) / (high - low) if high > low else 1.0
    close_to_high = latest.close / high if high else None
    close_to_low = latest.close / low if low else None
    turnovers = [p.turnover for p in history[-60:] if p.turnover is not None]
    avg_turnover_yi = statistics.mean(turnovers) / 100000000 if turnovers else None
    one_year_start = point_at_or_before(points, dt_to_ymd(ymd_to_dt(asof) - timedelta(days=365)))
    one_year_return_pct = None
    if one_year_start is not None and one_year_start.close > 0:
        one_year_return_pct = (latest.close / one_year_start.close - 1) * 100
    return {
        "trade_date": latest.date,
        "close": latest.close,
        "three_year_high": high,
        "three_year_low": low,
        "three_year_position_pct": position * 100,
        "close_to_three_year_high": close_to_high,
        "close_to_three_year_low": close_to_low,
        "one_year_return_from_price_pct": one_year_return_pct,
        "avg_turnover_60d_yi": avg_turnover_yi,
    }


def position_score(features: dict[str, Any]) -> float:
    score = 0.0
    pos = features.get("three_year_position_pct")
    if pos is not None:
        if pos <= 25:
            score += 2.0
        elif pos <= 45:
            score += 1.5
        elif pos <= 60:
            score += 1.0
    close_to_high = features.get("close_to_three_year_high")
    if close_to_high is not None:
        if close_to_high <= 0.55:
            score += 1.0
        elif close_to_high <= 0.70:
            score += 0.5
    turnover = features.get("avg_turnover_60d_yi")
    if turnover is not None:
        if turnover >= 0.3:
            score += 1.0
        elif turnover >= 0.1:
            score += 0.5
        else:
            score -= 1.0
    return score


def search_candidates(asof: str) -> list[dict[str, Any]]:
    query = BASE_QUERY.format(date_cn=ymd_to_cn(asof))
    data = call_wind("stock_data", "search_stocks", {"question": re.sub(r"\s+", "", query)}, timeout=60)
    rows = [normalize_stock_row(row) for row in parse_table(data)]
    rows = [row for row in rows if row.get("code") and industry_allowed(row.get("industry"))]
    for row in rows:
        row["asof"] = asof
        row["base_score"] = base_score(row)
    return rows


def enrich_rows_with_price(rows: list[dict[str, Any]], asof: str, end_date: str, workers: int) -> list[dict[str, Any]]:
    def task(row: dict[str, Any]) -> dict[str, Any]:
        begin = three_years_before(asof)
        try:
            points = get_kline(row["code"], begin, end_date)
            features = price_features(points, asof)
            row.update(features)
            if row.get("one_year_return_pct") is None and features.get("one_year_return_from_price_pct") is not None:
                row["one_year_return_pct"] = features["one_year_return_from_price_pct"]
            row["final_score"] = row["base_score"] + position_score(features)
            return row
        except Exception as exc:  # keep the row and mark the limitation
            row["price_error"] = str(exc)[:300]
            row["final_score"] = row["base_score"]
            return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, dict(row)) for row in rows]
        return [future.result() for future in as_completed(futures)]


def rebalance_dates(start: str, end: str, freq: str) -> list[str]:
    start_dt = ymd_to_dt(start)
    end_dt = ymd_to_dt(end)
    if freq == "A":
        points = [(12, 31)]
    else:
        points = [(3, 31), (6, 30), (9, 30), (12, 31)]
    dates = []
    for year in range(start_dt.year, end_dt.year + 1):
        for month, day in points:
            dt = datetime(year, month, day)
            if start_dt <= dt <= end_dt:
                dates.append(dt_to_ymd(dt))
    if not dates or dates[0] != start:
        dates = [start] + [d for d in dates if d > start]
    if dates[-1] != end:
        dates.append(end)
    return dates


def pick_for_rebalance(asof: str, sell_date: str, preselect: int, holdings: int, workers: int) -> list[dict[str, Any]]:
    rows = search_candidates(asof)
    rows = sorted(rows, key=lambda r: (-r["base_score"], r.get("pb") or 999, r.get("market_cap_yi") or 999999))
    enriched = enrich_rows_with_price(rows[:preselect], asof, sell_date, workers)
    enriched = sorted(
        enriched,
        key=lambda r: (
            -(r.get("final_score") or 0),
            r.get("three_year_position_pct") if r.get("three_year_position_pct") is not None else 999,
            r.get("pb") or 999,
            r.get("market_cap_yi") or 999999,
        ),
    )
    return enriched[:holdings]


def max_drawdown(equity_rows: list[dict[str, Any]]) -> float:
    high = -math.inf
    worst = 0.0
    for row in equity_rows:
        value = row["equity"]
        high = max(high, value)
        if high > 0:
            worst = min(worst, value / high - 1)
    return worst


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt_pct(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return str(value)


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render_candidate_md(rows: list[dict[str, Any]], asof: str, top_n: int) -> str:
    lines = [
        "# 寒武纪鳄鱼投资法候选池",
        "",
        f"口径日期：{asof}",
        "",
        "本表是量化代理筛选结果，不构成投资建议；进入跟踪池前仍需补产业证据链。",
        "",
        "| 排名 | 代码 | 名称 | 得分 | 市值(亿元) | PB | 净利润 | 近一年涨跌幅 | 三年位置 | 行业 | 初步理由 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for i, row in enumerate(rows[:top_n], 1):
        reasons = []
        if row.get("controller"):
            reasons.append("国资")
        if row.get("market_cap_yi") is not None and row["market_cap_yi"] <= 200:
            reasons.append("小市值")
        if row.get("pb") is not None and row["pb"] <= 1.0:
            reasons.append("低PB")
        if row.get("one_year_return_pct") is not None and row["one_year_return_pct"] <= 0:
            reasons.append("近一年未涨")
        if row.get("three_year_position_pct") is not None and row["three_year_position_pct"] <= 45:
            reasons.append("三年相对低位")
        lines.append(
            "| {rank} | {code} | {name} | {score} | {cap} | {pb} | {profit} | {ret} | {pos} | {industry} | {reasons} |".format(
                rank=i,
                code=row.get("code", ""),
                name=row.get("name", ""),
                score=fmt_num(row.get("final_score"), 1),
                cap=fmt_num(row.get("market_cap_yi"), 1),
                pb=fmt_num(row.get("pb"), 2),
                profit=fmt_num(row.get("net_profit"), 2),
                ret=(fmt_num(row.get("one_year_return_pct"), 1) + "%") if row.get("one_year_return_pct") is not None else "",
                pos=fmt_num(row.get("three_year_position_pct"), 1) + "%",
                industry=str(row.get("industry", "")).split("--")[-1],
                reasons="、".join(reasons),
            )
        )
    lines.append("")
    lines.append("> 数据来源于万得 Wind 金融数据服务。")
    return "\n".join(lines)


def run_backtest(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    dates = rebalance_dates(args.start, args.end, args.freq)
    equity = 1.0
    equity_rows = [{"date": dates[0], "equity": equity}]
    trade_rows: list[dict[str, Any]] = []
    period_rows: list[dict[str, Any]] = []

    for i in range(len(dates) - 1):
        buy_date = dates[i]
        sell_date = dates[i + 1]
        picks = pick_for_rebalance(buy_date, sell_date, args.preselect, args.holdings, args.workers)
        returns = []
        for pick in picks:
            begin = three_years_before(buy_date)
            try:
                points = get_kline(pick["code"], begin, sell_date)
            except Exception as exc:
                trade_rows.append(
                    {
                        "buy_date": buy_date,
                        "sell_date": sell_date,
                        "code": pick.get("code"),
                        "name": pick.get("name"),
                        "final_score": pick.get("final_score"),
                        "market_cap_yi": pick.get("market_cap_yi"),
                        "pb": pick.get("pb"),
                        "one_year_return_pct": pick.get("one_year_return_pct"),
                        "three_year_position_pct": pick.get("three_year_position_pct"),
                        "industry": pick.get("industry"),
                        "skipped": True,
                        "skip_reason": str(exc)[:300],
                    }
                )
                continue
            buy_point = point_at_or_before(points, buy_date)
            sell_point = point_at_or_before(points, sell_date)
            if buy_point is None or sell_point is None or buy_point.close <= 0:
                trade_rows.append(
                    {
                        "buy_date": buy_date,
                        "sell_date": sell_date,
                        "code": pick.get("code"),
                        "name": pick.get("name"),
                        "final_score": pick.get("final_score"),
                        "market_cap_yi": pick.get("market_cap_yi"),
                        "pb": pick.get("pb"),
                        "one_year_return_pct": pick.get("one_year_return_pct"),
                        "three_year_position_pct": pick.get("three_year_position_pct"),
                        "industry": pick.get("industry"),
                        "skipped": True,
                        "skip_reason": "missing buy/sell price",
                    }
                )
                continue
            gross_return = sell_point.close / buy_point.close - 1
            net_return = gross_return - args.cost * 2
            returns.append(net_return)
            trade_rows.append(
                {
                    "buy_date": buy_date,
                    "actual_buy_date": buy_point.date,
                    "sell_date": sell_date,
                    "actual_sell_date": sell_point.date,
                    "code": pick.get("code"),
                    "name": pick.get("name"),
                    "final_score": pick.get("final_score"),
                    "market_cap_yi": pick.get("market_cap_yi"),
                    "pb": pick.get("pb"),
                    "one_year_return_pct": pick.get("one_year_return_pct"),
                    "three_year_position_pct": pick.get("three_year_position_pct"),
                    "industry": pick.get("industry"),
                    "buy_close": buy_point.close,
                    "sell_close": sell_point.close,
                    "gross_return": gross_return,
                    "net_return": net_return,
                }
            )
        period_return = sum(returns) / len(returns) if returns else 0.0
        equity *= 1 + period_return
        period_rows.append(
            {
                "buy_date": buy_date,
                "sell_date": sell_date,
                "holding_count": len(returns),
                "period_return": period_return,
                "equity": equity,
            }
        )
        equity_rows.append({"date": sell_date, "equity": equity})

    total_return = equity - 1
    years = max((ymd_to_dt(dates[-1]) - ymd_to_dt(dates[0])).days / 365.25, 1e-9)
    executed_rows = [row for row in trade_rows if "net_return" in row]
    skipped_rows = [row for row in trade_rows if row.get("skipped")]
    wins = [row["net_return"] for row in executed_rows if row["net_return"] > 0]
    losses = [-row["net_return"] for row in executed_rows if row["net_return"] < 0]
    summary = {
        "start": dates[0],
        "end": dates[-1],
        "periods": len(period_rows),
        "rebalance_frequency": args.freq,
        "holdings": args.holdings,
        "trade_count": len(executed_rows),
        "skipped_trade_count": len(skipped_rows),
        "total_return": total_return,
        "cagr": (1 + total_return) ** (1 / years) - 1,
        "max_drawdown": max_drawdown(equity_rows),
        "win_rate": len(wins) / len(executed_rows) if executed_rows else 0,
        "avg_win": statistics.mean(wins) if wins else 0,
        "avg_loss": statistics.mean(losses) if losses else 0,
        "cost_one_way": args.cost,
        "proxy_limits": [
            "只回测代理策略，不代表完整主观方法。",
            "历史筛选依赖 Wind 自然语言筛选结果，不能完全审计每个字段的点时可得性。",
            "未纳入产品价格、供需拐点、主营收入占比等人工研究变量。",
        ],
    }
    return equity_rows, trade_rows, summary


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        "# 寒武纪鳄鱼投资法代理回测摘要",
        "",
        "本报告只代表机械代理策略，不代表完整主观方法。",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 回测起点 | {summary['start']} |",
        f"| 回测终点 | {summary['end']} |",
        f"| 调仓期数 | {summary['periods']} |",
        f"| 单期持仓数 | {summary['holdings']} |",
        f"| 交易笔数 | {summary['trade_count']} |",
        f"| 取价失败跳过 | {summary.get('skipped_trade_count', 0)} |",
        f"| 总收益 | {fmt_pct(summary['total_return'])} |",
        f"| 年化收益 | {fmt_pct(summary['cagr'])} |",
        f"| 最大回撤 | {fmt_pct(summary['max_drawdown'])} |",
        f"| 单票胜率 | {fmt_pct(summary['win_rate'])} |",
        f"| 平均盈利单票 | {fmt_pct(summary['avg_win'])} |",
        f"| 平均亏损单票 | {fmt_pct(summary['avg_loss'])} |",
        "",
        "## 口径限制",
        "",
    ]
    for item in summary["proxy_limits"]:
        lines.append(f"- {item}")
    lines.extend(["", "> 数据来源于万得 Wind 金融数据服务。"])
    return "\n".join(lines)


def run_evaluation(summary: dict[str, Any], outdir: Path) -> None:
    if not BACKTEST_EVAL.exists() or summary["trade_count"] <= 0:
        return
    cmd = [
        "python3",
        str(BACKTEST_EVAL),
        "--total-trades",
        str(summary["trade_count"]),
        "--win-rate",
        f"{summary['win_rate'] * 100:.4f}",
        "--avg-win-pct",
        f"{summary['avg_win'] * 100:.4f}",
        "--avg-loss-pct",
        f"{summary['avg_loss'] * 100:.4f}",
        "--max-drawdown-pct",
        f"{abs(summary['max_drawdown']) * 100:.4f}",
        "--years-tested",
        str(max(1, round((ymd_to_dt(summary["end"]) - ymd_to_dt(summary["start"])).days / 365.25))),
        "--num-parameters",
        "7",
        "--slippage-tested",
        "--output-dir",
        str(outdir / "backtest_quality_check"),
    ]
    subprocess.run(cmd, text=True, check=False, capture_output=True)


def main() -> int:
    today = datetime.now().strftime("%Y%m%d")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("04_成果文件/寒武纪鳄鱼投资法_Wind回测"))
    parser.add_argument("--start", default="20211231")
    parser.add_argument("--end", default=today)
    parser.add_argument("--latest-date", default=today)
    parser.add_argument("--holdings", type=int, default=3)
    parser.add_argument("--preselect", type=int, default=12)
    parser.add_argument("--candidate-top", type=int, default=20)
    parser.add_argument("--cost", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freq", choices=["Q", "A"], default="Q")
    parser.add_argument("--skip-latest", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.skip_latest:
        latest_rows = search_candidates(args.latest_date)
        latest_rows = sorted(latest_rows, key=lambda r: (-r["base_score"], r.get("pb") or 999, r.get("market_cap_yi") or 999999))
        latest_enriched = enrich_rows_with_price(latest_rows, args.latest_date, args.latest_date, args.workers)
        latest_enriched = sorted(
            latest_enriched,
            key=lambda r: (
                -(r.get("final_score") or 0),
                r.get("three_year_position_pct") if r.get("three_year_position_pct") is not None else 999,
                r.get("pb") or 999,
                r.get("market_cap_yi") or 999999,
            ),
        )
        write_csv(args.outdir / "candidate_pool_latest.csv", latest_enriched)
        (args.outdir / "candidate_pool_latest.md").write_text(
            render_candidate_md(latest_enriched, args.latest_date, args.candidate_top),
            encoding="utf-8",
        )

    summary = None
    if not args.skip_backtest:
        equity_rows, trade_rows, summary = run_backtest(args)
        write_csv(args.outdir / "backtest_equity.csv", equity_rows)
        write_csv(args.outdir / "backtest_trades.csv", trade_rows)
        (args.outdir / "backtest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.outdir / "backtest_summary.md").write_text(render_summary_md(summary), encoding="utf-8")
        run_evaluation(summary, args.outdir)

    print(json.dumps({"outdir": str(args.outdir), "summary": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
