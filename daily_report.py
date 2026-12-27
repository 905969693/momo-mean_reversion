"""Refresh CTA market data and write a daily holdings / trades / PnL report."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cta.mix_book import build_book, slice_pnl_history
from cta.universe import listed_members
from run_fx import portfolio_as_of, refresh_daily

OUT_DIR = ROOT / "output" / "daily"
CHART_PATH = OUT_DIR / "pnl_1y.png"
SUMMARY_PATH = OUT_DIR / "summary.txt"
TRADE_DAYS = 5
PNL_DAYS = 252

BG = "#0F172A"
CARD = "#1E293B"
GRID = "#334155"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
PORT_COLOR = "#34D399"
SPY_COLOR = "#60A5FA"
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
)
FONT_FAMILIES = (
    "Noto Sans CJK SC",
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
)


def _font_prop(size=11, weight="regular"):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return fm.FontProperties(fname=path, size=size, weight=weight)
    available = {font.name for font in fm.fontManager.ttflist}
    for family in FONT_FAMILIES:
        if family in available:
            return fm.FontProperties(family=family, size=size, weight=weight)
    return fm.FontProperties(size=size, weight=weight)


def refresh_members(tickers):
    errors = []
    ends = {}
    for ticker in tickers:
        try:
            ends[ticker] = refresh_daily(ticker)
        except Exception as exc:
            errors.append(f"{ticker}（{exc}）")
    return ends, errors


def _fmt_pct(value, digits=1):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}%}"


def _direction_weight_line(row):
    return (
        f"{row['标的']}（{row['分组']}）{row['方向']} "
        f"品种仓位 {_fmt_pct(row['品种仓位'])}，"
        f"组合权重 {_fmt_pct(row['组合权重'])}，"
        f"{row['来源']}，收盘 {row['收盘']:.4f}"
    )


def _trade_line(row):
    return (
        f"{row['日期']}  {row['标的']}（{row['分组']}）{row['动作']}  "
        f"仓位 {_fmt_pct(row['原仓位'])} → {_fmt_pct(row['新仓位'])}，"
        f"组合权重 {_fmt_pct(row['原组合权重'])} → {_fmt_pct(row['新组合权重'])}，"
        f"{row['原来源']} → {row['新来源']}"
    )


def render_pnl_chart(pnl_view, caption, dest):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=160, facecolor=BG)
    ax.set_facecolor(BG)
    dates = pd.to_datetime(pnl_view["日期"])
    ax.plot(dates, pnl_view["净值"], color=PORT_COLOR, linewidth=1.8, label="组合")
    if pnl_view["SPY"].notna().any():
        ax.plot(dates, pnl_view["SPY"], color=SPY_COLOR, linewidth=1.8, label="SPY")
    ax.set_ylabel("净值", fontproperties=_font_prop(11), color=TEXT)
    ax.set_xlabel("日期", fontproperties=_font_prop(11), color=TEXT)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _pos: f"{v:.2f}"))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(_font_prop(9))
        label.set_color(MUTED)
    legend = ax.legend(
        loc="upper left",
        frameon=False,
        prop=_font_prop(10),
        labelcolor=TEXT,
        title="系列",
    )
    if legend.get_title():
        legend.get_title().set_fontproperties(_font_prop(10))
        legend.get_title().set_color(MUTED)
    ax.set_title("组合盈亏", fontproperties=_font_prop(14, "medium"), color=TEXT, loc="left", pad=12)
    fig.text(0.01, 0.02, caption, fontproperties=_font_prop(9), color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(dest, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return dest


def build_summary(book, quote, refresh_errors, trade_view, pnl_view, span_label="1 年"):
    snapshot = book["snapshot"]
    if snapshot is None or snapshot.empty:
        net = long = short = 0.0
        held = count = 0
        holding_lines = ["（没有持仓记录）"]
    else:
        net = float(snapshot["组合权重"].sum())
        long = float(snapshot["组合权重"].clip(lower=0).sum())
        short = float(snapshot["组合权重"].clip(upper=0).sum())
        held = int((snapshot["方向"] != "空仓").sum())
        count = len(snapshot)
        holding_lines = [_direction_weight_line(row) for _, row in snapshot.iterrows()]

    if trade_view is None or trade_view.empty:
        trade_lines = ["最近 5 个交易日没有调仓。"]
    else:
        trade_lines = [_trade_line(row) for _, row in trade_view.iterrows()]

    if pnl_view is not None and not pnl_view.empty:
        start = pd.Timestamp(pnl_view["日期"].iloc[0]).date().isoformat()
        end = pd.Timestamp(pnl_view["日期"].iloc[-1]).date().isoformat()
        port_total = float(pnl_view["净值"].iloc[-1] - 1.0)
        spy_total = float(pnl_view["SPY"].iloc[-1] - 1.0) if pnl_view["SPY"].notna().any() else None
        spy_note = f" SPY 同期 {_fmt_pct(spy_total)}。" if spy_total is not None and np.isfinite(spy_total) else ""
        caption = (
            f"{span_label}：{start} 至 {end}，{len(pnl_view)} 个交易日，"
            f"组合累计 {_fmt_pct(port_total)}。{spy_note}"
            "切换策略、品种等权、0 bps；SPY 为买入持有。所选区间起点都归一化为 1。"
        )
    else:
        caption = "组合日盈亏还没有形成，无法画图。"

    as_of = quote.get("earliest") or book.get("book_date") or "未知"
    lines = [
        f"CTA 组合日报（持仓对齐到 {book.get('book_date') or '未知'}，数据更新至 {as_of}）",
        f"净敞口 {_fmt_pct(net)}，多头敞口 {_fmt_pct(long)}，空头敞口 {_fmt_pct(short)}，有仓位 {held} / {count}。",
        "",
        "当前持仓：",
        *holding_lines,
        "",
        "最近 5 个交易日的调仓：",
        *trade_lines,
        "",
        caption,
    ]
    if quote.get("missing"):
        lines.append("还没有缓存：" + "、".join(quote["missing"]) + "。")
    if book.get("failed"):
        lines.append("部分标的没有行情：" + "；".join(book["failed"]))
    if refresh_errors:
        lines.append("部分标的没有更新：" + "；".join(refresh_errors))
    if book.get("latest_quote") and book.get("book_date") and book["latest_quote"] != book["book_date"]:
        lines.append(f"部分品种的行情到 {book['latest_quote']}，持仓没有单独往后推。")
    return "\n".join(lines), caption


def main():
    members = listed_members()
    tickers = [ticker for ticker, _group in members]
    ends, refresh_errors = refresh_members(tickers)
    book = build_book(members, sessions=30)
    changes = book["changes"]
    trade_view = pd.DataFrame()
    if changes is not None and not changes.empty:
        unique_days = sorted(pd.to_datetime(changes["日期"]).dt.date.unique())
        keep = set(unique_days[-TRADE_DAYS:]) if unique_days else set()
        # Last 5 trading days of the book, not just days that happened to have trades
        book_end = pd.Timestamp(book["book_date"] or pd.Timestamp.today()).normalize()
        if book.get("exposure") is not None and not book["exposure"].empty:
            session_days = [pd.Timestamp(d).date() for d in book["exposure"]["日期"].tolist()][-TRADE_DAYS:]
        else:
            session_days = list(keep)
        trade_view = changes[pd.to_datetime(changes["日期"]).dt.date.isin(session_days)].copy()

    pnl_returns = book.get("pnl_returns")
    pnl_view = slice_pnl_history(pnl_returns, trading_days=PNL_DAYS) if pnl_returns is not None else pd.DataFrame()
    quote = portfolio_as_of(tickers)
    summary, caption = build_summary(book, quote, refresh_errors, trade_view, pnl_view)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if pnl_view is not None and not pnl_view.empty:
        render_pnl_chart(pnl_view, caption, CHART_PATH)
    SUMMARY_PATH.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if CHART_PATH.is_file():
        print(f"CHART={CHART_PATH}")
    if refresh_errors:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
