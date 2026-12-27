"""CTA 组合日报（sizing 后）：方向跟 momo，仓位 L2，再叠相关体制。

用法：
  /workspace/tradingview-like/.venv/bin/python /workspace/cta/daily_report_sized.py

输出：
  /workspace/cta/output/daily/summary_sized.txt
  /workspace/cta/output/daily/snapshot_sized.csv
  /workspace/cta/output/daily/trades_sized.csv
  /workspace/cta/output/daily/pnl_1y_sized_compare_YYYYMMDD.png（三条线）
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cta.corr_regime import load_regime_daily, long_risk_longs, regime_status  # noqa: E402
from cta.mix_book import build_book, slice_pnl_history  # noqa: E402
from cta.universe import listed_members  # noqa: E402
from cta.sized_book import (  # noqa: E402
    N_SLEEVES,
    TICKERS_14,
    build_snapshot,
    build_trades,
    engine_flattened_names,
    ensure_group_labels,
    equal_weight_snapshot_weights,
    leverage_summary,
    load_sized_books,
    pnl_from_weights,
    positions_to_frames,
    run_sizing,
    slice_nav,
)

OUT_DIR = ROOT / "output" / "daily"
SUMMARY_PATH = OUT_DIR / "summary_sized.txt"
SUMMARY_PATH_ALIAS = OUT_DIR / "summary.txt"  # 便于接手旧日报路径
SNAPSHOT_PATH = OUT_DIR / "snapshot_sized.csv"
TRADES_PATH = OUT_DIR / "trades_sized.csv"
COMPARE_PATH = OUT_DIR / "compare_eq_vs_sized.csv"

BG = "#0F172A"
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

TRADE_DAYS = 5
PNL_DAYS = 252


def _font_prop(size=11, weight="regular"):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return fm.FontProperties(fname=path, size=size, weight=weight)
    available = {font.name for font in fm.fontManager.ttflist}
    for family in FONT_FAMILIES:
        if family in available:
            return fm.FontProperties(family=family, size=size, weight=weight)
    return fm.FontProperties(size=size, weight=weight)


def _fmt_pct(value, digits=1):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}%}"


EQ_COLOR = "#FBBF24"


def render_pnl_chart(pnl_view, caption, dest):
    """三条线：组合（等权，未加 sizing）、组合（sizing）、SPY。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if dest.name in {"pnl_1y.png"} or (dest.name.startswith("pnl_1y_2026") and "sized" not in dest.name):
        raise RuntimeError(f"拒绝覆盖旧图 {dest}")
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=160, facecolor=BG)
    ax.set_facecolor(BG)
    dates = pd.to_datetime(pnl_view["日期"])
    if "净值_等权" in pnl_view.columns and pnl_view["净值_等权"].notna().any():
        ax.plot(dates, pnl_view["净值_等权"], color=EQ_COLOR, linewidth=1.8, label="组合（等权，未加 sizing）")
    ax.plot(dates, pnl_view["净值"], color=PORT_COLOR, linewidth=1.8, label="组合（sizing）")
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
    ax.legend(loc="upper left", frameon=False, prop=_font_prop(10), labelcolor=TEXT)
    ax.set_title(
        "组合盈亏：等权（未加 sizing） vs sizing，均叠相关体制",
        fontproperties=_font_prop(14, "medium"),
        color=TEXT,
        loc="left",
        pad=12,
    )
    fig.text(0.01, 0.02, caption, fontproperties=_font_prop(9), color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(dest, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return dest


def equal_weight_1y(trading_days=PNL_DAYS):
    """原来日报的等权组合：build_book 同一口径（品种等权、切换策略、0 bps、已叠相关体制）。
    只读缓存，不刷新行情。"""
    book = build_book(listed_members(), sessions=30)
    view = slice_pnl_history(book["pnl_returns"], trading_days=trading_days)
    return book, view


def pick_book_date(books, tickers):
    ends = {t: pd.Timestamp(books[t]["index"][-1]) for t in tickers}
    spy_end = ends.get("SPY")
    lagging = {
        t: d.date().isoformat()
        for t, d in ends.items()
        if spy_end is not None and d < spy_end
    }
    return spy_end, ends, lagging


def main():
    groups = ensure_group_labels()
    print(f"加载 {len(TICKERS_14)} 品种行情与 momo 方向…", flush=True)
    books = load_sized_books(TICKERS_14)
    book_date, ends, lagging = pick_book_date(books, TICKERS_14)
    print(f"持仓对齐日 {book_date.date()}；落后: {lagging or '无'}", flush=True)

    print("加载 CTA 相关体制（固定 LONG_RISK，内置于 sizing 引擎）…", flush=True)
    regime_daily = load_regime_daily(refresh_tail=False)

    print(f"跑 L2 sizing（net_scale=None、引擎内置相关体制，袖子 E/{N_SLEEVES}）…", flush=True)
    books, sim = run_sizing(
        books=books,
        tickers=TICKERS_14,
        regime_daily=regime_daily,
        use_corr_regime=True,
    )
    frames = positions_to_frames(sim, books, TICKERS_14)
    gated_w = frames["weights"]
    gated_s = frames["report_source"]

    day = pd.Timestamp(book_date)
    snap = build_snapshot(frames, gated_w, gated_s, day, groups)
    for t, g in groups:
        if t in set(snap["标的"]):
            continue
        last = ends[t]
        sub = build_snapshot(frames, gated_w, gated_s, last, [(t, g)])
        if sub.empty:
            continue
        sub = sub.copy()
        sub["收盘日"] = last.date().isoformat()
        snap = pd.concat([snap, sub], ignore_index=True)

    flat_names = engine_flattened_names(frames, day)
    ungated_longs = long_risk_longs(gated_w, day)
    status = regime_status(regime_daily)

    trades = build_trades(gated_w, gated_s, frames, groups, last_n_sessions=TRADE_DAYS)

    returns = pnl_from_weights(gated_w, books, TICKERS_14, cost_bps=0.0)
    returns_5bps = pnl_from_weights(gated_w, books, TICKERS_14, cost_bps=5.0)
    spy_close = books["SPY"]["daily"]["Close"].astype(float)
    spy_close.index = pd.to_datetime(spy_close.index)
    pnl_view = slice_nav(returns, spy_close, trading_days=PNL_DAYS)
    pnl_view_5bps = slice_nav(returns_5bps, spy_close, trading_days=PNL_DAYS)

    print("计算原来日报的等权组合（未加 sizing）近 1 年净值…", flush=True)
    ew_book, ew_view = equal_weight_1y(PNL_DAYS)
    if pnl_view is not None and not pnl_view.empty and ew_view is not None and not ew_view.empty:
        ew_nav = pd.Series(
            ew_view["净值"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(ew_view["日期"]),
        )
        pnl_view = pnl_view.copy()
        pnl_view["净值_等权"] = ew_nav.reindex(pd.DatetimeIndex(pnl_view["日期"])).to_numpy()

    eq_w = equal_weight_snapshot_weights(books, day, TICKERS_14, sleeves=N_SLEEVES)

    compare_rows = []
    for _, row in snap.iterrows():
        t = row["标的"]
        compare_rows.append(
            {
                "标的": t,
                "momo方向": row["momo方向"],
                "sizing后方向": row["方向"],
                "sizing单位": row["单位"],
                "sizing权重": row["组合权重"],
                "等权权重": eq_w.get(t, np.nan),
                "来源": row["来源"],
            }
        )
    compare = pd.DataFrame(compare_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap.to_csv(SNAPSHOT_PATH, index=False)
    trades.to_csv(TRADES_PATH, index=False)
    compare.to_csv(COMPARE_PATH, index=False)

    lev = leverage_summary(snap)
    net = lev["net"]
    long = lev["long"]
    short = lev["short"]
    gross = lev["gross"]
    held = 0 if snap.empty else int((snap["方向"] != "flat").sum())

    holding_lines = []
    for _, row in snap.iterrows():
        extra = ""
        if "收盘日" in snap.columns and pd.notna(row.get("收盘日")):
            extra = f"，行情日 {row['收盘日']}"
        holding_lines.append(
            f"{row['标的']}（{row['分组']}）{row['方向']} "
            f"{int(row['单位'])} 单位，组合权重 {_fmt_pct(row['组合权重'])}，"
            f"{row['来源']}，收盘 {row['收盘']:.4f}{extra}"
        )

    if trades is None or trades.empty:
        trade_lines = [f"最近 {TRADE_DAYS} 个美股交易日没有调仓。"]
    else:
        trade_lines = []
        for _, row in trades.iterrows():
            trade_lines.append(
                f"{row['日期']}  {row['标的']}（{row['分组']}）{row['动作']}  "
                f"{row['原方向']} {_fmt_pct(row['原权重'])} → "
                f"{row['新方向']} {_fmt_pct(row['新权重'])}"
                f"（{int(row.get('原单位', 0))}→{int(row['新单位'])} 单位），"
                f"{row['原来源'] or '—'} → {row['新来源'] or '—'}"
            )

    chart_path = None
    start = end = None
    port_total = port_total_5bps = spy_total = eq_total = None
    ew_span = None
    if pnl_view is not None and not pnl_view.empty:
        start = pd.Timestamp(pnl_view["日期"].iloc[0]).date().isoformat()
        end = pd.Timestamp(pnl_view["日期"].iloc[-1]).date().isoformat()
        port_total = float(pnl_view["净值"].iloc[-1] - 1.0)
        if pnl_view_5bps is not None and not pnl_view_5bps.empty:
            port_total_5bps = float(pnl_view_5bps["净值"].iloc[-1] - 1.0)
        spy_total = (
            float(pnl_view["SPY"].iloc[-1] - 1.0)
            if pnl_view["SPY"].notna().any()
            else None
        )
        if "净值_等权" in pnl_view.columns and pnl_view["净值_等权"].notna().any():
            eq_total = float(pnl_view["净值_等权"].dropna().iloc[-1] - 1.0)
        if ew_view is not None and not ew_view.empty:
            ew_span = (
                pd.Timestamp(ew_view["日期"].iloc[0]).date().isoformat(),
                pd.Timestamp(ew_view["日期"].iloc[-1]).date().isoformat(),
                len(ew_view),
                float(ew_view["净值"].iloc[-1] - 1.0),
            )
        cost_note = f"（扣 5 bps 约 {_fmt_pct(port_total_5bps)}）" if port_total_5bps is not None else ""
        caption = (
            f"近 1 年：{start} 至 {end}，{len(pnl_view)} 个交易日，"
            f"组合（等权，未加 sizing）累计 {_fmt_pct(eq_total)}，"
            f"组合（sizing）累计 {_fmt_pct(port_total)}{cost_note}，"
            f"SPY 同期 {_fmt_pct(spy_total)}。"
            "等权：品种等权、切换策略、0 bps、已叠相关体制；"
            f"sizing：{len(TICKERS_14)} 品种、袖子 E/{N_SLEEVES}、L2（1%/N、0.5N 加仓最多 4、2N 止损）、"
            "引擎内置相关体制、net_scale=None。三条线在区间起点都归一为 1。"
        )
        stem = f"pnl_1y_sized_compare_{end.replace('-', '')}"
        chart_path = OUT_DIR / f"{stem}.png"
        csv_path = OUT_DIR / f"{stem}.csv"
        # 同名旧图内容不同时不覆盖，改写带后缀的新文件
        if csv_path.exists():
            try:
                old_view = pd.read_csv(csv_path)
                same = len(old_view) == len(pnl_view) and all(
                    c in old_view.columns
                    and np.allclose(old_view[c].to_numpy(dtype=float), pnl_view[c].to_numpy(dtype=float), equal_nan=True)
                    for c in ("净值", "SPY", "净值_等权")
                    if c in pnl_view.columns
                )
            except Exception:
                same = False
            if not same:
                k = 1
                while (OUT_DIR / f"{stem}_r{k}.png").exists() or (OUT_DIR / f"{stem}_r{k}.csv").exists():
                    k += 1
                chart_path = OUT_DIR / f"{stem}_r{k}.png"
                csv_path = OUT_DIR / f"{stem}_r{k}.csv"
        render_pnl_chart(pnl_view, caption, chart_path)
        pnl_view.to_csv(csv_path, index=False)
    else:
        caption = "组合日盈亏还没有形成，无法画图。"

    risk_off = bool(status.get("signal_cash"))
    regime_line = (
        f"相关体制（引擎内置）：signal_end={status.get('signal_end')}，"
        f"当日 risk off={'是' if risk_off else '否'}，"
        f"Z={status.get('z')}，SPY<SMA30={status.get('below_ma30')}。"
    )
    if flat_names:
        regime_line += f" 本层清空/拦截多头：{'、'.join(flat_names)}。"
    elif ungated_longs:
        regime_line += (
            " long-risk 多头未被清（非 risk off 或未触发）："
            + "、".join(ungated_longs)
            + "。"
        )
    else:
        regime_line += " 没有 long-risk 多头被清空。"

    dir_diffs = []
    for _, row in snap.iterrows():
        if row["momo方向"] != row["方向"] and row["来源"] != "corr regime":
            dir_diffs.append(
                f"{row['标的']} momo={row['momo方向']} → sizing={row['方向']}"
                f"（{row['来源']}，{'flat' if str(row['动作']) == '空仓' else row['动作']}）"
            )

    lines = [
        f"CTA 组合日报 · sizing（持仓对齐到 {day.date().isoformat()}，袖子 E/{N_SLEEVES}）",
        f"净敞口 {_fmt_pct(net)}（|净|/E={lev['abs_net']:.2f}x），总敞口 {_fmt_pct(gross)}（Gross/E={gross:.2f}x），"
        f"多头 {_fmt_pct(long)}，空头 {_fmt_pct(short)}，有仓 {held} / {len(snap)}。",
    ]
    if lev["alert_text"]:
        lines.append(lev["alert_text"])
    lines.extend(
        [
            regime_line,
            "",
            "当前持仓（sizing 后）：",
            *holding_lines,
            "",
            f"最近 {TRADE_DAYS} 个美股交易日的调仓：",
            *trade_lines,
            "",
            caption,
        ]
    )
    if lagging:
        lines.append(
            "外汇/落后品种用各自最新收盘，未把缺失日当成新信号："
            + "、".join(f"{k}→{v}" for k, v in lagging.items())
        )
    if dir_diffs:
        lines.append(
            "sizing 后与 momo 方向不同（常见于止损后同向锁）："
            + "；".join(dir_diffs)
        )
    lines.append(
        "对照：等权日报按品种 ±1/有信号数；本报告为 L2 单位仓位（引擎内置相关体制、net_scale=None）。"
    )

    summary = "\n".join(lines) + "\n"
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    SUMMARY_PATH_ALIAS.write_text(summary, encoding="utf-8")
    print(summary)
    if chart_path:
        print(f"CHART={chart_path}")
    print(f"SNAPSHOT={SNAPSHOT_PATH}")
    print(f"TRADES={TRADES_PATH}")
    print(f"COMPARE={COMPARE_PATH}")
    print(
        "META",
        {
            "book_date": day.date().isoformat(),
            "net": net,
            "gross": gross,
            "abs_net": lev["abs_net"],
            "gross_alert": lev["gross_alert"],
            "net_alert": lev["net_alert"],
            "long": long,
            "short": short,
            "held": held,
            "risk_off": risk_off,
            "flattened": flat_names,
            "pnl_start": start,
            "pnl_end": end,
            "port_total": port_total,
            "port_total_5bps": port_total_5bps,
            "eq_total": eq_total,
            "ew_span": ew_span,
            "spy_total": spy_total,
            "lagging": lagging,
            "equity_end": float(sim["equity"]["equity"].iloc[-1]),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
