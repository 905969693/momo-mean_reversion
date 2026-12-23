"""切换账最外层叠加相关体制后的近 10 年回测，对照无门控和 SPY 买入持有。"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cta.backtest import (  # noqa: E402
    format_summary,
    performance_row,
    wealth,
)
from cta.corr_regime import (  # noqa: E402
    LONG_RISK,
    apply_overlay,
    flattened_names,
    load_regime_daily,
    long_risk_longs,
    regime_status,
)
from cta.mix_book import compute_sleeves, portfolio_daily_pnl, presets_for  # noqa: E402
from cta.universe import listed_members  # noqa: E402
from run_fx import ensure_daily  # noqa: E402

WINDOW_LABEL_START = pd.Timestamp("2016-11-20")
UNGATED = "切换（无叠加）"
GATED = "切换 + 相关体制"
SPY_BH = "SPY 买入持有"


def _use_cjk_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in (
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "PingFang SC",
        "Heiti SC",
        "SimHei",
        "Microsoft YaHei",
    ):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def _ensure_listed_history(markets, presets):
    """LQD 目前只有 5 年缓存时，增量下载 max 区间到共享缓存（不覆盖已有 5y 文件）。"""
    notes = []
    cutoff = WINDOW_LABEL_START - pd.Timedelta(days=30)
    short = []
    for ticker, daily in markets.items():
        if daily.empty or pd.Timestamp(daily.index[0]) > cutoff:
            short.append(ticker)
    if not short:
        return markets, notes
    try:
        from cta.divergence_book import _tradingview
        from cta.data import load_market

        tv = _tradingview()
    except Exception as exc:
        notes.append(f"无法补历史：{exc}")
        return markets, notes
    for ticker in short:
        try:
            tv.load_ohlcv(ticker, period="max")
            daily, _weekly, meta = load_market(ticker)
            markets[ticker] = daily
            notes.append(
                f"{ticker} 已补 max 缓存，{meta['日线起始']} → {meta['日线结束']}，{meta['日线根数']} 根"
            )
        except Exception as exc:
            start = markets[ticker].index[0].date().isoformat() if ticker in markets and len(markets[ticker]) else "无"
            notes.append(f"{ticker} 历史仍然偏短（现起始 {start}）：{exc}")
    return markets, notes


def _nav_anchor(index, label_start=WINDOW_LABEL_START):
    prior = index[index <= label_start]
    if len(prior) == 0:
        raise RuntimeError(f"{label_start.date()} 之前没有交易日")
    return pd.Timestamp(prior[-1])


def _next_session(index, day):
    later = index[index > day]
    if len(later) == 0:
        raise RuntimeError(f"{pd.Timestamp(day).date()} 之后没有交易日")
    return pd.Timestamp(later[0])


def _curve_from_anchor(pnl, anchor):
    """净值在 anchor 记为 1，之后按随后收益累乘。"""
    realized = pnl.dropna()
    realized = realized.loc[realized.index > anchor]
    if realized.empty:
        return pd.Series(dtype=float)
    growth = (1.0 + realized).cumprod()
    start = pd.Series([1.0], index=pd.DatetimeIndex([anchor]))
    return pd.concat([start, growth])


def _overlay_stats(signal_cash, raw_weights, gated_weights, window, anchor):
    """门控统计只用回测窗口里的共同交易日，不含外汇独有日历。"""
    signal = pd.Series(signal_cash).copy()
    signal.index = pd.to_datetime(signal.index)
    window = pd.DatetimeIndex(window)
    close_on = signal.reindex(window).eq(True)
    applied = signal.shift(1).reindex(window).eq(True)
    sessions = pd.DatetimeIndex([anchor]).union(window)

    events = 0
    ticker_days = 0
    for ticker in LONG_RISK:
        if ticker not in raw_weights.columns:
            continue
        raw = raw_weights[ticker].reindex(sessions)
        gated = gated_weights[ticker].reindex(sessions)
        flattened = raw.gt(0) & gated.eq(0) & signal.reindex(sessions).eq(True)
        ticker_days += int(flattened.fillna(False).sum())
        prev = flattened.shift(1, fill_value=False)
        events += int((flattened.fillna(False) & ~prev.fillna(False)).sum())
    return {
        "close_on_days": int(close_on.sum()),
        "close_sessions": int(len(window)),
        "close_on_share": float(close_on.mean()) if len(window) else np.nan,
        "applied_on_days": int(applied.sum()),
        "applied_sessions": int(len(window)),
        "applied_on_share": float(applied.mean()) if len(window) else np.nan,
        "flatten_events": events,
        "flatten_ticker_days": ticker_days,
    }


def plot_equity_dark(path, title, subtitle, curves, shade=None):
    _use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.6, 6.3))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1220")
    colors = {
        UNGATED: "#94A3B8",
        GATED: "#34D399",
        SPY_BH: "#60A5FA",
    }
    styles = {
        UNGATED: "-",
        GATED: "-",
        SPY_BH: "--",
    }
    if shade is not None and not shade.empty:
        on = shade.fillna(False).astype(bool)
        starts = []
        prev = False
        start = None
        for ts, flag in on.items():
            if flag and not prev:
                start = ts
            if prev and not flag:
                starts.append((start, ts))
                start = None
            prev = bool(flag)
        if prev and start is not None:
            starts.append((start, on.index[-1]))
        first = True
        for left, right in starts:
            ax.axvspan(
                left,
                right,
                color="#F87171",
                alpha=0.10,
                zorder=0,
                label="risk off（当日盈亏已受门控）" if first else None,
            )
            first = False
    for name, series in curves:
        if series is None or series.empty:
            continue
        ax.plot(
            series.index,
            series.to_numpy(),
            styles.get(name, "-"),
            color=colors.get(name, "#E2E8F0"),
            lw=1.8 if name == GATED else 1.45,
            label=name,
            zorder=3,
        )
    ax.set_title(title, color="#F8FAFC", fontsize=14, pad=16)
    if subtitle:
        fig.suptitle(
            subtitle,
            color="#94A3B8",
            fontsize=9,
            y=0.995,
            x=0.52,
        )
    ax.set_ylabel("净值", color="#E2E8F0")
    ax.tick_params(colors="#CBD5E1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#1E293B", alpha=0.9)
    legend = ax.legend(frameon=False, labelcolor="#E2E8F0", loc="upper left")
    for text in legend.get_texts():
        text.set_color("#E2E8F0")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def _spy_pnl(markets, index):
    close = markets["SPY"].Close.reindex(index)
    return close.pct_change()


def run():
    today = date.today().isoformat()
    out_dir = ROOT / "output" / today / "corr_regime_overlay"
    out_dir.mkdir(parents=True, exist_ok=True)

    members = listed_members()
    presets, groups = presets_for(members)
    names = list(presets)
    if "UNG" in names:
        raise RuntimeError("UNG 仍在名单里，不应被重新加入")
    if len(names) != 13:
        print(f"警告：当前名单是 {len(names)} 个，预期 13 个：{names}")

    markets = {}
    spans = []
    for ticker in names:
        daily, meta = ensure_daily(ticker)
        markets[ticker] = daily
        spans.append(
            {
                "标的": ticker,
                "分组": groups[ticker],
                "日线起始": meta["日线起始"],
                "日线结束": meta["日线结束"],
                "日线根数": meta["日线根数"],
            }
        )
    markets, history_notes = _ensure_listed_history(markets, presets)
    # 刷新 spans 里被补过的标的
    if history_notes:
        from cta.data import load_market

        for ticker in list(markets):
            try:
                daily, _weekly, meta = load_market(ticker)
            except Exception:
                continue
            markets[ticker] = daily
            for row in spans:
                if row["标的"] == ticker:
                    row["日线起始"] = meta["日线起始"]
                    row["日线结束"] = meta["日线结束"]
                    row["日线根数"] = meta["日线根数"]

    live_presets = {ticker: dict(presets[ticker]) for ticker in markets}
    raw_weights, raw_sources, _closes = compute_sleeves(markets, live_presets, groups)
    regime_daily = load_regime_daily(refresh_tail=True)
    gated_weights, gated_sources = apply_overlay(
        raw_weights, raw_sources, regime_daily["signal_cash"]
    )

    # 结束日取 SPY（及多数美股品种）最后一根，避免外汇独有的尾巴把最后一天做成残缺组合。
    spy_end = pd.Timestamp(markets["SPY"].index.max())
    end = spy_end
    # 组合盈亏完整序列，指标窗口再切片。
    rows = []
    equity_curves = {}
    window_meta = None
    for cost in (0.0, 5.0):
        ungated_pnl = portfolio_daily_pnl(raw_weights, markets, cost_bps=cost)
        gated_pnl = portfolio_daily_pnl(gated_weights, markets, cost_bps=cost)
        spy_ret = _spy_pnl(markets, ungated_pnl.index)
        # 共同可比较的日期：三本账都有值，且不超过 SPY 最后收盘对应的收益日。
        common = pd.DatetimeIndex(
            ungated_pnl.dropna().index
            .intersection(gated_pnl.dropna().index)
            .intersection(spy_ret.dropna().index)
        )
        common = common[common <= end]
        if common.empty:
            raise RuntimeError("没有可比较的共同收益日")
        anchor = _nav_anchor(common, WINDOW_LABEL_START)
        first_ret = _next_session(common, anchor)
        window = common[(common >= first_ret) & (common <= end)]
        if window.empty:
            raise RuntimeError("10 年窗口是空的")
        u = ungated_pnl.reindex(window)
        g = gated_pnl.reindex(window)
        s = spy_ret.reindex(window)
        if cost == 0.0:
            window_meta = {
                "nav_anchor": anchor.date().isoformat(),
                "first_return": first_ret.date().isoformat(),
                "end": pd.Timestamp(window[-1]).date().isoformat(),
                "n": int(len(window)),
            }
            equity_curves[UNGATED] = _curve_from_anchor(ungated_pnl.reindex(common), anchor)
            equity_curves[GATED] = _curve_from_anchor(gated_pnl.reindex(common), anchor)
            equity_curves[SPY_BH] = _curve_from_anchor(spy_ret.reindex(common), anchor)
            stats = _overlay_stats(
                regime_daily["signal_cash"],
                raw_weights,
                gated_weights,
                window,
                anchor,
            )
            window_meta.update(stats)
        rows.append(performance_row(UNGATED, "切换", cost, u, None))
        rows.append(performance_row(GATED, "切换+相关体制", cost, g, None))
        if cost == 0.0:
            rows.append(performance_row(SPY_BH, "买入持有", cost, s, None))

    summary = pd.DataFrame(rows)
    # 附加门控统计到 0 bps 的门控行
    extra_numeric = {
        "riskoff收盘日数": window_meta["close_on_days"],
        "riskoff收盘占比": window_meta["close_on_share"],
        "门控生效日数": window_meta["applied_on_days"],
        "门控生效占比": window_meta["applied_on_share"],
        "平多事件数": window_meta["flatten_events"],
        "清空品种日数": window_meta["flatten_ticker_days"],
    }
    summary["净值起点"] = pd.Series(pd.NA, index=summary.index, dtype="object")
    summary["数据结束"] = pd.Series(pd.NA, index=summary.index, dtype="object")
    for key in extra_numeric:
        summary[key] = np.nan
    mask = (summary["标的"] == GATED) & (pd.to_numeric(summary["成本bps"], errors="coerce") == 0.0)
    summary.loc[mask, "净值起点"] = window_meta["nav_anchor"]
    summary.loc[mask, "数据结束"] = window_meta["end"]
    for key, value in extra_numeric.items():
        summary.loc[mask, key] = value

    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(spans).to_csv(out_dir / "universe_spans.csv", index=False)

    # 日净值，便于核对
    nav = pd.DataFrame({
        "日期": equity_curves[GATED].index,
        UNGATED: equity_curves[UNGATED].reindex(equity_curves[GATED].index).to_numpy(),
        GATED: equity_curves[GATED].to_numpy(),
        SPY_BH: equity_curves[SPY_BH].reindex(equity_curves[GATED].index).to_numpy(),
    })
    nav.to_csv(out_dir / "equity.csv", index=False)

    title = "CTA 切换账：相关体制最外层叠加（近 10 年）"
    subtitle = (
        f"净值在 {window_meta['nav_anchor']} 记为 1，首个收益日 {window_meta['first_return']}，"
        f"至 {window_meta['end']}，共 {window_meta['n']} 个交易日，0 bps。"
        "阴影为当日盈亏已受门控影响的区段。"
    )
    applied_shade = (
        regime_daily["signal_cash"]
        .shift(1)
        .reindex(equity_curves[GATED].index)
        .eq(True)
    )
    chart_path = out_dir / "equity_corr_regime_overlay.png"
    plot_equity_dark(
        chart_path,
        title,
        subtitle,
        [
            (UNGATED, equity_curves[UNGATED]),
            (GATED, equity_curves[GATED]),
            (SPY_BH, equity_curves[SPY_BH]),
        ],
        shade=applied_shade,
    )

    status = regime_status(regime_daily)
    # 当前账：用多数品种共同的最近一天
    from cta.mix_book import book_date_of

    book_day = book_date_of(gated_weights)
    live_flat = flattened_names(raw_weights, gated_weights, book_day)
    live_longs = long_risk_longs(raw_weights, book_day)
    live_gated_longs = long_risk_longs(gated_weights, book_day)

    shown = format_summary(summary)
    lead = shown[pd.to_numeric(summary["成本bps"], errors="coerce") == 0]

    lines = []
    lines.append("CTA 切换账 + 相关体制叠加：近 10 年回测")
    lines.append(
        f"窗口：净值起点 {window_meta['nav_anchor']}（该日净值为 1），"
        f"首个收益日 {window_meta['first_return']}，"
        f"结束 {window_meta['end']}，{window_meta['n']} 个交易日。"
    )
    lines.append(
        "规则：最外层在 risk off 时把 EWY/KBE/LQD/IAT/SPY/SOXX/GLD/SLV 的多头仓位置 0；"
        "目前没有 short risk，空头不清空。0 仍占等权格子，其余品种不向上再分配。"
        "信号收盘确认，因 daily_pnl 已滞后一根，叠加用未移位的 signal_cash。"
    )
    lines.append("")
    lines.append("0 bps 对照：")
    lines.append(lead.to_string(index=False))
    lines.append("")
    lines.append(
        f"窗口内收盘信号为 risk off：{window_meta['close_on_days']} / "
        f"{window_meta['close_sessions']} 日，占比 {window_meta['close_on_share']*100:.2f}%。"
    )
    lines.append(
        f"窗口内当日盈亏已受门控影响：{window_meta['applied_on_days']} / "
        f"{window_meta['applied_sessions']} 日，占比 {window_meta['applied_on_share']*100:.2f}%。"
    )
    lines.append(
        f"平多事件数（品种进入被清空状态的次数）：{window_meta['flatten_events']}。"
        f"被清空的品种-日数：{window_meta['flatten_ticker_days']}。"
    )
    if history_notes:
        lines.append("")
        lines.append("数据备注：")
        lines.extend(f"- {note}" for note in history_notes)
    lines.append("")
    lines.append("最近已形成的收盘信号：")
    lines.append(
        f"- 对齐 {status['asof']}  s={status['s']:.4f}  Z={status['z']:.3f}  "
        f"SPY {status['spy']:.2f} {'<' if status['below_ma30'] else '≥'} SMA30 {status['spy_ma30']:.2f}"
    )
    lines.append(
        f"- 收盘信号：{'risk off' if status['signal_cash'] else '正常'}；"
        f"下一交易日：{'清空 long risk 多头' if status['signal_cash'] else '不干预'}。"
    )
    lines.append(f"- 规则价格结束于 {status['price_end']}，信号结束于 {status['signal_end']}。")
    lines.append(f"- 当前持仓对齐 {pd.Timestamp(book_day).date().isoformat()}。")
    if live_flat:
        lines.append("当前被清空的 long risk 多头：" + "、".join(live_flat) + "。")
    else:
        lines.append("当前没有被清空的 long risk 多头。")
    if live_longs:
        lines.append("叠加前的 long risk 多头：" + "、".join(live_longs) + "。")
    else:
        lines.append("叠加前当前也没有 long risk 多头。")
    if live_gated_longs:
        lines.append("叠加后仍持有的 long risk 多头：" + "、".join(live_gated_longs) + "。")
    lines.append(f"写出 {out_dir}")

    text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print("图表：", chart_path)
    return out_dir


if __name__ == "__main__":
    run()
