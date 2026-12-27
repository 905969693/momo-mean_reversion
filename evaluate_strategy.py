"""统一策略体检框架（按 VY 2026-12-08 评估口径）。

核心口径：
1. 精确自然年（365.25 天）年化，避免外汇+美股混合日历（~260 日/年）与 SPY（~252 日/年）分母错配。
2. 默认输出 SPY 三条硬指标对照：年化收益 > SPY、夏普 > SPY、最大回撤 < SPY。
3. 自动检验「单用 SPY 做基准是否合适」：计算相对 SPY 日相关性、危机年（如 2022）表现、
   以及 70% SPY + 30% 策略卫星组合的夏普与回撤边际贡献。
4. 支持 0 bps / 5 bps 成本对比与杠杆统计（Gross/E、|Net|/E）。

用法示例：
  python evaluate_strategy.py \
    --spy-csv ../Position-Sizing/output_13/position_portfolio_l2.csv \
    --equity "L2未加=../Position-Sizing/output_13/equity_portfolio_l2.csv" \
    --equity "L2_corr02=../Position-Sizing/output_13_regime_corr02/equity_portfolio_l2.csv" \
    --start 2017-12-01 --end 2026-11-30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CALENDAR_DAYS_PER_YEAR = 365.25


def load_equity_series(path: Path, value_col: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """从 CSV 读取权益或净值序列（自动识别 date/日期 与 equity/净值/nav 列）。"""
    df = pd.read_csv(path)
    date_col = next(
        (c for c in df.columns if str(c).strip().lower() in ("date", "datetime", "日期")),
        df.columns[0],
    )
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    df = df.sort_values(date_col).drop_duplicates(date_col, keep="last").set_index(date_col)
    if value_col is None:
        for cand in ("equity", "净值", "nav", "close", "Close", "SPY"):
            if cand in df.columns:
                value_col = cand
                break
    if value_col is None or value_col not in df.columns:
        raise ValueError(f"{path} 中找不到权益/净值列，现有列：{list(df.columns)}")
    series = pd.to_numeric(df[value_col], errors="coerce").dropna().sort_index()
    return series, df


def load_spy_close(path: Path) -> pd.Series:
    """支持直接传 SPY 日线 CSV，或传 Position-Sizing 的 position_portfolio_*.csv。"""
    df = pd.read_csv(path)
    if "ticker" in df.columns and "close" in df.columns:
        sub = df[df["ticker"] == "SPY"].copy()
        if sub.empty:
            raise ValueError(f"{path} 中不含 SPY 行")
        date_col = "date" if "date" in sub.columns else sub.columns[0]
        sub[date_col] = pd.to_datetime(sub[date_col]).dt.tz_localize(None)
        sub = sub.sort_values(date_col).drop_duplicates(date_col, keep="last").set_index(date_col)
        return pd.to_numeric(sub["close"], errors="coerce").dropna().sort_index().rename("SPY")
    series, _ = load_equity_series(path)
    return series.rename("SPY")


def compute_metrics(
    nav_or_equity: pd.Series,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    """基于精确自然年（365.25 天）计算年化收益、波动、夏普与最大回撤。"""
    s = pd.to_numeric(nav_or_equity, errors="coerce").dropna().sort_index()
    if start is not None:
        s = s.loc[s.index >= pd.Timestamp(start)]
    if end is not None:
        s = s.loc[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {
            "start": None,
            "end": None,
            "n_returns": 0,
            "years": np.nan,
            "cagr": np.nan,
            "vol": np.nan,
            "sharpe": np.nan,
            "max_dd": np.nan,
            "end_nav": np.nan,
        }
    rets = s.pct_change().dropna()
    days = (s.index[-1] - s.index[0]).days
    years = days / CALENDAR_DAYS_PER_YEAR if days > 0 else np.nan
    end_nav = float(s.iloc[-1] / s.iloc[0])
    cagr = float(end_nav ** (1.0 / years) - 1.0) if (np.isfinite(years) and years > 0 and end_nav > 0) else np.nan
    ann_factor = len(rets) / years if (np.isfinite(years) and years > 0) else 252.0
    std = float(rets.std())
    vol = float(std * np.sqrt(ann_factor)) if np.isfinite(std) else np.nan
    sharpe = float(rets.mean() / std * np.sqrt(ann_factor)) if (np.isfinite(std) and std > 0) else np.nan
    norm = s / float(s.iloc[0])
    max_dd = float((norm / norm.cummax() - 1.0).min())
    return {
        "start": s.index[0].date().isoformat(),
        "end": s.index[-1].date().isoformat(),
        "n_returns": int(len(rets)),
        "years": float(years),
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "end_nav": end_nav,
    }


def evaluate_against_spy(
    strategies: dict[str, pd.Series],
    spy_close: pd.Series,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    blend_spy_weight: float = 0.70,
    leverage_frames: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成完整策略体检表（含三条线打分、SPY 相关性、70/30 卫星组合边际贡献）与分年对比表。"""
    spy = pd.to_numeric(spy_close, errors="coerce").dropna().sort_index()
    if start is None:
        starts = [spy.index[0]] + [s.dropna().index[0] for s in strategies.values() if not s.dropna().empty]
        start_ts = max(starts)
    else:
        start_ts = pd.Timestamp(start)
    if end is None:
        ends = [spy.index[-1]] + [s.dropna().index[-1] for s in strategies.values() if not s.dropna().empty]
        end_ts = min(ends)
    else:
        end_ts = pd.Timestamp(end)

    spy_win = spy.loc[(spy.index >= start_ts) & (spy.index <= end_ts)]
    spy_metrics = compute_metrics(spy_win)
    spy_ret = spy_win.pct_change().dropna()

    rows = [
        {
            "策略": "SPY 买入持有（基准）",
            "起始": spy_metrics["start"],
            "结束": spy_metrics["end"],
            "年化收益": spy_metrics["cagr"],
            "年化波动": spy_metrics["vol"],
            "夏普": spy_metrics["sharpe"],
            "最大回撤": spy_metrics["max_dd"],
            "期末净值": spy_metrics["end_nav"],
            "收益>SPY": "基准",
            "夏普>SPY": "基准",
            "回撤<SPY": "基准",
            "三条线": "基准",
            "对SPY相关性": 1.0,
            "70/30组合年化": spy_metrics["cagr"],
            "70/30组合夏普": spy_metrics["sharpe"],
            "70/30组合回撤": spy_metrics["max_dd"],
            "基准适用性提示": "美股纯多头基准",
            "Gross/E最大": 1.0,
            "|Net|/E>1占比": 0.0,
        }
    ]

    yearly_cols = {"SPY": spy_ret}
    for name, series in strategies.items():
        m = compute_metrics(series, start=start_ts, end=end_ts)
        pass_ret = bool(np.isfinite(m["cagr"]) and m["cagr"] > spy_metrics["cagr"])
        pass_sh = bool(np.isfinite(m["sharpe"]) and m["sharpe"] > spy_metrics["sharpe"])
        pass_dd = bool(np.isfinite(m["max_dd"]) and m["max_dd"] > spy_metrics["max_dd"])
        passed = int(pass_ret) + int(pass_sh) + int(pass_dd)

        # 对齐到 SPY 交易日计算相关性与 70/30 卫星组合
        aligned = series.reindex(spy_win.index).ffill().dropna()
        strat_ret_spy = aligned.pct_change().dropna()
        common_idx = spy_ret.index.intersection(strat_ret_spy.index)
        corr = float(spy_ret.loc[common_idx].corr(strat_ret_spy.loc[common_idx])) if len(common_idx) > 2 else np.nan
        blend_ret = blend_spy_weight * spy_ret.loc[common_idx] + (1.0 - blend_spy_weight) * strat_ret_spy.loc[common_idx]
        blend_nav = pd.concat(
            [pd.Series([1.0], index=pd.DatetimeIndex([spy_win.index[0]])), (1.0 + blend_ret).cumprod()]
        )
        blend_m = compute_metrics(blend_nav)

        if np.isfinite(corr) and corr < 0.35:
            if np.isfinite(blend_m["sharpe"]) and blend_m["sharpe"] > spy_metrics["sharpe"] + 0.05:
                suit = "低相关卫星策略（单用SPY当替代基准偏严；70/30组合显著提夏普压回撤）"
            else:
                suit = "低相关跨资产策略（不宜仅以SPY替代视角评估，需结合组合贡献）"
        else:
            suit = "与SPY相关性较高，直接用SPY三条线评估合适"

        gross_max = np.nan
        net_gt1 = np.nan
        if leverage_frames and name in leverage_frames:
            ldf = leverage_frames[name]
            ldf = ldf.loc[(ldf.index >= start_ts) & (ldf.index <= end_ts)]
            if "notional_to_equity" in ldf.columns and not ldf.empty:
                gross_max = float(pd.to_numeric(ldf["notional_to_equity"], errors="coerce").max())
            if "net_to_equity" in ldf.columns and not ldf.empty:
                net_gt1 = float((pd.to_numeric(ldf["net_to_equity"], errors="coerce").abs() > 1.0).mean())

        rows.append(
            {
                "策略": name,
                "起始": m["start"],
                "结束": m["end"],
                "年化收益": m["cagr"],
                "年化波动": m["vol"],
                "夏普": m["sharpe"],
                "最大回撤": m["max_dd"],
                "期末净值": m["end_nav"],
                "收益>SPY": "PASS" if pass_ret else "FAIL",
                "夏普>SPY": "PASS" if pass_sh else "FAIL",
                "回撤<SPY": "PASS" if pass_dd else "FAIL",
                "三条线": f"{passed}/3",
                "对SPY相关性": corr,
                "70/30组合年化": blend_m["cagr"],
                "70/30组合夏普": blend_m["sharpe"],
                "70/30组合回撤": blend_m["max_dd"],
                "基准适用性提示": suit,
                "Gross/E最大": gross_max,
                "|Net|/E>1占比": net_gt1,
            }
        )
        yearly_cols[name] = strat_ret_spy

    summary_df = pd.DataFrame(rows)
    ret_df = pd.DataFrame(yearly_cols).sort_index()
    yearly_df = ret_df.groupby(ret_df.index.year).apply(
        lambda g: (1.0 + g).prod(min_count=1) - 1.0
    )
    yearly_df.index.name = "年份"
    return summary_df, yearly_df


def format_markdown_report(summary_df: pd.DataFrame, yearly_df: pd.DataFrame) -> str:
    def pct(v):
        return "—" if pd.isna(v) else f"{float(v):.2%}"

    def num(v, d=2):
        return "—" if pd.isna(v) else f"{float(v):.{d}f}"

    lines = ["# 策略统一体检报告（vs SPY 三条线 + 组合边际贡献）", ""]
    lines.append(
        "| 策略 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | 三条线 | 对SPY相关 | 70/30夏普 | 70/30回撤 | Gross/E最大 | 基准适用性 |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['策略']} | {pct(r['年化收益'])} | {pct(r['年化波动'])} | {num(r['夏普'])} "
            f"| {pct(r['最大回撤'])} | {r['三条线']} | {num(r['对SPY相关性'], 3)} "
            f"| {num(r['70/30组合夏普'])} | {pct(r['70/30组合回撤'])} "
            f"| {num(r['Gross/E最大'])}x | {r['基准适用性提示']} |"
        )
    lines.extend(["", "## 分年收益对照", ""])
    cols = list(yearly_df.columns)
    lines.append("| 年份 | " + " | ".join(cols) + " |")
    lines.append("|---" + "|---:" * len(cols) + "|")
    for yr, row in yearly_df.iterrows():
        vals = " | ".join(pct(row[c]) for c in cols)
        lines.append(f"| {yr} | {vals} |")
    return "\n".join(lines) + "\n"


def parse_args():
    p = argparse.ArgumentParser(description="按 VY 三条评估线与组合边际贡献体检策略。")
    p.add_argument("--spy-csv", required=True, help="SPY 收盘价 CSV 或 Position-Sizing position_portfolio_*.csv")
    p.add_argument(
        "--equity",
        action="append",
        required=True,
        help="策略权益 CSV，格式 '名称=路径'，可重复传入多个",
    )
    p.add_argument("--start", default=None, help="窗口起点 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="窗口终点 YYYY-MM-DD")
    p.add_argument("--out-dir", default=None, help="可选输出目录（写出 summary.csv / yearly.csv / report.md）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    spy = load_spy_close(Path(args.spy_csv))
    strategies = {}
    lev_frames = {}
    for spec in args.equity:
        if "=" not in spec:
            raise ValueError(f"--equity 参数必须为 '名称=路径' 格式：{spec}")
        name, raw_path = spec.split("=", 1)
        series, df = load_equity_series(Path(raw_path))
        strategies[name.strip()] = series
        lev_frames[name.strip()] = df

    summary_df, yearly_df = evaluate_against_spy(
        strategies,
        spy,
        start=args.start,
        end=args.end,
        leverage_frames=lev_frames,
    )
    md = format_markdown_report(summary_df, yearly_df)
    print(md)
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out / "summary.csv", index=False)
        yearly_df.to_csv(out / "yearly.csv")
        (out / "report.md").write_text(md, encoding="utf-8")
        print(f"已写出体检报告至 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
