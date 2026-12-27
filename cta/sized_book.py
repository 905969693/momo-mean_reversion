"""把 Position-Sizing L2 接到 CTA 日报：方向跟 momo，仓位跟 sizing，相关体制直接内置于引擎。

不改 Position-Sizing 仓库文件结构；运行时把 SOXX/KRE 注入 GROUP。
不截 SAMPLE_END；算到缓存最新收盘。保持 net_scale=None（日报显式告警杠杆），
用固定 LONG_RISK 名单在引擎内部做 risk-off 平多/拦多，解除后从 1 单位重新起步。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CTA_ROOT = Path(__file__).resolve().parents[1]


def _resolve_ps_root() -> Path:
    env = os.environ.get("POSITION_SIZING_ROOT")
    if env:
        return Path(env)
    for candidate in (
        CTA_ROOT.parent / "Position-Sizing",
        Path("/workspace/Position-Sizing"),
    ):
        if (candidate / "engine.py").is_file():
            return candidate
    return Path("/workspace/Position-Sizing")


PS_ROOT = _resolve_ps_root()
for p in (str(PS_ROOT), str(CTA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import parameters as ps_params  # noqa: E402

# 日报 15 名；袖子 E/15。VY 2026-12-23 15:22：IAT 换成 KRE，加回 TLT。
TICKERS_BOOK = [
    "SPY",
    "SOXX",
    "GLD",
    "SLV",
    "USO",
    "DBA",
    "GSG",
    "USDJPY=X",
    "KBE",
    "AUDUSD=X",
    "LQD",
    "KRE",
    "EWY",
    "EWJ",
    "TLT",
]
TICKERS_14 = TICKERS_BOOK  # 旧名字保留，指向当前日报名单
N_SLEEVES = len(TICKERS_BOOK)

# Position-Sizing 参数里没有 SOXX/KRE；只在进程内补分组，不写回文件。
for _t in ("SOXX", "KRE"):
    ps_params.GROUP[_t] = "股票"

from engine import simulate  # noqa: E402
from signals import load_universe  # noqa: E402

from cta.backtest import daily_pnl  # noqa: E402
from cta.corr_regime import (  # noqa: E402
    LONG_RISK,
    SHORT_RISK,
    SOURCE_LABEL,
    apply_overlay,
    build_engine_regime,
    flattened_names,
    load_regime_daily,
    long_risk_longs,
    regime_status,
)
from cta.mix_book import GROUP_ORDER  # noqa: E402
from cta.universe import listed_members  # noqa: E402

DIR_LABEL = {1: "多", -1: "空", 0: "flat"}
SRC_ENGINE = {
    "cta": "动量",
    "div": "背离",
    "nine": "九转",
}
GROSS_LEVERAGE_WARN = 1.5
NET_LEVERAGE_WARN = 1.0


def ensure_group_labels(tickers=None):
    """保证 PS GROUP 含日报名单；外汇强制归为外汇（只做动量）。返回 (ticker, group) 列表。"""
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    members = listed_members()
    by_list = dict(members)
    out = []
    for t in names:
        upper = str(t).upper()
        if upper.endswith("=X") or upper.endswith("_X") or t in ps_params.FX:
            g = "外汇"
        else:
            g = by_list.get(t) or ps_params.GROUP.get(t) or "股票"
        ps_params.GROUP[t] = g if g in ("股票", "商品", "外汇") else "股票"
        out.append((t, ps_params.GROUP[t]))
    return out


def load_sized_books(tickers=None):
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    ensure_group_labels(names)
    return load_universe(names)


def run_sizing(
    books=None,
    tickers=None,
    initial_equity=None,
    regime_daily=None,
    use_corr_regime: bool = True,
    long_risk=LONG_RISK,
    short_risk=SHORT_RISK,
):
    """L2 sizing（net_scale=None，袖子 E/N_SLEEVES），默认把 LONG_RISK 相关体制内置进引擎。"""
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    if books is None:
        books = load_sized_books(names)
    engine_regime = None
    if use_corr_regime:
        if regime_daily is None:
            regime_daily = load_regime_daily(refresh_tail=False)
        union_dates = sorted({pd.Timestamp(ts) for name in names for ts in books[name]["index"]})
        engine_regime = build_engine_regime(
            regime_daily,
            union_dates,
            long_risk=long_risk,
            short_risk=short_risk,
        )
    kw = dict(
        layer=2,
        tickers=names,
        n_tickers=len(names) if tickers is not None else N_SLEEVES,
        net_scale=None,
        regime=engine_regime,
    )
    if initial_equity is not None:
        kw["initial_equity"] = float(initial_equity)
    sim = simulate(books, **kw)
    return books, sim


def _signed_weight(shares, close, equity):
    if not np.isfinite(equity) or equity == 0 or not np.isfinite(close):
        return np.nan
    return float(shares) * float(close) / float(equity)


def positions_to_frames(sim, books, tickers=None):
    """从 simulate 的 positions 透视出权重/股数/单位/来源/收盘/体制拦截状态。"""
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    pos = sim["position"].copy()
    if pos is None or pos.empty:
        empty = pd.DataFrame(columns=names)
        return {
            "weights": empty,
            "shares": empty,
            "units": empty,
            "trade_dir": empty,
            "source": empty,
            "report_source": empty,
            "close": empty,
            "n": empty,
            "action": empty,
            "regime_forbidden": empty,
            "applied_risk_off": empty,
            "equity": pd.Series(dtype=float),
            "momo_dir": empty,
            "momo_source": empty,
        }
    pos["date"] = pd.to_datetime(pos["date"])
    # 同一日同一 ticker 可能因补行重复；保留最后一条（决策后）
    pos = pos.sort_values(["date", "ticker"]).drop_duplicates(["date", "ticker"], keep="last")

    def pivot(col, fill=None):
        if col not in pos.columns:
            return pd.DataFrame(index=sorted(pos["date"].unique()), columns=names)
        wide = pos.pivot(index="date", columns="ticker", values=col)
        wide = wide.reindex(columns=names)
        if fill is not None:
            wide = wide.fillna(fill)
        return wide.sort_index()

    # 无 bar 日保持 NaN（不要填 0），否则外汇在美股日会被当成已平仓。
    shares = pivot("shares")
    close = pivot("close")
    units = pivot("units")
    trade_dir = pivot("trade_dir")
    source = pivot("source")
    action = pivot("action")
    n_atr = pivot("n")
    regime_forbidden = pivot("regime_forbidden")
    applied_risk_off = pivot("applied_risk_off")
    equity = (
        pos.drop_duplicates("date", keep="last")
        .set_index("date")["equity"]
        .astype(float)
        .sort_index()
    )

    # 权重 = 有符号名义 / 当日决策前权益；无 bar 日为 NaN
    weights = pd.DataFrame(index=shares.index, columns=names, dtype=float)
    for tname in names:
        if tname not in shares.columns:
            continue
        for dt in shares.index:
            sh = shares.at[dt, tname]
            if pd.isna(sh):
                weights.at[dt, tname] = np.nan
                continue
            e = equity.get(dt, np.nan)
            px = close.at[dt, tname] if tname in close.columns else np.nan
            weights.at[dt, tname] = _signed_weight(sh, px, e)

    # momo 方向（sizing 前）按各 ticker 自己的日历对齐
    momo_dir = pd.DataFrame(index=shares.index, columns=names, dtype=float)
    momo_source = pd.DataFrame(index=shares.index, columns=names, dtype=object)
    for t in names:
        b = books[t]
        s_w = pd.Series(b["momo_weight"], index=b["index"])
        s_s = pd.Series(b["momo_source"], index=b["index"])
        momo_dir[t] = s_w.reindex(shares.index)
        momo_source[t] = s_s.reindex(shares.index)

    # 报告用来源矩阵（含引擎内置 corr regime 平多/拦仓标记）
    report_source = pd.DataFrame(index=shares.index, columns=names, dtype=object)
    for t in names:
        for dt in shares.index:
            if pd.isna(shares.at[dt, t]):
                report_source.at[dt, t] = np.nan
                continue
            act = str(action.at[dt, t] or "") if pd.notna(action.at[dt, t]) else ""
            forb = regime_forbidden.at[dt, t] if t in regime_forbidden.columns else 0
            td = trade_dir.at[dt, t] if t in trade_dir.columns else 0
            md = momo_dir.at[dt, t] if t in momo_dir.columns else np.nan
            raw_s = source.at[dt, t] if t in source.columns else ""
            ms = momo_source.at[dt, t] if t in momo_source.columns else None
            if act in ("regime平多", "regime平空", "regime拦开仓") or (
                pd.notna(forb) and int(forb) == 1 and (pd.isna(td) or int(td) == 0) and pd.notna(md) and float(md) > 0
            ):
                report_source.at[dt, t] = SOURCE_LABEL
            else:
                report_source.at[dt, t] = _map_engine_source(raw_s, ms, td, md, act)

    return {
        "weights": weights.astype(float),
        "shares": shares.astype(float),
        "units": units.astype(float),
        "trade_dir": trade_dir.astype(float),
        "source": source,
        "report_source": report_source,
        "close": close.astype(float),
        "n": n_atr.astype(float),
        "action": action,
        "regime_forbidden": regime_forbidden.astype(float),
        "applied_risk_off": applied_risk_off,
        "equity": equity,
        "momo_dir": momo_dir.astype(float),
        "momo_source": momo_source,
    }


def apply_cta_regime(weight_frame, source_frame, refresh_tail=False):
    """兼容旧接口：若外部仍调用事后叠加则继续可用；主流程已迁入 run_sizing() 引擎内部。"""
    regime_daily = load_regime_daily(refresh_tail=refresh_tail)
    gated_w, gated_s = apply_overlay(
        weight_frame, source_frame, regime_daily["signal_cash"], long_risk=LONG_RISK
    )
    return gated_w, gated_s, regime_daily


def engine_flattened_names(frames, day, long_risk=LONG_RISK):
    """在 day 这一收盘，引擎内置 corr-regime 清空或拦住多头的 long_risk 标的。"""
    day = pd.Timestamp(day)
    names = []
    if frames["weights"].empty or day not in frames["weights"].index:
        return names
    for ticker in long_risk:
        if ticker not in frames["weights"].columns:
            continue
        act = str(frames["action"].at[day, ticker] or "") if pd.notna(frames["action"].at[day, ticker]) else ""
        forb = frames["regime_forbidden"].at[day, ticker] if ticker in frames["regime_forbidden"].columns else 0
        td = frames["trade_dir"].at[day, ticker] if ticker in frames["trade_dir"].columns else 0
        md = frames["momo_dir"].at[day, ticker] if ticker in frames["momo_dir"].columns else np.nan
        if act in ("regime平多", "regime拦开仓") or (
            pd.notna(forb) and int(forb) == 1 and (pd.isna(td) or int(td) == 0) and pd.notna(md) and float(md) > 0
        ):
            names.append(ticker)
    return names


def leverage_summary(
    snap: pd.DataFrame,
    gross_warn: float = GROSS_LEVERAGE_WARN,
    net_warn: float = NET_LEVERAGE_WARN,
) -> dict:
    """汇总当前快照的敞口与杠杆告警（net_scale=None 时显式提示）。"""
    if snap is None or snap.empty:
        return {
            "net": 0.0,
            "long": 0.0,
            "short": 0.0,
            "gross": 0.0,
            "abs_net": 0.0,
            "gross_alert": False,
            "net_alert": False,
            "alert_text": None,
        }
    w = snap["组合权重"].astype(float)
    net = float(w.sum())
    long_exp = float(w.clip(lower=0).sum())
    short_exp = float(w.clip(upper=0).sum())
    gross = float(w.abs().sum())
    abs_net = abs(net)
    gross_alert = gross > float(gross_warn)
    net_alert = abs_net > float(net_warn)
    reasons = []
    if gross_alert:
        reasons.append(f"总敞口/权益 {gross:.2f}x > {gross_warn:.2f}x")
    if net_alert:
        reasons.append(f"|净敞口|/权益 {abs_net:.2f}x > {net_warn:.2f}x")
    alert_text = (
        f"⚠️ 杠杆告警：{'，'.join(reasons)}（当前 net_scale=None 无上限，实盘下单前请核对保证金与风险预算）。"
        if reasons
        else None
    )
    return {
        "net": net,
        "long": long_exp,
        "short": short_exp,
        "gross": gross,
        "abs_net": abs_net,
        "gross_alert": gross_alert,
        "net_alert": net_alert,
        "alert_text": alert_text,
    }


def _map_engine_source(raw, momo_src, trade_dir, momo_d, action):
    """报告用来源标签。"""
    act = str(action or "")
    if str(raw) == SOURCE_LABEL or act.startswith("regime"):
        return SOURCE_LABEL
    td = int(trade_dir) if pd.notna(trade_dir) else 0
    md = None
    if pd.notna(momo_d):
        md = int(np.sign(momo_d)) if momo_d != 0 else 0
    if td == 0:
        if "止损" in act or (md is not None and md != 0):
            # 有 momo 方向却 sizing flat：通常是止损后同向锁，或当日止损
            if "止损" in act or md != 0:
                return "止损" if (md is not None and md != 0) else "flat"
        return "flat"
    key = str(raw or "").lower()
    if key in SRC_ENGINE:
        if key == "div" and isinstance(momo_src, str) and "背离" in momo_src:
            return momo_src
        if key == "nine" and isinstance(momo_src, str) and "九转" in momo_src:
            return momo_src
        # 背离止损后回到 CTA：引擎 source=cta，但与 momo 覆盖方向可能不同
        if key == "cta" and isinstance(momo_src, str) and momo_src not in ("动量", "", "None"):
            if md is not None and td != 0 and md != td:
                return "动量（覆盖止损后）"
        return SRC_ENGINE[key]
    if isinstance(momo_src, str) and momo_src:
        return momo_src
    return key or "动量"



def build_snapshot(frames, gated_weights, gated_sources, day, groups):
    day = pd.Timestamp(day)
    rows = []
    for t, g in groups:
        if day not in gated_weights.index:
            continue
        w = gated_weights.at[day, t] if t in gated_weights.columns else np.nan
        if pd.isna(w):
            # 无 bar：不占仓
            continue
        units = frames["units"].at[day, t] if t in frames["units"].columns and day in frames["units"].index else 0.0
        shares = frames["shares"].at[day, t] if t in frames["shares"].columns else 0.0
        close = frames["close"].at[day, t] if t in frames["close"].columns else np.nan
        n_val = frames["n"].at[day, t] if t in frames["n"].columns else np.nan
        raw_src = gated_sources.at[day, t] if gated_sources is not None and t in gated_sources.columns else ""
        eng_src = frames["source"].at[day, t] if t in frames["source"].columns else ""
        momo_d = frames["momo_dir"].at[day, t] if t in frames["momo_dir"].columns else np.nan
        momo_s = frames["momo_source"].at[day, t] if t in frames["momo_source"].columns else None
        action = frames["action"].at[day, t] if t in frames["action"].columns else ""
        trade_dir = frames["trade_dir"].at[day, t] if t in frames["trade_dir"].columns else 0

        # 相关体制清空后权重为 0，单位也视为 0
        if abs(float(w)) < 1e-15:
            direction = "flat"
            units_out = 0
            src = _map_engine_source(raw_src, momo_s, 0, momo_d, action)
            if str(raw_src) == SOURCE_LABEL:
                src = SOURCE_LABEL
            elif float(trade_dir) != 0 and str(raw_src) == SOURCE_LABEL:
                src = SOURCE_LABEL
            else:
                # 若原始 sizing 有仓但被 regime 清掉
                raw_w = frames["weights"].at[day, t] if t in frames["weights"].columns else 0
                if pd.notna(raw_w) and float(raw_w) > 0 and str(raw_src) == SOURCE_LABEL:
                    src = SOURCE_LABEL
                elif pd.notna(raw_w) and abs(float(raw_w)) > 1e-15 and abs(float(w)) < 1e-15 and str(raw_src) == SOURCE_LABEL:
                    src = SOURCE_LABEL
                else:
                    src = _map_engine_source(eng_src, momo_s, 0, momo_d, action)
        else:
            direction = DIR_LABEL[int(np.sign(w))]
            units_out = int(units) if pd.notna(units) else 0
            # regime 未改时用来源
            if str(raw_src) == SOURCE_LABEL:
                src = SOURCE_LABEL
            else:
                src = _map_engine_source(eng_src, momo_s, trade_dir, momo_d, action)

        # 修正：被 regime 从多头清成 0
        raw_w = frames["weights"].at[day, t] if t in frames["weights"].columns else np.nan
        if pd.notna(raw_w) and float(raw_w) > 0 and abs(float(w)) < 1e-15:
            src = SOURCE_LABEL
            direction = "flat"
            units_out = 0

        rows.append(
            {
                "标的": t,
                "分组": g,
                "方向": direction,
                "单位": units_out,
                "组合权重": float(w),
                "股数": float(shares) if direction != "flat" else 0.0,
                "来源": src,
                "收盘": float(close) if pd.notna(close) else np.nan,
                "N": float(n_val) if pd.notna(n_val) else np.nan,
                "momo方向": DIR_LABEL[
                    int(np.sign(momo_d)) if pd.notna(momo_d) and momo_d != 0 else 0
                ]
                if pd.notna(momo_d)
                else "—",
                "sizing方向": DIR_LABEL[int(trade_dir)] if pd.notna(trade_dir) else "—",
                "动作": str(action or ""),
            }
        )
    snap = pd.DataFrame(rows)
    if not snap.empty:
        snap["_ord"] = snap["分组"].map(GROUP_ORDER).fillna(9)
        snap = snap.sort_values(["_ord", "标的"]).drop(columns="_ord").reset_index(drop=True)
    return snap


def build_trades(gated_weights, gated_sources, frames, groups, last_n_sessions=5):
    """最近 N 个美股交易日的调仓（按 SPY 日历；外汇无 bar 日向前填，避免假平仓）。

    只在方向变化、单位数变化，或组合权重变化超过 0.5 个百分点时记录。
    """
    if gated_weights.empty or "SPY" not in frames["close"].columns:
        return pd.DataFrame()
    spy_days = list(frames["close"]["SPY"].dropna().index)
    sessions = spy_days[-last_n_sessions:] if spy_days else []
    if len(sessions) < 1:
        return pd.DataFrame()

    w = gated_weights.sort_index().ffill()
    u = frames["units"].reindex(w.index).sort_index().ffill().fillna(0.0)
    src = gated_sources.reindex(w.index).sort_index() if gated_sources is not None else None
    # 来源不 ffill 空白：用决策日当天；无 bar 用前值
    if src is not None:
        src = src.ffill()

    all_days = list(w.index)
    rows = []
    for day in sessions:
        if day not in w.index:
            continue
        i = all_days.index(day)
        if i == 0:
            continue
        prev = all_days[i - 1]
        # 对美股日历：前一「会话」用 sessions 里的前一天更直观
        prev_session_i = spy_days.index(day) if day in spy_days else None
        if prev_session_i is not None and prev_session_i > 0:
            prev = spy_days[prev_session_i - 1]
            if prev not in w.index:
                # 找 <= prev 的最后一日
                cand = w.index[w.index <= prev]
                if len(cand) == 0:
                    continue
                prev = cand[-1]
        for tname, g in groups:
            if tname not in w.columns:
                continue
            a = float(w.at[prev, tname]) if pd.notna(w.at[prev, tname]) else 0.0
            b = float(w.at[day, tname]) if pd.notna(w.at[day, tname]) else 0.0
            u0 = float(u.at[prev, tname]) if tname in u.columns and prev in u.index and pd.notna(u.at[prev, tname]) else 0.0
            u1 = float(u.at[day, tname]) if tname in u.columns and day in u.index and pd.notna(u.at[day, tname]) else 0.0
            # regime 清空后权重为 0，单位也视为 0
            if abs(b) < 1e-15:
                u1 = 0.0
            if abs(a) < 1e-15:
                u0 = 0.0
            d0 = DIR_LABEL[int(np.sign(a))] if abs(a) > 1e-15 else "flat"
            d1 = DIR_LABEL[int(np.sign(b))] if abs(b) > 1e-15 else "flat"
            units_changed = abs(u1 - u0) >= 0.5
            dir_changed = d0 != d1
            # 同向同单位的权重漂移多半是市值/权益变动，不当作调仓
            if not (units_changed or dir_changed):
                continue
            if d0 == "flat" and d1 != "flat":
                action = "开仓"
            elif d0 != "flat" and d1 == "flat":
                action = "平仓"
            elif d0 != d1:
                action = "反手"
            elif units_changed and u1 > u0:
                action = "加仓"
            elif units_changed and u1 < u0:
                action = "减仓"
            else:
                action = "调整"
            s0 = ""
            s1 = ""
            if src is not None and tname in src.columns:
                s0 = src.at[prev, tname] if prev in src.index and pd.notna(src.at[prev, tname]) else ""
                s1 = src.at[day, tname] if day in src.index and pd.notna(src.at[day, tname]) else ""
            rows.append(
                {
                    "日期": pd.Timestamp(day).date().isoformat(),
                    "标的": tname,
                    "分组": g,
                    "动作": action,
                    "原方向": d0,
                    "新方向": d1,
                    "原权重": a,
                    "新权重": b,
                    "原单位": int(round(u0)),
                    "新单位": int(round(u1)),
                    "原来源": s0 if s0 else "",
                    "新来源": s1 if s1 else "",
                }
            )
    return pd.DataFrame(rows)



def pnl_from_weights(weight_frame, books, tickers=None, cost_bps=0.0):
    """叠加后权重的组合日收益。

    权重已是权益占比，各腿贡献求和（不再等权平均）。
    无 bar 日向前填权重（仓位隔夜仍持有）；收益用该品种自身日历的 pct_change，
    再对齐到组合日历，避免把缺失日填成 0 收益。
    """
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    cal = weight_frame.index
    pnls = {}
    for name in names:
        if name not in weight_frame.columns:
            continue
        close = books[name]["daily"]["Close"].astype(float)
        close.index = pd.to_datetime(close.index).tz_localize(None)
        native_ret = close.pct_change()
        asset_return = native_ret.reindex(cal)
        weight = weight_frame[name].ffill()
        pnls[name] = daily_pnl(weight, asset_return, cost_bps)
    if not pnls:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(pnls).sort_index()
    return frame.sum(axis=1, min_count=1)


def slice_nav(returns, spy_close, trading_days=252):
    if returns is None or returns.empty:
        return pd.DataFrame()
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()
    tail = r.iloc[-trading_days:]
    nav = (1.0 + tail).cumprod()
    # 起点归一
    nav = nav / nav.iloc[0]
    spy = spy_close.reindex(tail.index).astype(float)
    spy_ret = spy.pct_change()
    # 与组合同一天起点：首日净值 1，之后累乘
    spy_nav = (1.0 + spy_ret.fillna(0.0)).cumprod()
    if spy.notna().any():
        # 更干净：用价格比
        first = spy.loc[spy.notna()].iloc[0]
        spy_nav = spy / float(first)
    out = pd.DataFrame(
        {
            "日期": tail.index,
            "净值": nav.to_numpy(dtype=float),
            "SPY": spy_nav.reindex(tail.index).to_numpy(dtype=float),
        }
    )
    return out


def equal_weight_snapshot_weights(books, day, tickers=None, sleeves=None, grace_days=5):
    """未 sizing 的等权组合权重，便于对照。

    与日报习惯一致：袖子数固定为 sleeves（默认 N_SLEEVES）；外汇若当日无 bar，
    在 grace_days 内用最近一根的方向，避免把缺失日当成新信号的同时仍占一份。
    """
    names = list(tickers) if tickers is not None else list(TICKERS_14)
    day = pd.Timestamp(day)
    n_s = int(sleeves) if sleeves is not None else N_SLEEVES
    dirs = {}
    for tname in names:
        b = books[tname]
        i = None
        if day in b["loc"]:
            i = b["loc"][day]
        else:
            # grace：最近一根
            prior = [ts for ts in b["index"] if ts <= day]
            if prior and (day - prior[-1]).days <= grace_days:
                i = b["loc"][prior[-1]]
        if i is None:
            continue
        w = b["momo_weight"][i]
        if np.isfinite(w):
            dirs[tname] = float(np.sign(w))
    if not dirs or n_s <= 0:
        return {}
    return {tname: dirs[tname] / n_s for tname in dirs}
