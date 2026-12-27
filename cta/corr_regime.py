"""CTA 最外层的相关体制叠加。

冻结规则（参数不可改）：四资产相关速度 Z > 1.25，且 SPY 收盘严格低于
其 30 日均线时，收盘信号为 risk off。信号在 t 日收盘确认。

cta.backtest.daily_pnl 已经对权重做了 shift(1)：t 日收盘权重赚 t→t+1 的收益
（盈亏记在 t+1）。因此这里把未再滞后的收盘信号 signal_cash 直接作用在 t 日
收盘的品种仓位上。不要再套用 applied_cash，否则会晚一天才清空。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _resolve_spy_z_src() -> Path:
    env = os.environ.get("SPY_Z_SRC")
    if env:
        return Path(env)
    for candidate in (
        ROOT.parent / "spy-z125-sma30" / "src",
        Path("/workspace/spy-z125-sma30/src"),
    ):
        if (candidate / "spy_z125_sma30").is_dir():
            return candidate
    return Path("/workspace/spy-z125-sma30/src")


SPY_Z_SRC = _resolve_spy_z_src()
if str(SPY_Z_SRC) not in sys.path:
    sys.path.insert(0, str(SPY_Z_SRC))

from spy_z125_sma30.constants import (  # noqa: E402
    BASKET,
    OFFICIAL_CACHE_PATHS,
    YFINANCE_TICKERS,
)
from spy_z125_sma30.data import load_close_csv  # noqa: E402
from spy_z125_sma30.rule import compute_rule  # noqa: E402
from spy_z125_sma30.signal import latest_signal  # noqa: E402

# 用户给定的 long risk 名单（2026-12-27：IAT 换为 KRE，加入 EWJ）。目前没有 short risk，空头一律不因本层清空。
LONG_RISK = ("EWY", "KBE", "LQD", "KRE", "EWJ", "SPY", "SOXX", "GLD", "SLV")
SHORT_RISK = ()
SOURCE_LABEL = "corr regime"
NEEDED = (*BASKET, "BIL")
LOCAL_CACHE = ROOT / "cache" / "corr_regime"


def _official_path(name: str) -> Path:
    return Path(OFFICIAL_CACHE_PATHS[name]).resolve()


def _assert_not_official(path: Path) -> None:
    official = {_official_path(name) for name in NEEDED}
    if path.resolve() in official:
        raise RuntimeError(f"拒绝覆盖正式缓存: {path}")


def _load_series(path: Path, name: str) -> pd.Series:
    series = load_close_csv(path, name)
    series.index = pd.to_datetime(series.index).tz_localize(None)
    return pd.to_numeric(series, errors="coerce").sort_index().rename(name)


def _tv_close(name: str) -> pd.Series | None:
    """从 tradingview 共享缓存读收盘，只读，不写回。"""
    if name not in {"SPY", "TLT", "GLD"}:
        return None
    try:
        from cta.config import CACHE_DIR
        from cta.data import select_daily
    except Exception:
        return None
    try:
        daily, _period, _path = select_daily(name, cache_dir=CACHE_DIR)
    except FileNotFoundError:
        return None
    close = pd.to_numeric(daily["Close"], errors="coerce").dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index().rename(name)


def _local_close(name: str) -> pd.Series | None:
    path = LOCAL_CACHE / f"{name}_max.csv"
    if not path.is_file():
        return None
    return _load_series(path, name)


def _append_newer(base: pd.Series | None, ext: pd.Series | None) -> pd.Series | None:
    """保留 base 的全部历史，只拼接严格更晚的日期。

    若官方最后一日也出现在 ext 里，用该日收盘把随后价格接到官方水平上，
    避免复权口径不一致造成拼接日出现虚假收益。
    """
    if base is None:
        if ext is None:
            return None
        cleaned = pd.to_numeric(ext, errors="coerce").dropna().sort_index()
        return cleaned if not cleaned.empty else None
    base = pd.to_numeric(base, errors="coerce").dropna().sort_index()
    if ext is None:
        return base
    ext = pd.to_numeric(ext, errors="coerce").dropna().sort_index()
    if ext.empty or base.empty:
        return base if not base.empty else ext
    last = base.index[-1]
    tail = ext.loc[ext.index > last]
    if tail.empty:
        return base
    if last in ext.index and float(ext.loc[last]) != 0:
        tail = tail * (float(base.loc[last]) / float(ext.loc[last]))
    out = pd.concat([base, tail])
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out.rename(base.name)


def _download_close(name: str) -> pd.Series:
    import yfinance as yf

    ticker = YFINANCE_TICKERS[name]
    hist = yf.download(
        ticker,
        period="max",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if hist is None or hist.empty:
        raise RuntimeError(f"yfinance 没有 {ticker}（{name}）的数据")
    if isinstance(hist.columns, pd.MultiIndex):
        close = hist["Close"].iloc[:, 0] if hist["Close"].ndim == 2 else hist["Close"]
    else:
        close = hist["Close"]
    close = pd.to_numeric(close, errors="coerce")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index().rename(name)


def _write_local(name: str, series: pd.Series) -> Path:
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
    path = (LOCAL_CACHE / f"{name}_max.csv").resolve()
    _assert_not_official(path)
    series.dropna().sort_index().rename("Close").to_frame().to_csv(
        path, index_label="Date"
    )
    return path


def load_regime_prices(refresh_tail: bool = True) -> pd.DataFrame:
    """先读正式只读缓存（存在时），再合并本地/共享缓存，必要时补尾并写入 CTA 本地缓存。"""
    frames: dict[str, pd.Series] = {}
    official_ends: dict[str, pd.Timestamp | None] = {}
    for name in NEEDED:
        off_path = _official_path(name)
        series: pd.Series | None = None
        if off_path.is_file():
            official = _load_series(off_path, name)
            official_ends[name] = official.dropna().index[-1]
            series = official
        else:
            official_ends[name] = None
        series = _append_newer(series, _local_close(name))
        series = _append_newer(series, _tv_close(name))
        if series is not None and not series.empty:
            frames[name] = series.rename(name)
    if refresh_tail:
        target = max((s.index[-1] for s in frames.values()), default=None)
        for name in NEEDED:
            series = frames.get(name)
            off_end = official_ends[name]
            if (
                series is not None
                and target is not None
                and series.index[-1] >= target
                and (off_end is None or series.index[-1] > off_end)
            ):
                continue
            try:
                downloaded = _download_close(name)
                merged = _append_newer(series, downloaded)
                if merged is not None and not merged.empty:
                    frames[name] = merged.rename(name)
            except Exception:
                pass
    missing = [name for name in BASKET if name not in frames]
    if missing:
        raise FileNotFoundError(f"缺少相关体制篮子价格缓存：{', '.join(missing)}")
    for name, series in frames.items():
        off_end = official_ends[name]
        if off_end is None or series.index[-1] > off_end:
            _write_local(name, series)
    return pd.concat(frames, axis=1, sort=False).sort_index()


def load_regime_daily(refresh_tail: bool = True) -> pd.DataFrame:
    """完整历史的冻结规则日序列，含窗口开始之前的预热。"""
    prices = load_regime_prices(refresh_tail=refresh_tail)
    return compute_rule(prices)


def build_engine_regime(
    regime_daily: pd.DataFrame,
    dates,
    long_risk=LONG_RISK,
    short_risk=SHORT_RISK,
) -> dict:
    """构造传入 Position-Sizing engine.simulate() 的内置 regime 字典。

    使用未移位的收盘信号 signal_cash 映到组合联合日历（外汇独有日沿用最近已确认收盘状态），
    使 t 日收盘确认 risk off 后于 t 日收盘平多，t→t+1 无多头收益，不产生双倍滞后。
    """
    sig = pd.Series(regime_daily["signal_cash"]).copy()
    sig.index = pd.to_datetime(sig.index).tz_localize(None)
    sig = sig.eq(True)
    union = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(None).sort_values().unique()
    mapped = sig.reindex(sig.index.union(union)).sort_index().ffill()
    signal_union = mapped.reindex(union).fillna(False).astype(bool)
    signal_union.name = "signal_cash"
    return {
        "signal_union": signal_union,
        "long_risk": tuple(long_risk),
        "short_risk": tuple(short_risk),
    }


def apply_overlay(weight_frame, source_frame, signal_cash, long_risk=LONG_RISK):
    """把未移位的 signal_cash 作用在 t 日收盘仓位上。

    risk off 且品种属于 long risk、仓位 > 0 时，把仓位改为 0（不是 NaN），
    来源改为「corr regime」。空头和空仓不动。名单外的品种一律不动。
    信号缺失的日期不干预。
    """
    gated = weight_frame.copy()
    sources = source_frame.copy() if source_frame is not None else None
    if gated.empty:
        return gated, sources
    signal = pd.Series(signal_cash).copy()
    signal.index = pd.to_datetime(signal.index)
    aligned = signal.reindex(gated.index)
    active = aligned.eq(True)
    for ticker in long_risk:
        if ticker not in gated.columns:
            continue
        flatten = active & (gated[ticker] > 0)
        if not flatten.any():
            continue
        gated.loc[flatten, ticker] = 0.0
        if sources is not None and ticker in sources.columns:
            sources.loc[flatten, ticker] = SOURCE_LABEL
    return gated, sources


def flattened_names(weight_frame, gated_frame, day, long_risk=LONG_RISK):
    """在 day 这一收盘，哪些 long risk 多头被本层清空。"""
    day = pd.Timestamp(day)
    names = []
    for ticker in long_risk:
        if ticker not in weight_frame.columns or ticker not in gated_frame.columns:
            continue
        raw = weight_frame[ticker]
        gated = gated_frame[ticker]
        if day not in raw.index or day not in gated.index:
            continue
        before = raw.loc[day]
        after = gated.loc[day]
        if pd.notna(before) and before > 0 and pd.notna(after) and after == 0:
            names.append(ticker)
    return names


def long_risk_longs(weight_frame, day, long_risk=LONG_RISK):
    day = pd.Timestamp(day)
    names = []
    for ticker in long_risk:
        if ticker not in weight_frame.columns or day not in weight_frame.index:
            continue
        value = weight_frame[ticker].loc[day]
        if pd.notna(value) and value > 0:
            names.append(ticker)
    return names


def regime_status(daily: pd.DataFrame) -> dict:
    status = latest_signal(daily)
    status["price_end"] = pd.Timestamp(daily.index[-1]).date().isoformat()
    formed = daily.index[daily["signal_cash"].notna()]
    status["signal_end"] = pd.Timestamp(formed[-1]).date().isoformat() if len(formed) else None
    return status
