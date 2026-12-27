"""锁定相关体制叠加的清空规则与滞后约定。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cta.backtest import daily_pnl
from cta.corr_regime import LONG_RISK, SOURCE_LABEL, apply_overlay
from cta.mix_book import portfolio_weights


def _frame(rows, columns):
    index = pd.DatetimeIndex(rows)
    weights = pd.DataFrame(index=index, columns=list(columns), dtype=float)
    sources = pd.DataFrame(index=index, columns=list(columns), dtype=object)
    for column, values in columns.items():
        weights[column] = values
        sources[column] = "动量"
    return weights, sources


def test_flatten_long_risk_longs_only_keeps_shorts():
    index = pd.bdate_range("2020-01-02", periods=4)
    weights, sources = _frame(
        index,
        {
            "SPY": [1.0, 1.0, 1.0, 1.0],
            "SLV": [-1.0, -1.0, -1.0, -1.0],
            "GLD": [0.0, 0.0, 1.0, 1.0],
        },
    )
    # 第 3 日（index[2]）收盘首次变为 risk off。
    signal = pd.Series([False, False, True, True], index=index)
    gated, gated_sources = apply_overlay(weights, sources, signal)

    assert gated.loc[index[0], "SPY"] == pytest.approx(1.0)
    assert gated.loc[index[1], "SPY"] == pytest.approx(1.0)
    assert gated.loc[index[2], "SPY"] == pytest.approx(0.0)
    assert gated.loc[index[3], "SPY"] == pytest.approx(0.0)
    # 同一 long risk 品种的空头保留。
    assert (gated["SLV"] == -1.0).all()
    # 空仓保持 0，不被改成缺失。
    assert gated.loc[index[0], "GLD"] == pytest.approx(0.0)
    assert gated.loc[index[2], "GLD"] == pytest.approx(0.0)
    assert gated_sources.loc[index[2], "SPY"] == SOURCE_LABEL
    assert gated_sources.loc[index[2], "SLV"] == "动量"
    # 未叠加前的权重不被修改。
    assert weights.loc[index[2], "SPY"] == pytest.approx(1.0)


def test_no_double_lag_on_daily_pnl():
    index = pd.bdate_range("2020-01-02", periods=5)
    weights, sources = _frame(index, {"SPY": [1.0, 1.0, 1.0, 1.0, 1.0]})
    # 信号在 t=index[2] 收盘首次打开。
    signal = pd.Series([False, False, True, True, False], index=index)
    rets = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=index)
    gated, _ = apply_overlay(weights, sources, signal)
    pnl = daily_pnl(gated["SPY"], rets, 0.0)

    t = index[2]
    t_next = index[3]
    # pnl[t] 仍用信号出现前的昨日权重。
    assert pnl.loc[t] == pytest.approx(1.0 * 0.03)
    # pnl[t+1] 用 t 收盘被清空后的权重 0。
    assert pnl.loc[t_next] == pytest.approx(0.0)
    # 若错误地再对 applied_cash 做一次 shift，清空会从 t+2 才开始。
    applied = signal.shift(1)
    wrongly, _ = apply_overlay(weights, sources, applied)
    wrong_pnl = daily_pnl(wrongly["SPY"], rets, 0.0)
    assert wrong_pnl.loc[t_next] == pytest.approx(0.04)
    assert gated.loc[t, "SPY"] == pytest.approx(0.0)
    assert wrongly.loc[t, "SPY"] == pytest.approx(1.0)


def test_non_listed_names_are_untouched():
    index = pd.bdate_range("2020-01-02", periods=3)
    weights, sources = _frame(
        index,
        {
            "USO": [1.0, 1.0, 1.0],
            "GSG": [1.0, 1.0, 1.0],
            "DBA": [-1.0, -1.0, -1.0],
            "USDJPY=X": [1.0, 1.0, 1.0],
            "AUDUSD=X": [-1.0, -1.0, -1.0],
            "SPY": [1.0, 1.0, 1.0],
        },
    )
    signal = pd.Series([True, True, True], index=index)
    gated, gated_sources = apply_overlay(weights, sources, signal)
    for ticker in ("USO", "GSG", "DBA", "USDJPY=X", "AUDUSD=X"):
        pd.testing.assert_series_equal(gated[ticker], weights[ticker])
        assert (gated_sources[ticker] == "动量").all()
    assert (gated["SPY"] == 0.0).all()
    assert (gated_sources["SPY"] == SOURCE_LABEL).all()


def test_zero_weight_keeps_slot_and_missing_signal_does_not_flatten():
    index = pd.bdate_range("2020-01-02", periods=3)
    weights, sources = _frame(
        index,
        {
            "SPY": [1.0, 1.0, 1.0],
            "USO": [1.0, 1.0, 1.0],
        },
    )
    signal = pd.Series([np.nan, True, False], index=index)
    gated, _ = apply_overlay(weights, sources, signal)
    assert gated.loc[index[0], "SPY"] == pytest.approx(1.0)
    assert gated.loc[index[1], "SPY"] == pytest.approx(0.0)
    assert gated.loc[index[2], "SPY"] == pytest.approx(1.0)
    port = portfolio_weights(gated)
    # 0 仍然占一份，USO 不会被重新放大到 1。
    assert port.loc[index[1], "USO"] == pytest.approx(0.5)
    assert port.loc[index[1], "SPY"] == pytest.approx(0.0)
    assert not gated.loc[index[1], "SPY"] is pd.NA
    assert pd.notna(gated.loc[index[1], "SPY"])


def test_long_risk_constant_matches_user_list():
    assert LONG_RISK == ("EWY", "KBE", "LQD", "KRE", "EWJ", "SPY", "SOXX", "GLD", "SLV")
    assert "IAT" not in LONG_RISK
    assert "KRE" in LONG_RISK
    assert "EWJ" in LONG_RISK


def test_build_engine_regime_preserves_unshifted_close_signal():
    from cta.corr_regime import build_engine_regime

    spy_days = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-06"])
    # Include an intermediate Sunday/holiday FX date (2025-01-05)
    union_days = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-05", "2025-01-06"])
    regime_daily = pd.DataFrame({"signal_cash": [False, True, False]}, index=spy_days)
    eng = build_engine_regime(regime_daily, union_days)
    sig = eng["signal_union"]
    assert bool(sig.loc[pd.Timestamp("2025-01-02")]) is False
    assert bool(sig.loc[pd.Timestamp("2025-01-03")]) is True
    # Holiday FX day inherits most recent confirmed close (2025-01-03 -> True)
    assert bool(sig.loc[pd.Timestamp("2025-01-05")]) is True
    assert bool(sig.loc[pd.Timestamp("2025-01-06")]) is False
    assert "KRE" in eng["long_risk"] and "EWJ" in eng["long_risk"]
