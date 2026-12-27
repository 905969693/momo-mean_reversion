"""测试 sized_book 引擎内置 regime、外汇纯动量分组与杠杆告警。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cta.corr_regime import LONG_RISK, SOURCE_LABEL  # noqa: E402
from cta.mix_book import compute_sleeves  # noqa: E402
from cta.sized_book import (  # noqa: E402
    build_snapshot,
    engine_flattened_names,
    ensure_group_labels,
    leverage_summary,
    positions_to_frames,
    run_sizing,
)


def _synthetic_book(ticker, dates, closes, cta_dirs, n_val=2.0, group="股票"):
    c = np.asarray(closes, dtype=float)
    n = len(dates)
    return {
        "ticker": ticker,
        "group": group,
        "daily": pd.DataFrame(
            {"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c},
            index=dates,
        ),
        "index": dates,
        "open": c,
        "high": c + 0.5,
        "low": c - 0.5,
        "close": c,
        "n": np.full(n, float(n_val), dtype=float),
        "cta": np.asarray(cta_dirs, dtype=float),
        "div": np.zeros(n, dtype=float),
        "override_hold": np.full(n, 5, dtype=int),
        "override_label": np.full(n, None, dtype=object),
        "momo_weight": np.asarray(cta_dirs, dtype=float),
        "momo_source": np.full(n, "动量", dtype=object),
        "forecast": np.asarray(cta_dirs, dtype=float),
        "first_tradable_i": 0,
        "first_tradable": dates[0],
        "meta": {},
        "preset": None,
        "saved_long_only": None,
        "forced_long_only": None,
        "n_bars": n,
        "loc": {pd.Timestamp(ts): i for i, ts in enumerate(dates)},
    }


def test_ensure_group_labels_keeps_fx_as_fx():
    groups = dict(ensure_group_labels())
    assert groups["USDJPY=X"] == "外汇"
    assert groups["AUDUSD=X"] == "外汇"
    assert groups["KRE"] == "股票"
    assert groups["EWJ"] == "股票"
    assert groups["GLD"] == "商品"


def test_run_sizing_engine_regime_integration():
    dates = pd.bdate_range("2025-03-03", periods=6)
    closes = [100.0, 101.0, 102.0, 92.0, 93.0, 94.0]
    books = {
        "KRE": _synthetic_book("KRE", dates, closes, [1.0] * 6, group="股票"),
        "EWJ": _synthetic_book("EWJ", dates, closes, [1.0] * 6, group="股票"),
        "USO": _synthetic_book("USO", dates, closes, [1.0] * 6, group="商品"),
        "USDJPY=X": _synthetic_book("USDJPY=X", dates, closes, [1.0] * 6, group="外汇"),
    }
    regime_daily = pd.DataFrame(
        {"signal_cash": [False, False, True, True, False, False]},
        index=dates,
    )
    tickers = ["KRE", "EWJ", "USO", "USDJPY=X"]
    _, sim = run_sizing(
        books=books,
        tickers=tickers,
        regime_daily=regime_daily,
        use_corr_regime=True,
    )
    frames = positions_to_frames(sim, books, tickers)
    groups = [("KRE", "股票"), ("EWJ", "股票"), ("USO", "商品"), ("USDJPY=X", "外汇")]

    # Day 2 risk-off: KRE and EWJ flattened to 0 with source "corr regime"; USO & FX untouched
    flat_d2 = engine_flattened_names(frames, dates[2])
    assert "KRE" in flat_d2 and "EWJ" in flat_d2
    assert "USO" not in flat_d2 and "USDJPY=X" not in flat_d2

    snap_d2 = build_snapshot(frames, frames["weights"], frames["report_source"], dates[2], groups).set_index("标的")
    assert snap_d2.loc["KRE", "方向"] == "flat"
    assert snap_d2.loc["KRE", "单位"] == 0
    assert snap_d2.loc["KRE", "来源"] == SOURCE_LABEL
    assert snap_d2.loc["EWJ", "来源"] == SOURCE_LABEL
    assert snap_d2.loc["USO", "方向"] == "多"
    assert snap_d2.loc["USDJPY=X", "方向"] == "多"

    # Day 4 risk-off ends: KRE & EWJ re-enter cleanly at 1 unit (not jumping back to 2-3 units)
    snap_d4 = build_snapshot(frames, frames["weights"], frames["report_source"], dates[4], groups).set_index("标的")
    assert snap_d4.loc["KRE", "方向"] == "多"
    assert snap_d4.loc["KRE", "单位"] == 1
    assert snap_d4.loc["EWJ", "单位"] == 1


def test_leverage_summary_alerts():
    safe_snap = pd.DataFrame({"组合权重": [0.4, 0.3, -0.2]})
    safe = leverage_summary(safe_snap)
    assert safe["gross"] == pytest.approx(0.9)
    assert safe["abs_net"] == pytest.approx(0.5)
    assert safe["gross_alert"] is False
    assert safe["net_alert"] is False
    assert safe["alert_text"] is None

    high_snap = pd.DataFrame({"组合权重": [0.9, 0.8, -0.3]})
    high = leverage_summary(high_snap)
    assert high["gross"] == pytest.approx(2.0)
    assert high["abs_net"] == pytest.approx(1.4)
    assert high["gross_alert"] is True
    assert high["net_alert"] is True
    assert "杠杆告警" in high["alert_text"]
    assert "2.00x" in high["alert_text"]
    assert "1.40x" in high["alert_text"]


def test_mix_book_fx_uses_momentum_only():
    dates = pd.bdate_range("2023-01-02", periods=300)
    close = pd.Series(np.linspace(130.0, 155.0, len(dates)), index=dates)
    daily = pd.DataFrame(
        {"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close},
        index=dates,
    )
    presets = {"USDJPY=X": {"ticker": "USDJPY=X", "summary": "dummy"}}
    groups = {"USDJPY=X": "外汇"}
    w, s, _ = compute_sleeves({"USDJPY=X": daily}, presets, groups)
    assert presets["USDJPY=X"]["主方法"] == "仅动量（外汇）"
    valid_sources = set(s["USDJPY=X"].dropna().unique())
    assert valid_sources == {"动量"}
    assert (w["USDJPY=X"].dropna() > 0).all()
