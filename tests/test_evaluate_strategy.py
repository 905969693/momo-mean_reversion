"""测试 evaluate_strategy.py 的自然年年化、三条线打分与 70/30 组合边际贡献计算。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_strategy import compute_metrics, evaluate_against_spy, format_markdown_report  # noqa: E402


def test_evaluate_against_spy_three_rules_and_satellite_blend():
    dates = pd.bdate_range("2020-01-02", periods=504)
    # SPY steady upward with a dip
    spy_rets = np.full(len(dates), 0.0005)
    spy_rets[100:130] = -0.01
    spy_nav = pd.Series(np.cumprod(1.0 + spy_rets), index=dates)

    # Uncorrelated/defensive satellite that gains during SPY dip
    sat_rets = np.full(len(dates), 0.0002)
    sat_rets[100:130] = 0.008
    sat_nav = pd.Series(np.cumprod(1.0 + sat_rets), index=dates)

    summary, yearly = evaluate_against_spy({"Satellite": sat_nav}, spy_nav)
    row = summary.set_index("策略").loc["Satellite"]
    spy_row = summary.set_index("策略").loc["SPY 买入持有（基准）"]

    assert row["回撤<SPY"] == "PASS"
    assert row["对SPY相关性"] < 0.0
    assert row["70/30组合夏普"] > spy_row["夏普"]
    assert row["70/30组合回撤"] > spy_row["最大回撤"]
    assert "低相关" in row["基准适用性提示"]
    md = format_markdown_report(summary, yearly)
    assert "Satellite" in md
    assert "SPY 买入持有（基准）" in md


def test_compute_metrics_calendar_year_consistency():
    # Exact 1 calendar year from 2024-01-01 to 2025-01-01 doubling => ~100% CAGR regardless of bar density
    daily_idx = pd.date_range("2024-01-01", "2025-01-01", freq="D")
    bday_idx = pd.bdate_range("2024-01-01", "2025-01-01")
    s_daily = pd.Series(np.geomspace(1.0, 2.0, len(daily_idx)), index=daily_idx)
    s_bday = pd.Series(np.geomspace(1.0, 2.0, len(bday_idx)), index=bday_idx)
    m1 = compute_metrics(s_daily)
    m2 = compute_metrics(s_bday)
    assert m1["cagr"] == pytest.approx(1.0, rel=1e-2)
    assert m2["cagr"] == pytest.approx(1.0, rel=1e-2)
