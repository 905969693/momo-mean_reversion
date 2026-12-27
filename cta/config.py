"""写死的规则。这一版不做参数搜索。"""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

def _tv_root():
    """本地用 tradingview 项目；自动发现同级目录或远程 /workspace/tradingview-like。"""
    env = os.environ.get("CTA_TV_ROOT")
    if env:
        return Path(env)
    for candidate in (
        _REPO.parent / "tradingview-like",
        Path("/Users/yanyunfeng/文稿/tradingview"),
        Path("/workspace/tradingview-like"),
    ):
        if (candidate / "tradingview_realization_v2.py").is_file():
            return candidate
    return Path("/Users/yanyunfeng/文稿/tradingview")

TV_ROOT = _tv_root()
_LOCAL_TV = TV_ROOT / "cache"
_env = os.environ.get("CTA_CACHE_DIR")
if _env:
    CACHE_DIR = Path(_env)
elif _LOCAL_TV.is_dir():
    # 日线和 fixed_presets.json 与 tradingview 看板共用这一份。
    CACHE_DIR = _LOCAL_TV
else:
    CACHE_DIR = _REPO / "cache"
PERIOD_CANDIDATES = ("2y", "5y", "10y", "max")

TICKERS = [
    "SPY",
    "EEM",
    "KBE",
    "TLT",
    "GLD",
    "USDJPY=X",
    "USO",
]

# 约 3 个月、1 年。两档符号取平均。去掉 21 日是为了少换手。
LOOKBACKS = (63, 252)
VOL_SPAN = 32
TARGET_VOL = 0.15
WEIGHT_CAP = 2.0
ANNUALIZATION = 252

# 与现有趋势分区一致：均线 200，ADX 14，强趋势阈值 25。
MA_N = 200
ADX_N = 14
ADX_TH = 25.0

COST_BPS = (0.0, 5.0)
WEEKLY_RULE = "W-FRI"

FORECAST_TSMOM = "时间序列动量"
FORECAST_REGIME = "均线ADX"
FORECASTS = (FORECAST_TSMOM, FORECAST_REGIME)
