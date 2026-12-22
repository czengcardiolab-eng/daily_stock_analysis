# -*- coding: utf-8 -*-
"""Tests for the Massive 5-minute-bar Volume Profile chip distribution.

离线测试：mock 取数层，不访问网络、不消耗 Massive 免费额度。
口径：美东 09:30-17:00（含开盘/收盘集合竞价与延迟汇报成交），
每根 5 分钟 bar 的量按均价入价格桶；不可用时回退日线版。
"""

import os
from datetime import datetime, timedelta
from unittest.mock import patch
from zoneinfo import ZoneInfo

from data_provider import massive_volume_profile as mvp

ET = ZoneInfo("America/New_York")


def _bar(dt_et, price, volume):
    return {
        "t": int(dt_et.timestamp() * 1000),
        "o": price, "h": price * 1.001, "l": price * 0.999, "c": price,
        "v": volume, "vw": price, "n": 100,
    }


def _fake_bars(days=60, base_price=100.0):
    """Deterministic bars: each trading day 09:30 / 12:00 / 16:05 bars.

    16:05 bar carries the closing-auction style volume; a 08:00 premarket
    bar and an 18:00 after-hours bar must be excluded by the window.
    """
    bars = []
    day = datetime(2026, 9, 1, tzinfo=ET)
    added = 0
    while added < days:
        if day.weekday() < 5:
            price = base_price + added * 0.1
            bars.append(_bar(day.replace(hour=8, minute=0), price, 999999))
            bars.append(_bar(day.replace(hour=9, minute=30), price, 1000))
            bars.append(_bar(day.replace(hour=12, minute=0), price, 2000))
            bars.append(_bar(day.replace(hour=16, minute=5), price, 3000))
            bars.append(_bar(day.replace(hour=18, minute=0), price, 999999))
            added += 1
        day += timedelta(days=1)
    return bars


def test_no_api_key_returns_none():
    with patch.dict(os.environ, {}, clear=True):
        assert mvp.try_massive_chip("SPY") is None


def test_session_window_includes_closing_auction_excludes_extended():
    points, lo, hi, current, date_str, n_days = mvp._session_points(_fake_bars())
    assert n_days == 60
    # Per day only 09:30 + 12:00 + 16:05 bars count: 6000 shares/day.
    assert sum(v for _, v in points) == 60 * 6000
    assert lo < hi
    assert current > 100.0
    assert date_str


def test_try_massive_chip_computes_chip():
    with patch.dict(os.environ, {"MASSIVE_API_KEY": "test-key"}), \
            patch.object(mvp, "_fetch_5m_bars", return_value=_fake_bars()), \
            patch.object(mvp, "MASSIVE_MIN_CALL_INTERVAL_SEC", 0):
        chip = mvp.try_massive_chip("SPY")
    assert chip is not None
    assert chip.source == "volume_profile_massive_5m"
    assert 0.0 <= chip.profit_ratio <= 1.0
    assert chip.avg_cost > 100.0
    assert chip.cost_90_low < chip.cost_90_high
    assert chip.concentration_90 >= 0.0


def test_fetch_failure_falls_back_to_none():
    import urllib.error
    with patch.dict(os.environ, {"MASSIVE_API_KEY": "test-key"}), \
            patch.object(mvp, "_fetch_5m_bars",
                         side_effect=urllib.error.URLError("boom")), \
            patch.object(mvp, "MASSIVE_MIN_CALL_INTERVAL_SEC", 0):
        assert mvp.try_massive_chip("SPY") is None


def test_insufficient_days_falls_back_to_none():
    with patch.dict(os.environ, {"MASSIVE_API_KEY": "test-key"}), \
            patch.object(mvp, "_fetch_5m_bars", return_value=_fake_bars(days=5)), \
            patch.object(mvp, "MASSIVE_MIN_CALL_INTERVAL_SEC", 0):
        assert mvp.try_massive_chip("SPY") is None
