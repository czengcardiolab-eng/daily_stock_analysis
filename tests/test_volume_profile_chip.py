# -*- coding: utf-8 -*-
"""Tests for the US Volume Profile chip distribution approximation.

美股没有 A 股 CYQ 那样的官方筹码数据：Volume Profile 用最近 120 个
交易日的日线成交量按价格区间汇总，近似筹码集中价位，填充同一份
ChipDistribution 结构。
"""

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from data_provider.alpaca_fetcher import AlpacaFetcher
from data_provider.base import DataFetcherManager, _is_meaningful_chip_distribution
from data_provider.realtime_types import ChipDistribution, get_chip_circuit_breaker
from data_provider.volume_profile import (
    VOLUME_PROFILE_MIN_BARS,
    compute_volume_profile_chip,
)
from data_provider.yfinance_fetcher import YfinanceFetcher


def _bars(prices, volumes, start="2026-09-01"):
    """Deterministic daily bars; each day's [low, high] brackets `price`."""
    dates = pd.date_range(start=start, periods=len(prices), freq="B")
    rows = []
    for date, price, vol in zip(dates, prices, volumes):
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "open": price * 0.999,
                "high": price * 1.01,
                "low": price * 0.99,
                "close": price,
                "volume": vol,
                "amount": price * vol,
                "pct_chg": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_rising_market_profit_ratio_near_one():
    prices = [100 + i for i in range(120)]
    chip = compute_volume_profile_chip("SPY", _bars(prices, [1000] * 120), current_price=220.0)
    assert chip is not None
    assert chip.source == "volume_profile"
    assert chip.profit_ratio > 0.95
    assert chip.avg_cost < 220.0
    assert chip.cost_90_low < chip.cost_90_high
    assert 0 <= chip.concentration_70 <= chip.concentration_90 < 1.0


def test_falling_market_profit_ratio_near_zero():
    prices = [220 - i for i in range(120)]
    chip = compute_volume_profile_chip("SPY", _bars(prices, [1000] * 120), current_price=100.0)
    assert chip is not None
    assert chip.profit_ratio < 0.05
    assert chip.avg_cost > 100.0


def test_flat_market_zero_concentration():
    # Truly flat bars (high == low == close): all chips sit at one price.
    dates = pd.date_range(start="2026-09-01", periods=120, freq="B")
    bars = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": [100.0] * 120,
            "high": [100.0] * 120,
            "low": [100.0] * 120,
            "close": [100.0] * 120,
            "volume": [1000] * 120,
            "amount": [100000.0] * 120,
            "pct_chg": [0.0] * 120,
        }
    )
    chip = compute_volume_profile_chip("SPY", bars)
    assert chip is not None
    assert chip.avg_cost == 100.0
    assert chip.profit_ratio == 1.0
    assert chip.concentration_90 == 0.0
    assert chip.concentration_70 == 0.0


def test_concentrated_volume_small_concentration():
    prices = [100.0] * 100 + [80.0 + i for i in range(20)]
    volumes = [100000] * 100 + [10] * 20
    chip = compute_volume_profile_chip("SPY", _bars(prices, volumes), current_price=100.0)
    assert chip is not None
    assert chip.concentration_90 < 0.10
    assert chip.cost_90_low <= 100.0 <= chip.cost_90_high


def test_bad_bars_return_none():
    assert compute_volume_profile_chip("SPY", pd.DataFrame()) is None
    assert compute_volume_profile_chip("SPY", _bars([100.0] * 120, [1000] * 120).drop(columns=["volume"])) is None
    assert compute_volume_profile_chip("SPY", _bars([100.0] * 5, [1000] * 5)) is None
    assert compute_volume_profile_chip("SPY", _bars([100.0] * 120, [0] * 120)) is None


def test_result_passes_meaningful_check():
    prices = [100 + i for i in range(120)]
    chip = compute_volume_profile_chip("SPY", _bars(prices, [1000] * 120), current_price=220.0)
    assert chip is not None
    assert _is_meaningful_chip_distribution(chip) is True
    assert isinstance(chip, ChipDistribution)


def test_min_bars_boundary():
    bars = _bars([100.0 + i for i in range(VOLUME_PROFILE_MIN_BARS)], [1000] * VOLUME_PROFILE_MIN_BARS)
    assert compute_volume_profile_chip("SPY", bars) is not None


def test_yfinance_fetcher_returns_volume_profile_for_us_stock():
    fetcher = YfinanceFetcher()
    bars = _bars([100 + i for i in range(120)], [1000] * 120)
    fetcher.get_daily_data = lambda code, days=120: bars
    chip = fetcher.get_chip_distribution("SPY")
    assert chip is not None
    assert chip.source == "volume_profile"
    assert chip.code == "SPY"
    assert fetcher.get_chip_distribution("600519") is None


def test_alpaca_fetcher_returns_volume_profile_for_us_stock():
    fetcher = AlpacaFetcher()
    bars = _bars([100 + i for i in range(120)], [1000] * 120)
    fetcher.get_daily_data = lambda code, days=120: bars
    chip = fetcher.get_chip_distribution("SPY")
    assert chip is not None
    assert chip.source == "volume_profile"
    assert fetcher.get_chip_distribution("600519") is None


class _NoneChipFetcher:
    name = "NoneFetcher"
    priority = 0

    def get_chip_distribution(self, stock_code: str):
        return None


def test_manager_dispatch_returns_volume_profile_chip_for_us_stock():
    get_chip_circuit_breaker().reset()
    fetcher = YfinanceFetcher()
    bars = _bars([100 + i for i in range(120)], [1000] * 120)
    fetcher.get_daily_data = lambda code, days=120: bars
    manager = DataFetcherManager(fetchers=[_NoneChipFetcher(), fetcher])
    with patch("src.config.get_config", return_value=SimpleNamespace(enable_chip_distribution=True)):
        chip = manager.get_chip_distribution("SPY")
    assert chip is not None
    assert chip.source == "volume_profile"
    assert _is_meaningful_chip_distribution(chip) is True
