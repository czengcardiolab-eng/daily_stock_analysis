# -*- coding: utf-8 -*-
"""v2: D0-4 root fix — test the REAL LongbridgeFetcher._compute_volume_ratio
(no in-file stand-in). Only the Longbridge context (ctx) is mocked. The
signature is (self, symbol, today_volume); the numerator is now the last
COMPLETED daily bar (ordered[0]), denominator ordered[1:6].

Merge this class into the existing tests/test_longbridge*.py if one exists,
else deliver as a new file. Run:
    python -m pytest tests/test_longbridge_volume_ratio.py -m "not network"
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from data_provider.longbridge_fetcher import LongbridgeFetcher

# Period/AdjustType come from the Longbridge SDK inside the method. Provide a
# lightweight stand-in so this test does not need real SDK credentials.
_SDK_STUB = SimpleNamespace(
    Period=SimpleNamespace(Day=1),
    AdjustType=SimpleNamespace(NoAdjust=0),
)


def _patch_sdk():
    """Patch the SDK import used inside _compute_volume_ratio."""
    return patch.dict("sys.modules", {"longbridge": MagicMock(),
                                      "longbridge.openapi": _SDK_STUB})


def _candle(vol, ts=1700000000):
    return SimpleNamespace(volume=vol, timestamp=ts)


def _fetcher_with_candles(candles):
    f = LongbridgeFetcher.__new__(LongbridgeFetcher)
    f._ts_sort_key = lambda c: getattr(c, "timestamp", 0)
    ctx = SimpleNamespace(history_candlesticks_by_offset=lambda *args, **kw: candles)
    f._get_ctx = lambda: ctx
    return f


def test_premarket_partial_volume_not_used_as_numerator():
    """A quote's partial-day volume (e.g. 800) must NOT drive the ratio;
    the last completed bar (e.g. 1050) is the numerator -> ratio ~= 1.0."""
    candles = [_candle(1050, 100 - i) for i in range(6)]  # ordered[0]=1050, older ~1050
    f = _fetcher_with_candles(candles)
    with _patch_sdk():
        ratio = f._compute_volume_ratio("AAPL", 800)  # 800 is the partial quote volume
    assert ratio is not None
    assert 0.9 <= ratio <= 1.1  # ~1.0, not 800/1050 ~= 0.76 partial artifact


def test_no_daily_bars_returns_none():
    f = _fetcher_with_candles([])
    with _patch_sdk():
        assert f._compute_volume_ratio("AAPL", 1000) is None


def test_less_than_six_bars_returns_none():
    f = _fetcher_with_candles([_candle(1000, 100 - i) for i in range(5)])
    with _patch_sdk():
        assert f._compute_volume_ratio("AAPL", 1000) is None
