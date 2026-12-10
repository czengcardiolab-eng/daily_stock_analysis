# -*- coding: utf-8 -*-
"""v2: A1 bars-403 feed-retry. Calls the REAL _fetch_raw_data with its real
signature (stock_code, start_date, end_date); only the HTTP layer (_get) is
mocked. The bars payload uses the real shape {"bars": {symbol: [...]}}.

Insert as a new test file in tests/. Run:
    python -m pytest tests/test_alpaca_fetcher_feed_retry.py -m "not network"
"""

from unittest.mock import patch

import pytest

from data_provider.alpaca_fetcher import AlpacaFetcher
from data_provider.base import DataFetchError


def _bars_payload(symbol, n=2):
    return {"bars": {symbol.upper(): [
        {"t": f"2026-12-0{i}T00:00:00Z", "o": 100, "h": 101,
         "l": 99, "c": 100, "v": 1000} for i in range(1, n + 1)
    ]}}


def _make_fetcher():
    f = AlpacaFetcher.__new__(AlpacaFetcher)
    f._api_key_id = "test"
    f._api_secret_key = "test"
    return f


def test_403_retries_once_without_feed():
    f = _make_fetcher()
    calls = []

    def fake_get(path, params):
        calls.append(dict(params))
        if len(calls) == 1:
            raise DataFetchError("[Alpaca] HTTP 403 for /v2/stocks/bars")
        return _bars_payload("SPY")

    with patch.object(f, "_get", side_effect=fake_get):
        df = f._fetch_raw_data("SPY", "2026-01-01", "2026-04-01")
    assert len(calls) == 2
    assert "feed" in calls[0]            # first attempt carries feed=sip
    assert "feed" not in calls[1]        # retry drops feed
    assert not df.empty


def test_double_403_still_raises():
    f = _make_fetcher()
    calls = []

    def fake_get(path, params):
        calls.append(dict(params))
        raise DataFetchError("[Alpaca] HTTP 403 for /v2/stocks/bars")

    with patch.object(f, "_get", side_effect=fake_get):
        with pytest.raises(DataFetchError):
            f._fetch_raw_data("SPY", "2026-01-01", "2026-04-01")
    assert len(calls) == 2  # retried exactly once, then propagated


def test_non_403_no_retry():
    f = _make_fetcher()
    calls = []

    def fake_get(path, params):
        calls.append(dict(params))
        raise DataFetchError("[Alpaca] HTTP 500 for /v2/stocks/bars")

    with patch.object(f, "_get", side_effect=fake_get):
        with pytest.raises(DataFetchError):
            f._fetch_raw_data("SPY", "2026-01-01", "2026-04-01")
    assert len(calls) == 1


def test_retry_log_contains_symbol(caplog):
    f = _make_fetcher()
    calls = []

    def fake_get(path, params):
        calls.append(1)
        if len(calls) == 1:
            raise DataFetchError("[Alpaca] HTTP 403 for /v2/stocks/bars")
        return _bars_payload("QQQ")

    with patch.object(f, "_get", side_effect=fake_get):
        with caplog.at_level("WARNING"):
            f._fetch_raw_data("QQQ", "2026-01-01", "2026-04-01")
    assert any("QQQ" in rec.message for rec in caplog.records)
