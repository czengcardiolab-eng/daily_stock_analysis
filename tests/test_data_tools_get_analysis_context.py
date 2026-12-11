# -*- coding: utf-8 -*-
"""
Tests for the P2 daily-bars source label (scheme 2, read-boundary mapping).

Covers:
- _short_source_label: trailing ``Fetcher`` suffix stripping, ``realtime:``
  prefix preservation, empty input -> None, plain labels unchanged.
- _handle_get_analysis_context: top-level ``daily_bars_source`` promotion
  while the stored ``today["data_source"]`` value passes through unchanged.
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent.tools.data_tools import (
    _handle_get_analysis_context,
    _short_source_label,
)


class TestShortSourceLabel(unittest.TestCase):
    def test_strips_trailing_fetcher_suffix(self) -> None:
        self.assertEqual(_short_source_label("AlpacaFetcher"), "Alpaca")
        self.assertEqual(_short_source_label("YfinanceFetcher"), "Yfinance")

    def test_preserves_realtime_prefix_while_stripping_tail(self) -> None:
        self.assertEqual(
            _short_source_label("realtime:AlpacaFetcher"), "realtime:Alpaca"
        )

    def test_empty_returns_none(self) -> None:
        self.assertIsNone(_short_source_label(""))
        self.assertIsNone(_short_source_label("   "))
        self.assertIsNone(_short_source_label(None))

    def test_plain_label_unchanged(self) -> None:
        self.assertEqual(_short_source_label("Alpaca"), "Alpaca")
        self.assertEqual(_short_source_label("volume_profile"), "volume_profile")


class _DummyDB:
    def __init__(self, context):
        self._context = context

    def get_analysis_context(self, _stock_code: str):
        return self._context


class TestGetAnalysisContextDailySource(unittest.TestCase):
    def test_promotes_daily_bars_source_and_keeps_stored_value(self) -> None:
        context = {
            "today": {
                "date": "2026-12-07",
                "close": 724.57,
                "data_source": "AlpacaFetcher",
            },
            "yesterday": {
                "date": "2026-12-04",
                "close": 721.14,
                "data_source": "AlpacaFetcher",
            },
        }
        db = _DummyDB(context)
        with patch("src.agent.tools.data_tools._get_db", return_value=db):
            result = _handle_get_analysis_context("SPY")

        self.assertEqual(result["daily_bars_source"], "Alpaca")
        # Invariant: the stored class-name value passes through untouched.
        self.assertEqual(result["today"]["data_source"], "AlpacaFetcher")
        self.assertEqual(result["yesterday"]["data_source"], "AlpacaFetcher")

    def test_no_top_level_field_when_today_has_no_data_source(self) -> None:
        context = {
            "today": {"date": "2026-12-07", "close": 724.57},
            "yesterday": {"date": "2026-12-04", "close": 721.14},
        }
        db = _DummyDB(context)
        with patch("src.agent.tools.data_tools._get_db", return_value=db):
            result = _handle_get_analysis_context("SPY")

        self.assertNotIn("daily_bars_source", result)
        self.assertEqual(result["today"]["close"], 724.57)


if __name__ == "__main__":
    unittest.main()
