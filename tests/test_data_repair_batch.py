# -*- coding: utf-8 -*-
"""Regression tests for the 2026-12-14 data repair batch.

Covers: fundamental freshness/TTM/unit validation, 30-day major-event
news dimension, closed-market quote skip, daily volume-ratio magnitude.
"""
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_provider.yfinance_fundamental_adapter import YfinanceFundamentalAdapter


def _bundle(info, income_df):
    ticker = MagicMock()
    ticker.get_info.return_value = info
    ticker.quarterly_income_stmt = income_df
    ticker.quarterly_cashflow = pd.DataFrame()
    ticker.dividends = pd.Series(dtype=float)
    fake_yf = MagicMock()
    fake_yf.Ticker.return_value = ticker
    with patch.dict(sys.modules, {"yfinance": fake_yf}):
        return YfinanceFundamentalAdapter().get_fundamental_bundle("CRWD")


def _income(period, revenue, net):
    return pd.DataFrame(
        {pd.Timestamp(period): [revenue, net]},
        index=["Total Revenue", "Net Income"],
    )


class TestFundamentalValidation(unittest.TestCase):
    def test_stale_statement_flagged(self):
        old = (datetime.now(timezone.utc) - timedelta(days=200)).date().isoformat()
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(old, 1.0e9, 2.0e7),
        )
        report = result["earnings"]["financial_report"]
        self.assertTrue(report["is_stale"])
        self.assertGreater(report["report_age_days"], 150)

    def test_ttm_revenue_labelled_not_quarterly(self):
        recent = (datetime.now(timezone.utc) - timedelta(days=40)).date().isoformat()
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(recent, 3.9e9, 7.8e7),  # ~TTM, not one quarter
        )
        report = result["earnings"]["financial_report"]
        self.assertEqual(report["period_type"], "ttm_suspected")

    def test_net_profit_unit_error_nulled(self):
        recent = (datetime.now(timezone.utc) - timedelta(days=40)).date().isoformat()
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(recent, 1.0e9, 2.0e8),  # 10x: implied margin 20% vs 2%
        )
        report = result["earnings"]["financial_report"]
        self.assertIsNone(report["net_profit_parent"])

    def test_healthy_quarter_passes(self):
        recent = (datetime.now(timezone.utc) - timedelta(days=40)).date().isoformat()
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(recent, 1.0e9, 2.0e7),
        )
        report = result["earnings"]["financial_report"]
        self.assertFalse(report["is_stale"])
        self.assertEqual(report["period_type"], "quarterly")
        self.assertEqual(report["net_profit_parent"], 2.0e7)


class TestVolumeRatioMagnitude(unittest.TestCase):
    def test_partial_day_ratio_unavailable(self):
        from src.stock_analyzer import StockTrendAnalyzer, TrendAnalysisResult
        df = pd.DataFrame({
            "close": [100.0] * 6,
            "volume": [1_000_000] * 5 + [20_000],  # ratio 0.02 artifact
        })
        result = TrendAnalysisResult(code="TEST")
        StockTrendAnalyzer()._analyze_volume(df, result)
        self.assertEqual(result.volume_ratio_5d, 0.0)

    def test_normal_ratio_kept(self):
        from src.stock_analyzer import StockTrendAnalyzer, TrendAnalysisResult
        df = pd.DataFrame({
            "close": [100.0] * 6,
            "volume": [1_000_000] * 5 + [1_500_000],
        })
        result = TrendAnalysisResult(code="TEST")
        StockTrendAnalyzer()._analyze_volume(df, result)
        self.assertAlmostEqual(result.volume_ratio_5d, 1.5)


class TestMajorEventsDimension(unittest.TestCase):
    def test_major_events_30d_dimension_present(self):
        import inspect
        from src.search_service import SearchService
        src = inspect.getsource(SearchService.search_comprehensive_intel)
        self.assertIn("'major_events'", src)
        self.assertIn("'window_days': 30", src)
        self.assertIn("acquisition merger short seller", src)


class TestReviewFixes(unittest.TestCase):
    def _recent(self):
        return (datetime.now(timezone.utc) - timedelta(days=40)).date().isoformat()

    def test_statement_lag_flagged(self):  # M4
        recent = self._recent()
        mrq = int((datetime.now(timezone.utc) - timedelta(days=10)).timestamp())
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02,
             "mostRecentQuarter": mrq},
            _income(recent, 1.0e9, 2.0e7))
        report = result["earnings"]["financial_report"]
        self.assertTrue(report["is_stale"])
        self.assertTrue(report["stale_do_not_use"])  # M1
        self.assertTrue(any("statement_lag" in e for e in result["errors"]))

    def test_opposite_sign_unit_error_nulled(self):  # M3
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": -0.02},
            _income(self._recent(), 1.0e9, 2.0e9))  # implied margin 200%
        self.assertIsNone(
            result["earnings"]["financial_report"]["net_profit_parent"])

    def test_revenue_unit_too_small_nulled_by_magnitude(self):  # L5
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(self._recent(), 1.0e7, 2.0e5))  # 100x too small
        self.assertIsNone(result["earnings"]["financial_report"]["revenue"])

    def test_healthy_not_stale_do_not_use(self):  # M1
        result = _bundle(
            {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 4.0e9, "profitMargins": 0.02},
            _income(self._recent(), 1.0e9, 2.0e7))
        self.assertFalse(
            result["earnings"]["financial_report"]["stale_do_not_use"])

    def test_quote_skip_phases(self):  # H2
        from src.core.pipeline import should_skip_realtime_quote
        for phase in (None, "premarket", "postmarket", "non_trading",
                      "unknown", ""):
            self.assertTrue(should_skip_realtime_quote(phase), phase)
        for phase in ("intraday", "closing_auction", "lunch_break"):
            self.assertFalse(should_skip_realtime_quote(phase), phase)

    def test_major_events_empty_not_cleared(self):  # H3
        from src.search_service import SearchService, SearchResponse
        svc = SearchService.__new__(SearchService)
        resp = SearchResponse(query="q", provider="tavily",
                              success=True, results=[])
        text = svc.format_intel_report({"major_events": resp}, "CRWD")
        self.assertIn("覆盖度", text)
        self.assertIn("不可视为无重大事件", text)

    def test_volume_unknown_status_and_extreme_ratio(self):  # M2/L1
        from src.stock_analyzer import (
            StockTrendAnalyzer, TrendAnalysisResult, VolumeStatus)
        for last in (20_000, 20_000_000):  # 0.02x and 20x
            df = pd.DataFrame({"close": [100.0] * 6,
                               "volume": [1_000_000] * 5 + [last]})
            result = TrendAnalysisResult(code="TEST")
            StockTrendAnalyzer()._analyze_volume(df, result)
            self.assertEqual(result.volume_ratio_5d, 0.0)
            self.assertEqual(result.volume_status, VolumeStatus.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
