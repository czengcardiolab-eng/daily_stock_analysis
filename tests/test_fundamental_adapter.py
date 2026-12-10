# -*- coding: utf-8 -*-
"""
Tests for fundamental adapter helpers.
"""

import os
import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd

from unittest.mock import MagicMock

from data_provider.yfinance_fundamental_adapter import (
    YfinanceFundamentalAdapter,
    _detect_dividend_currency,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_provider.fundamental_adapter import (
    AkshareFundamentalAdapter,
    _build_dividend_payload,
    _extract_latest_row,
    _parse_dividend_plan_to_per_share,
)


class TestFundamentalAdapter(unittest.TestCase):
    def test_parse_dividend_plan_to_per_share_supports_cn_patterns(self) -> None:
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("10派3元(含税)"), 0.3, places=6)
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("每10股派发2.5元"), 0.25, places=6)
        self.assertAlmostEqual(_parse_dividend_plan_to_per_share("每股派0.8元"), 0.8, places=6)
        self.assertIsNone(_parse_dividend_plan_to_per_share("仅送股，不现金分红"))

    def test_extract_latest_row_returns_none_when_code_mismatch(self) -> None:
        df = pd.DataFrame(
            {
                "股票代码": ["600000", "000001"],
                "值": [1, 2],
            }
        )
        row = _extract_latest_row(df, "600519")
        self.assertIsNone(row)

    def test_extract_latest_row_fallback_when_no_code_column(self) -> None:
        df = pd.DataFrame({"值": [1, 2]})
        row = _extract_latest_row(df, "600519")
        self.assertIsNotNone(row)
        self.assertEqual(row["值"], 1)

    def test_dragon_tiger_no_match_with_code_column_is_ok(self) -> None:
        adapter = AkshareFundamentalAdapter()
        df = pd.DataFrame(
            {
                "股票代码": ["600000"],
                "日期": ["2026-01-01"],
            }
        )
        with patch.object(adapter, "_call_df_candidates", return_value=(df, "stock_lhb_stock_statistic_em", [])):
            result = adapter.get_dragon_tiger_flag("600519")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["is_on_list"])
        self.assertEqual(result["recent_count"], 0)

    def test_dragon_tiger_match_is_ok(self) -> None:
        adapter = AkshareFundamentalAdapter()
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "日期": [today],
            }
        )
        with patch.object(adapter, "_call_df_candidates", return_value=(df, "stock_lhb_stock_statistic_em", [])):
            result = adapter.get_dragon_tiger_flag("600519")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["is_on_list"])
        self.assertGreaterEqual(result["recent_count"], 1)

    def test_fundamental_bundle_includes_financial_report_and_dividend_payload(self) -> None:
        adapter = AkshareFundamentalAdapter()
        now = datetime.now()
        within_ttm = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        future_day = (now + timedelta(days=10)).strftime("%Y-%m-%d")
        old_day = (now - timedelta(days=500)).strftime("%Y-%m-%d")
        fin_df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "报告期": [within_ttm],
                "营业总收入": [1000.0],
                "归母净利润": [300.0],
                "经营活动产生的现金流量净额": [500.0],
                "净资产收益率": [18.2],
                "营业收入同比": [12.0],
                "净利润同比": [9.5],
            }
        )
        forecast_df = pd.DataFrame({"股票代码": ["600519"], "业绩变动": ["预增"]})
        quick_df = pd.DataFrame({"股票代码": ["600519"], "净利润-净利润": [300.0]})
        dividend_df = pd.DataFrame(
            {
                "股票代码": ["600519", "600519", "600519", "600519"],
                "除息日": [within_ttm, within_ttm, future_day, old_day],
                "分配方案": ["10派3元(含税)", "10派3元(含税)", "10派5元", "10派1元"],
            }
        )

        with patch.object(
            adapter,
            "_call_df_candidates",
            side_effect=[
                (fin_df, "stock_financial_abstract", []),
                (forecast_df, "stock_yjyg_em", []),
                (quick_df, "stock_yjkb_em", []),
                (dividend_df, "stock_fhps_detail_em", []),
                (None, None, []),
                (None, None, []),
            ],
        ):
            result = adapter.get_fundamental_bundle("600519")

        financial_report = result["earnings"].get("financial_report", {})
        self.assertEqual(financial_report.get("report_date"), within_ttm)
        self.assertEqual(financial_report.get("revenue"), 1000.0)
        self.assertEqual(financial_report.get("net_profit_parent"), 300.0)
        self.assertEqual(financial_report.get("operating_cash_flow"), 500.0)
        self.assertEqual(financial_report.get("roe"), 18.2)

        dividend_payload = result["earnings"].get("dividend", {})
        events = dividend_payload.get("events", [])
        self.assertEqual(len(events), 2)  # duplicate + future day filtered
        self.assertEqual(dividend_payload.get("ttm_event_count"), 1)
        self.assertAlmostEqual(dividend_payload.get("ttm_cash_dividend_per_share"), 0.3, places=6)

    def test_build_dividend_payload_returns_empty_when_code_not_matched(self) -> None:
        now = datetime.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["000001"],
                "除息日": [now],
                "分配方案": ["10派3元(含税)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload, {})

    def test_build_dividend_payload_skips_after_tax_plan(self) -> None:
        now = datetime.now().strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519"],
                "除息日": [now],
                "分配方案": ["10派3元(税后)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload, {})

    def test_build_dividend_payload_ttm_window_boundary(self) -> None:
        now = datetime.now()
        day_365 = (now - timedelta(days=365)).strftime("%Y-%m-%d")
        day_366 = (now - timedelta(days=366)).strftime("%Y-%m-%d")
        df = pd.DataFrame(
            {
                "股票代码": ["600519", "600519"],
                "除息日": [day_365, day_366],
                "分配方案": ["10派3元(含税)", "10派5元(含税)"],
            }
        )

        payload = _build_dividend_payload(df, stock_code="600519")
        self.assertEqual(payload.get("ttm_event_count"), 1)
        self.assertAlmostEqual(payload.get("ttm_cash_dividend_per_share"), 0.3, places=6)


class TestA5CurrencyAndMagnitude(unittest.TestCase):
    def _ticker(self, info, dividends):
        t = MagicMock()
        t.info = info
        # Real yfinance Ticker has get_info(); the adapter prefers it
        # (line ~218). A bare MagicMock auto-creates get_info returning a
        # MagicMock -> info becomes {} and the A5 guards never fire.
        t.get_info = MagicMock(return_value=info)
        t.dividends = dividends
        t.financials = pd.DataFrame()
        t.cashflow = pd.DataFrame()
        t.balance_sheet = pd.DataFrame()
        t.get_shares_full = MagicMock(return_value=None)
        return t

    def test_detect_currency_heuristic_krw_vs_usd(self):
        t = self._ticker(
            {"currency": "USD", "financialCurrency": "KRW"},
            pd.Series(dtype="float64"))
        self.assertEqual(_detect_dividend_currency(t, t.info), "KRW")

    def test_detect_currency_same_currency_is_none(self):
        t = self._ticker(
            {"currency": "USD", "financialCurrency": "USD"},
            pd.Series(dtype="float64"))
        self.assertIsNone(_detect_dividend_currency(t, t.info))

    def test_dividend_attrs_take_priority(self):
        s = pd.Series([1.0], dtype="float64")
        s.attrs["currency"] = "KRW"
        t = self._ticker({"currency": "USD", "financialCurrency": "KRW"}, s)
        self.assertEqual(_detect_dividend_currency(t, t.info), "KRW")

    def test_mismatch_yield_is_cleared_with_error(self):
        """SKHY case: KRW dividends vs USD price must not yield 10763%."""
        dates = pd.to_datetime(["2026-01-10", "2026-04-10"])
        divs = pd.Series([500.0, 500.0], index=dates, dtype="float64")
        info = {
            "currency": "USD", "financialCurrency": "KRW",
            "currentPrice": 20.0, "regularMarketPrice": 20.0,
        }
        t = self._ticker(info, divs)
        with patch("yfinance.Ticker", return_value=t):
            result = YfinanceFundamentalAdapter().get_fundamental_bundle("SKHY")
        dividend = result["earnings"]["dividend"]
        self.assertTrue(dividend.get("currency_mismatch"))
        self.assertIsNone(dividend.get("ttm_dividend_yield_pct"))
        self.assertTrue(any("currency_mismatch" in e for e in result["errors"]))

    def test_yield_over_20_pct_is_cleared(self):
        """Even same-currency, a >20% yield is an anomaly -> nulled + error."""
        dates = pd.to_datetime(["2026-01-10", "2026-04-10"])
        divs = pd.Series([15.0, 15.0], index=dates, dtype="float64")
        info = {
            "currency": "USD", "financialCurrency": "USD",
            "currentPrice": 20.0, "regularMarketPrice": 20.0,
        }
        t = self._ticker(info, divs)
        with patch("yfinance.Ticker", return_value=t):
            result = YfinanceFundamentalAdapter().get_fundamental_bundle("TEST")
        dividend = result["earnings"]["dividend"]
        self.assertIsNone(dividend.get("ttm_dividend_yield_pct"))
        self.assertTrue(any("yield" in e.lower() for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
