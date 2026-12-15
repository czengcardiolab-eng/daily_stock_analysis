# -*- coding: utf-8 -*-
"""Regression tests: fundamentals freshness + major-events report wiring.

2026-12-14 evening acceptance found two repair-batch items never reached
the report: CRWD financials stayed on 2026-07-31 with TTM revenue and no
stale label, and the 30-day major-event layer had no report block.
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


def _days_ago(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()


BASE_INFO = {"financialCurrency": "USD", "currency": "USD",
             "totalRevenue": 5.745e9, "profitMargins": 0.01}


class TestFreshnessWiring(unittest.TestCase):
    def test_136_day_old_period_flagged_stale(self):
        # CRWD 2026-12-14: period 2026-07-31 (136d) while Q3 already filed.
        result = _bundle(dict(BASE_INFO), _income(_days_ago(136), 1.2e9, 1.0e7))
        report = result["earnings"]["financial_report"]
        self.assertTrue(report["is_stale"])
        self.assertTrue(report["stale_do_not_use"])

    def test_ttm_fallback_flagged_do_not_use(self):
        # Quarterly revenue missing -> info.totalRevenue (TTM) substituted
        # onto an old period row; must carry the hard flag.
        result = _bundle(dict(BASE_INFO),
                         _income(_days_ago(136), None, None))
        report = result["earnings"]["financial_report"]
        self.assertEqual(report["period_type"], "ttm")
        self.assertEqual(report["revenue"], 5.745e9)
        self.assertTrue(report["stale_do_not_use"])

    def test_past_earnings_after_period_flagged(self):
        # Period 100d old (under age threshold) but earnings announced
        # 20d ago => a newer quarter was reported, statement lagged.
        info = dict(BASE_INFO)
        info["earningsTimestamp"] = int(
            (datetime.now(timezone.utc) - timedelta(days=20)).timestamp())
        result = _bundle(info, _income(_days_ago(100), 1.2e9, 1.0e7))
        report = result["earnings"]["financial_report"]
        self.assertTrue(report["is_stale"])
        self.assertTrue(any("earnings_after_period" in e
                            for e in result["errors"]))

    def test_future_earnings_not_flagged(self):
        info = dict(BASE_INFO)
        info["earningsTimestamp"] = int(
            (datetime.now(timezone.utc) + timedelta(days=30)).timestamp())
        result = _bundle(info, _income(_days_ago(40), 1.58e9, 2.49e7))
        report = result["earnings"]["financial_report"]
        self.assertFalse(report["is_stale"])
        self.assertFalse(report["stale_do_not_use"])


class TestReportRendering(unittest.TestCase):
    def _result(self, financial_report=None, major_events_context=None):
        from src.analyzer import AnalysisResult
        result = AnalysisResult(
            code="CRWD", name="CrowdStrike", sentiment_score=47,
            trend_prediction="震荡", operation_advice="观望")
        if financial_report is not None:
            result.fundamental_context = {
                "earnings": {"data": {"financial_report": financial_report}},
                "growth": {"data": {}},
                "belong_boards": [],
            }
        result.major_events_context = major_events_context
        return result

    def _render(self, result):
        from src.notification import NotificationService
        lines = []
        NotificationService()._append_fundamental_blocks(lines, result)
        return "\n".join(lines)

    def test_stale_financials_labelled_in_report(self):
        text = self._render(self._result(financial_report={
            "report_date": "2026-07-31", "report_age_days": 136,
            "is_stale": True, "stale_do_not_use": True,
            "period_type": "ttm", "revenue": 5.745e9,
            "net_profit_parent": None, "operating_cash_flow": 5.3e8,
            "currency": "USD",
        }))
        self.assertIn("财报可能滞后于最新一季", text)
        self.assertIn("不得作为估值评分依据", text)

    def test_healthy_financials_no_warning(self):
        text = self._render(self._result(financial_report={
            "report_date": _days_ago(40), "report_age_days": 40,
            "is_stale": False, "stale_do_not_use": False,
            "period_type": "quarterly", "revenue": 1.58e9,
            "net_profit_parent": 2.49e7, "operating_cash_flow": 4.0e8,
            "currency": "USD",
        }))
        self.assertNotIn("财报可能滞后", text)

    def test_major_events_block_lists_items(self):
        text = self._render(self._result(major_events_context={
            "searched": True, "success": True, "provider": "alpaca",
            "items": [
                {"title": "CrowdStrike to acquire Zscaler",
                 "published_date": "2026-11-23"},
                {"title": "Burry discloses CrowdStrike short",
                 "published_date": "2026-12-08"},
            ],
        }))
        self.assertIn("近30天重大事件", text)
        self.assertIn("2026-11-23 CrowdStrike to acquire Zscaler", text)
        self.assertIn("2026-12-08 Burry discloses CrowdStrike short", text)

    def test_major_events_empty_labelled_unverified(self):
        for ctx in ({"searched": True, "success": True, "items": []},
                    {"searched": False, "success": False, "items": []}):
            text = self._render(self._result(major_events_context=ctx))
            self.assertIn("近30天重大事件", text)
            self.assertIn("覆盖度未验证", text)
            self.assertIn("不可视为无重大事件", text)

    def test_major_events_legacy_none_no_block(self):
        text = self._render(self._result(major_events_context=None))
        self.assertNotIn("近30天重大事件", text)


if __name__ == "__main__":
    unittest.main()
