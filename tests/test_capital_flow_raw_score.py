# -*- coding: utf-8 -*-
"""Unit tests for Longbridge US capital flow + raw-score display.

SDK shapes and sample values are from the 2026-12-11 live probe
(SPY/MSFT/CRWD, 2026-12-10 US session); everything here is mocked.
"""

import os
import sys
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_provider.longbridge_fetcher import LongbridgeFetcher
from src.analyzer import _capital_flow_bias
from src.notification import NotificationService, _format_score_with_raw


def _distribution(large_in, large_out, medium_in, medium_out, small_in, small_out):
    return SimpleNamespace(
        capital_in=SimpleNamespace(
            large=Decimal(str(large_in)),
            medium=Decimal(str(medium_in)),
            small=Decimal(str(small_in)),
        ),
        capital_out=SimpleNamespace(
            large=Decimal(str(large_out)),
            medium=Decimal(str(medium_out)),
            small=Decimal(str(small_out)),
        ),
        timestamp=None,
    )


def _line(inflow, timestamp):
    return SimpleNamespace(inflow=inflow, timestamp=timestamp)


# SPY 2026-12-10 probe values: large net +36.65亿, total net +30.20亿,
# tail 30min dominated (cumulative 4.17亿 at 20:30Z -> 30.20亿 at close).
SPY_DISTRIBUTION = _distribution(
    4282612215.885, 617398304.816,
    2171205585.320, 2536336069.734,
    2476779040.002, 2756521689.439,
)
SPY_LINES = [
    _line(9414988.402, "2026-12-10T14:30:00Z"),
    _line(416606901.167, "2026-12-10T20:30:00Z"),
    _line(3020340776.999, "2026-12-10T21:00:00Z"),
]


def _fetcher_with_ctx(ctx):
    fetcher = LongbridgeFetcher()
    fetcher.is_available_for_request = lambda capability="": True
    fetcher._get_ctx = lambda: ctx
    return fetcher


class TestLongbridgeCapitalFlow(unittest.TestCase):
    def test_normal_computation_spy_sample(self):
        ctx = MagicMock()
        ctx.capital_distribution.return_value = SPY_DISTRIBUTION
        ctx.capital_flow.return_value = SPY_LINES
        flow = _fetcher_with_ctx(ctx).get_capital_flow("SPY")
        self.assertIsNotNone(flow)
        self.assertAlmostEqual(flow["main_net_inflow"], 3665213911.069, places=2)
        self.assertAlmostEqual(flow["total_net_inflow"], 3020340777.218, places=2)
        self.assertAlmostEqual(flow["medium_net_inflow"], -365130484.414, places=2)
        self.assertAlmostEqual(flow["small_net_inflow"], -279742649.437, places=2)
        self.assertEqual(flow["session_date"], "2026-12-10")
        self.assertEqual(flow["source"], "longbridge")
        # (30.20亿 - 4.17亿) / 30.20亿 ≈ 0.862, tail dominated
        self.assertAlmostEqual(flow["tail_share"], 0.862, places=3)
        self.assertNotIn("inflow_5d", flow)
        self.assertNotIn("inflow_10d", flow)

    def test_total_mismatch_uses_distribution(self):
        ctx = MagicMock()
        ctx.capital_distribution.return_value = SPY_DISTRIBUTION
        ctx.capital_flow.return_value = [
            _line(100.0, "2026-12-10T14:30:00Z"),
            _line(999.0, "2026-12-10T21:00:00Z"),
        ]
        flow = _fetcher_with_ctx(ctx).get_capital_flow("SPY")
        self.assertAlmostEqual(flow["total_net_inflow"], 3020340777.218, places=2)
        self.assertEqual(flow["session_date"], "2026-12-10")

    def test_empty_series_keeps_distribution(self):
        ctx = MagicMock()
        ctx.capital_distribution.return_value = SPY_DISTRIBUTION
        ctx.capital_flow.return_value = []
        flow = _fetcher_with_ctx(ctx).get_capital_flow("MSFT")
        self.assertIsNotNone(flow)
        self.assertIsNone(flow["session_date"])
        self.assertIsNone(flow["tail_share"])

    def test_distribution_failure_fail_open(self):
        ctx = MagicMock()
        ctx.capital_distribution.side_effect = RuntimeError("boom")
        self.assertIsNone(_fetcher_with_ctx(ctx).get_capital_flow("SPY"))

    def test_series_failure_still_returns_distribution(self):
        ctx = MagicMock()
        ctx.capital_distribution.return_value = SPY_DISTRIBUTION
        ctx.capital_flow.side_effect = RuntimeError("boom")
        flow = _fetcher_with_ctx(ctx).get_capital_flow("SPY")
        self.assertIsNotNone(flow)
        self.assertIsNone(flow["tail_share"])

    def test_non_us_skipped(self):
        ctx = MagicMock()
        fetcher = _fetcher_with_ctx(ctx)
        self.assertIsNone(fetcher.get_capital_flow("HK00700"))
        self.assertIsNone(fetcher.get_capital_flow("600519"))
        ctx.capital_distribution.assert_not_called()

    def test_zero_total_tail_share_none(self):
        ctx = MagicMock()
        ctx.capital_distribution.return_value = _distribution(10, 10, 5, 5, 1, 1)
        ctx.capital_flow.return_value = SPY_LINES
        flow = _fetcher_with_ctx(ctx).get_capital_flow("CRWD")
        self.assertEqual(flow["total_net_inflow"], 0)
        self.assertIsNone(flow["tail_share"])


class TestCapitalFlowBiasSingleSignal(unittest.TestCase):
    def _bias(self, stock_flow):
        return _capital_flow_bias(
            {"capital_flow": {"status": "ok", "data": {"stock_flow": stock_flow}}}
        )

    def test_large_net_outflow_only(self):
        # MSFT probe: large net -1.06亿, no 5d/10d fields at all
        self.assertEqual(self._bias({"main_net_inflow": -105495550.208}), "outflow")

    def test_large_net_inflow_only(self):
        self.assertEqual(self._bias({"main_net_inflow": 3665213911.069}), "inflow")

    def test_not_supported_unavailable(self):
        self.assertEqual(
            _capital_flow_bias({"capital_flow": {"status": "not_supported", "data": {}}}),
            "unavailable",
        )


class TestRawScoreDisplay(unittest.TestCase):
    def _result(self, score, raw_marker):
        dashboard = None
        if raw_marker is not None:
            dashboard = {"decision_score_calibration": {"raw_score": raw_marker}}
        return SimpleNamespace(sentiment_score=score, dashboard=dashboard)

    def test_different_shows_raw_zh(self):
        self.assertEqual(_format_score_with_raw(self._result(45, 35), "zh"), "35（钳制 45）")

    def test_different_shows_raw_en(self):
        self.assertEqual(_format_score_with_raw(self._result(59, 65), "en"), "65 (clamped 59)")

    def test_same_hides_raw(self):
        self.assertEqual(_format_score_with_raw(self._result(50, 50), "zh"), "50")

    def test_missing_calibration_plain(self):
        self.assertEqual(_format_score_with_raw(self._result(45, None), "zh"), "45")
        self.assertEqual(
            _format_score_with_raw(
                SimpleNamespace(sentiment_score=45, dashboard={}), "zh"
            ),
            "45",
        )


class TestCapitalFlowReportLine(unittest.TestCase):
    def _render(self, blocks, language="zh"):
        service = object.__new__(NotificationService)
        lines = []
        service._append_capital_flow(lines, blocks, language)
        return "\n".join(lines)

    def test_spy_line_with_tail_warning(self):
        text = self._render({
            "capital_flow_status": "ok",
            "capital_flow": {
                "main_net_inflow": 3665213911.069,
                "total_net_inflow": 3020340776.999,
                "session_date": "2026-12-10",
                "tail_share": 0.862,
                "source": "longbridge",
            },
        })
        self.assertIn("资金流（长桥，2026-12-10 美股时段）", text)
        self.assertIn("大单净流入 36.65 亿美元", text)
        self.assertIn("总净流入 30.20 亿美元", text)
        self.assertIn("尾盘 30 分钟占主导，谨慎解读", text)

    def test_outflow_line_no_tail_warning(self):
        text = self._render({
            "capital_flow_status": "ok",
            "capital_flow": {
                "main_net_inflow": -105495550.208,
                "total_net_inflow": -173433926.333,
                "session_date": "2026-12-10",
                "tail_share": 0.1,
                "source": "longbridge",
            },
        })
        self.assertIn("大单净流出 1.05 亿美元", text)
        self.assertIn("总净流出 1.73 亿美元", text)
        self.assertNotIn("尾盘", text)

    def test_no_data_no_line(self):
        self.assertEqual(
            self._render({"capital_flow_status": "not_supported", "capital_flow": {}}),
            "",
        )
        self.assertEqual(
            self._render({"capital_flow_status": "ok", "capital_flow": {}}),
            "",
        )


if __name__ == "__main__":
    unittest.main()
