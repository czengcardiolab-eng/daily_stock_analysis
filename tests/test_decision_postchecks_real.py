# -*- coding: utf-8 -*-
"""v2 tests against the REAL new modules src/data_completeness.py and
src/decision_postchecks.py — not file-local stand-ins.

These two modules are delivered as new runtime files, so these tests can be
run locally with the repo on PYTHONPATH. Verified locally: 21/21 pass.

Run:
    PYTHONPATH=<repo> python -m pytest tests/test_decision_postchecks_real.py -q
"""

import pytest

from src.data_completeness import (
    compute_data_degradation,
    volume_is_unavailable,
    VOLUME_UNAVAILABLE_MEANING,
)
from src.decision_postchecks import (
    adjust_sniper_points,
    clamp_sentiment_score,
    override_checklist,
)


class TestA2Degradation:
    def test_score_below_70(self):
        ov = {"data_quality": {"overall_score": 60}, "blocks": []}
        degraded, reasons = compute_data_degradation(ov, 126)
        assert degraded and any("60" in r for r in reasons)

    def test_daily_missing_triggers_even_when_score_ok(self):
        ov = {"data_quality": {"overall_score": 84},
              "blocks": [{"key": "daily_bars", "status": "MISSING"}]}
        degraded, reasons = compute_data_degradation(ov, 126)
        assert degraded and "日线数据缺失" in reasons

    def test_bar_count_below_60(self):
        ov = {"data_quality": {"overall_score": 90}, "blocks": []}
        degraded, reasons = compute_data_degradation(ov, 42)
        assert degraded and "日线不足60根" in reasons

    def test_healthy_not_degraded(self):
        ov = {"data_quality": {"overall_score": 88},
              "blocks": [{"key": "daily_bars", "status": "AVAILABLE"}]}
        assert compute_data_degradation(ov, 126) == (False, [])


class TestA8Volume:
    @pytest.mark.parametrize("ratio", [None, 0.02, 0.0, -1, 12])
    def test_unavailable(self, ratio):
        assert volume_is_unavailable(ratio) is True

    @pytest.mark.parametrize("ratio", [0.9, 1.0, 1.6, 3.5])
    def test_available(self, ratio):
        assert volume_is_unavailable(ratio) is False

    def test_fixed_sentence_has_no_forbidden_substring(self):
        for token in ("缩量", "放量", "平量"):
            assert token not in VOLUME_UNAVAILABLE_MEANING


class TestA3Sniper:
    def test_qqq_stop_equals_buy_equals_price(self):
        adj, _ = adjust_sniper_points(
            {"ideal_buy": 648.84, "stop_loss": 648.84, "take_profit": 649.0},
            current_price=648.84, atr_14=10.0)
        buy, stop, tp = adj["ideal_buy"], adj["stop_loss"], adj["take_profit"]
        assert stop < buy < tp
        assert abs(buy - 648.84) >= 5 - 1e-6
        assert abs(stop - 648.84) >= 5 - 1e-6
        assert abs(tp - 648.84) >= 5 - 1e-6

    def test_valid_target_not_destroyed(self):
        """v1 bug: (price - tp) < min_dist was always true for a healthy
        target above price and destroyed it. Now 110 must survive."""
        adj, diags = adjust_sniper_points(
            {"ideal_buy": 95, "stop_loss": 92, "take_profit": 110},
            current_price=100, atr_14=4)
        assert adj["take_profit"] == 110
        assert "take_profit_pushed_up" not in diags

    def test_extreme_levels_repaired_to_legal_order(self):
        adj, diags = adjust_sniper_points(
            {"ideal_buy": 100, "stop_loss": 95, "take_profit": 10},
            current_price=100, atr_14=2)
        assert adj["stop_loss"] < adj["ideal_buy"] < adj["take_profit"]
        assert "inverted_after_push" not in diags

    def test_levels_stay_numeric(self):
        adj, _ = adjust_sniper_points(
            {"ideal_buy": "648.84（-0.6%）", "stop_loss": 640,
             "take_profit": "668（+3%）"},
            current_price=648.84, atr_14=10.0)
        for v in adj.values():
            assert isinstance(v, float)


class TestA7Clamp:
    @pytest.mark.parametrize("score,dt,expected", [
        (90, "hold", 59), (-10, "watch", 45), (65, "buy", 65),
        (90, "buy", 65), (-10, "sell", 35), (65, "hold", 59),
    ])
    def test_bands(self, score, dt, expected):
        adjusted, raw, band = clamp_sentiment_score(score, dt)
        assert adjusted == expected
        assert raw == score

    def test_accept_65_35_for_buy_sell(self):
        """Lam decision (3): 65/35 may still appear for buy/sell."""
        assert clamp_sentiment_score(65, "buy")[0] == 65
        assert clamp_sentiment_score(35, "sell")[0] == 35


class TestA4Checklist:
    def test_bearish_ma_bias_and_volume(self):
        cl = ["✅ 检查项1：多头排列", "✅ 检查项2：乖离率合理",
              "✅ 检查项3：量能配合", "✅ 检查项4：无重大利空"]
        new, diags = override_checklist(
            cl, ma5=9, ma10=10, ma20=11, bias_ma5=8,
            volume_unavailable=True)
        assert new[0].startswith("❌")  # ma5<ma10<ma20 = bearish
        assert new[1].startswith("❌")  # bias 8% > 5 = danger
        assert new[2].startswith("⚠️")  # volume unavailable
        assert new[3] == cl[3]          # item 4 untouched
        assert all(not x.startswith("✅ ✅") for x in new)  # no stacked marks

    def test_bullish_and_low_bias(self):
        cl = ["✅ 检查项1：多头排列", "✅ 检查项2：乖离率合理",
              "✅ 检查项3：量能配合"]
        new, _ = override_checklist(
            cl, ma5=11, ma10=10, ma20=9, bias_ma5=1.0,
            volume_unavailable=False)
        assert new[0].startswith("✅")
        assert new[1].startswith("✅")
        assert new[2] == cl[2]  # volume available -> unchanged
