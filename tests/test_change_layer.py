"""Change-layer display: raw score first, formula change segment,
structure-change flag, missing-stock banner.

Regression context (2026-12-18 diagnosis): clamped 45-floor display hid
raw-score moves, MA-alignment labels lagged price position, and failed
stocks vanished from the email without a word (GLD run #45, GOOG
2026-12-19). The scheduled email path is REPORT_TYPE=simple ->
generate_aggregate_report -> generate_dashboard_report, so the
integration test renders that exact path, plus brief/daily/wechat.
"""
from types import SimpleNamespace

from src.analyzer import AnalysisResult, fill_price_position_if_needed
from src.enums import ReportType
from src.notification import (
    NotificationService,
    _change_layer_segment,
    _missing_codes_banner,
)


def _make_result(**overrides):
    dashboard = {
        "decision_score_calibration": {"raw_score": 35},
        "core_conclusion": {"one_sentence": "观望等待确认。"},
        "data_perspective": {
            "trend_status": {"ma_alignment": "空头排列", "is_bullish": False,
                             "trend_score": 30},
            "price_position": {
                "current_price": 667.39, "ma5": 641.0, "ma10": 644.0,
                "ma20": 647.0, "bias_ma5": 4.11, "bias_status": "警戒",
                "support_level": 640.0, "resistance_level": 680.0,
            },
        },
    }
    kwargs = dict(
        code="QQQ",
        name="QQQ",
        sentiment_score=45,
        trend_prediction="强烈看空",
        operation_advice="观望",
        analysis_summary="用于测试的综合分析。",
        report_language="zh",
        success=True,
        dashboard=dashboard,
        current_price=667.39,
        change_pct=4.45,
        market_snapshot={"close": "667.39", "prev_close": "638.97",
                         "pct_chg": "+4.45%"},
    )
    kwargs.update(overrides)
    return AnalysisResult(**kwargs)


def test_segment_flags_structure_change_and_label_conflict():
    segment = _change_layer_segment(_make_result(), "zh")
    assert "昨日 +4.45%" in segment
    assert "站上均线 3/3" in segment
    assert "结构变化待确认" in segment
    assert "与「强烈看空」标签冲突" in segment


def test_segment_below_all_mas_conflicts_with_bullish_label():
    result = _make_result(
        trend_prediction="看多",
        current_price=600.0,
        change_pct=-3.10,
    )
    result.dashboard["data_perspective"]["trend_status"]["ma_alignment"] = "多头排列"
    segment = _change_layer_segment(result, "zh")
    assert "昨日 -3.10%" in segment
    assert "站上均线 0/3" in segment
    assert "结构变化待确认" in segment
    assert "与「看多」标签冲突" in segment


def test_segment_no_flag_on_small_move_or_partial_above():
    small = _change_layer_segment(_make_result(change_pct=1.20), "zh")
    assert "站上均线 3/3" in small
    assert "结构变化待确认" not in small

    partial = _make_result(change_pct=3.00, current_price=645.0)
    segment = _change_layer_segment(partial, "zh")
    assert "站上均线 2/3" in segment
    assert "结构变化待确认" not in segment


def test_segment_pct_falls_back_to_snapshot():
    result = _make_result(change_pct=None)
    assert "昨日 +4.45%" in _change_layer_segment(result, "zh")

    result = _make_result(
        change_pct=None,
        market_snapshot={"close": "110", "prev_close": "100"},
    )
    assert "昨日 +10.00%" in _change_layer_segment(result, "zh")


def test_segment_empty_without_trustworthy_data():
    bare = SimpleNamespace(
        change_pct=None, current_price=None, dashboard=None,
        market_snapshot=None, trend_prediction="观望",
    )
    assert _change_layer_segment(bare, "zh") == ""


def test_missing_banner_names_codes_and_empty_is_silent():
    banner = _missing_codes_banner(["GOOG"], "zh")
    assert "本报告缺失 1 只" in banner
    assert "GOOG" in banner
    assert _missing_codes_banner([], "zh") == ""
    assert _missing_codes_banner(None, "zh") == ""


def test_fill_price_position_overrides_llm_ma_with_computed():
    result = _make_result()
    # Model transcribed wrong MAs; computed trend values must win.
    result.dashboard["data_perspective"]["price_position"].update(
        {"ma5": 999.0, "ma10": 999.0, "ma20": 999.0, "bias_ma5": 9.9}
    )
    trend = SimpleNamespace(
        ma5=641.0, ma10=644.0, ma20=647.0, bias_ma5=4.11,
        current_price=667.39, support_levels=[640.0],
        resistance_levels=[680.0],
    )
    fill_price_position_if_needed(result, trend, None)
    pp = result.dashboard["data_perspective"]["price_position"]
    assert (pp["ma5"], pp["ma10"], pp["ma20"], pp["bias_ma5"]) == (
        641.0, 644.0, 647.0, 4.11,
    )


def test_change_layer_and_missing_banner_in_email_paths():
    """Integration: the actual scheduled-email rendering paths must show
    raw-first score, change layer, structure flag and missing banner."""
    service = NotificationService()
    results = [_make_result()]
    reports = (
        service.generate_aggregate_report(
            results, ReportType.SIMPLE, missing_codes=["GOOG"]
        ),
        service.generate_dashboard_report(results, missing_codes=["GOOG"]),
        service.generate_brief_report(results, missing_codes=["GOOG"]),
        service.generate_daily_report(results, missing_codes=["GOOG"]),
        service.generate_wechat_dashboard(results, missing_codes=["GOOG"]),
    )
    for report in reports:
        assert "35（钳制 45）" in report
        assert "昨日 +4.45%" in report
        assert "站上均线 3/3" in report
        assert "结构变化待确认" in report
        assert "本报告缺失 1 只：GOOG" in report
        # Temperature caveat from the previous fix must still be present
        # on the aggregate/dashboard/brief paths.
    for report in reports[:3]:
        assert "趋势温度只描述已走出的趋势" in report

    clean = service.generate_aggregate_report(results, ReportType.SIMPLE)
    assert "本报告缺失" not in clean
