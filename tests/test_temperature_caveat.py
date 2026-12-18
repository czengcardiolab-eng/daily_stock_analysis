from src.notification import _temperature_caveat_line


def test_caveat_zh_states_lag_and_no_reverse_trade():
    line = _temperature_caveat_line("zh")
    assert "不是预测" in line
    assert "反转段" in line
    assert "不等于反手做空" in line
    assert "不构成任何操作含义" in line


def test_caveat_en_and_ko():
    assert "not a forecast" in _temperature_caveat_line("en")
    assert "예측이 아닙니다" in _temperature_caveat_line("ko")


def _make_result():
    from src.analyzer import AnalysisResult

    return AnalysisResult(
        code="SPY",
        name="SPY",
        sentiment_score=50,
        trend_prediction="震荡",
        operation_advice="观望",
        analysis_summary="用于测试的综合分析。",
        report_language="zh",
        success=True,
    )


def test_caveat_present_in_dashboard_and_brief_reports():
    """Regression: the caveat was added to generate_daily_report only,
    but the scheduled email uses REPORT_TYPE=simple ->
    generate_aggregate_report -> generate_dashboard_report, so the
    line never reached the actual email (2026-12-17 run #44)."""
    from src.enums import ReportType
    from src.notification import NotificationService

    service = NotificationService()
    results = [_make_result()]
    for report in (
        service.generate_aggregate_report(results, ReportType.SIMPLE),
        service.generate_dashboard_report(results),
        service.generate_brief_report(results),
        service.generate_daily_report(results),
    ):
        assert "趋势温度只描述已走出的趋势" in report
        assert "不构成任何操作含义" in report
