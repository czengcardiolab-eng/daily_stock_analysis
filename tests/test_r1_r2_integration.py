# -*- coding: utf-8 -*-
"""R1/R2 integration tests using real legacy dashboard shapes.

These deliberately walk postchecks -> phase guardrail -> final score clamp
-> notification rendering, instead of only testing pure helpers with assumed
shapes (the run #30 coverage gap).
"""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest

from src.analyzer import AnalysisResult
from src.config import Config
from src.core.pipeline import apply_decision_postchecks, finalize_decision_score
from src.notification import NotificationService
from src.phase_decision_guardrail import apply_phase_decision_guardrails


def _dashboard(*, time_sensitivity="立即行动", sniper_points=None):
    return {
        "core_conclusion": {
            "one_sentence": "等待确认",
            "signal_type": "🟡持有观望",
            "time_sensitivity": time_sensitivity,
            "position_advice": {"no_position": "等待", "has_position": "持有观察"},
        },
        "data_perspective": {
            "price_position": {
                "current_price": 100.0,
                "ma5": 101.0,
                "ma10": 100.0,
                "ma20": 99.0,
                "bias_ma5": -0.99,
                "bias_status": "合理",
                "support_level": 95.0,
                "resistance_level": 105.0,
            },
            "volume_analysis": {
                "volume_ratio": 1.1,
                "volume_status": "正常",
                "turnover_rate": 1.0,
                "volume_meaning": "量能正常",
            },
        },
        "intelligence": {},
        "battle_plan": {
            "sniper_points": sniper_points
            if sniper_points is not None
            else {
                "ideal_buy": "理想买入点：99.00元（在MA5附近，-9.99%）",
                "secondary_buy": "次优买入点：97.00元（-8.88%）",
                "stop_loss": "止损位：99.50元（-7.77%）",
                "take_profit": "目标位：101.00元（+6.66%）",
            },
            "position_strategy": {
                "suggested_position": "轻仓",
                "entry_plan": "等待回踩",
                "risk_control": "跌破止损退出",
            },
            "action_checklist": [
                "✅ 检查项1：多头排列",
                "✅ 检查项2：乖离率合理",
                "✅ 检查项3：量能配合",
            ],
        },
        "phase_decision": {
            "action_window": "开盘后观察",
            "immediate_action": "立即行动",
            "watch_conditions": ["放量确认"],
            "next_check_time": "开盘后",
            "confidence_reason": "等待确认",
            "data_limitations": [],
        },
    }


def _result(**overrides):
    values = {
        "code": "RKLB",
        "name": "Rocket Lab",
        "sentiment_score": 31,
        "trend_prediction": "震荡",
        "operation_advice": "立即行动",
        "decision_type": "hold",
        "confidence_level": "中",
        "action": "watch",
        "action_label": "观望",
        "dashboard": _dashboard(),
        "analysis_summary": "等待确认",
        "current_price": 100.0,
    }
    values.update(overrides)
    return AnalysisResult(**values)


def _overview(score=88):
    return {
        "blocks": [
            {"key": "quote", "status": "available"},
            {"key": "daily_bars", "status": "available"},
            {"key": "technical", "status": "available"},
        ],
        "data_quality": {"overall_score": score, "limitations": []},
    }


def _run_chain(result, *, overview=None, daily_bar_count=126):
    trend = SimpleNamespace(
        quant_factors={"atr_14": 4.0},
        volume_ratio_5d=1.1,
    )
    apply_decision_postchecks(result, trend, None, True, {"phase": "premarket"})
    adjustments = apply_phase_decision_guardrails(
        result,
        market_phase_summary={
            "phase": "premarket",
            "market": "us",
            "is_trading_day": True,
            "is_market_open_now": False,
            "warnings": [],
        },
        analysis_context_pack_overview=overview or _overview(),
        report_language="zh",
        daily_bar_count=daily_bar_count,
    )
    finalize_decision_score(result)
    with mock.patch("src.notification.get_config") as get_config:
        get_config.return_value = Config(
            stock_list=[], report_renderer_enabled=False
        )
        report = NotificationService().generate_dashboard_report(
            [result], report_date="2026-12-11"
        )
    return adjustments, report


def test_legacy_watch_score_wording_and_labeled_sniper_points(caplog):
    result = _result()
    with caplog.at_level(logging.INFO):
        adjustments, report = _run_chain(result)

    assert "structured_wording_normalized" in adjustments
    assert result.sentiment_score == 45
    calibration = result.dashboard["decision_score_calibration"]
    assert calibration["raw_score"] == 31
    assert calibration["adjusted_score"] == 45
    assert calibration["final_action"] == "watch"

    points = result.dashboard["battle_plan"]["sniper_points"]
    assert points == {
        "ideal_buy": 98.0,
        "secondary_buy": 97.0,
        "stop_loss": 96.0,
        "take_profit": 102.0,
    }
    assert "价格（相对现价）" in report
    assert "98.00 (-2.00%)" in report
    assert "97.00 (-3.00%)" in report
    assert "96.00 (-4.00%)" in report
    assert "102.00 (+2.00%)" in report
    assert "开盘关注" in report
    assert "立即行动" not in report
    assert "[A3] sniper decision RKLB" in caplog.text
    assert "[B4] data gate decision RKLB" in caplog.text
    assert "degraded=False" in caplog.text


@pytest.mark.parametrize(
    "action,decision_type,advice,raw,expected",
    [
        ("buy", "buy", "买入", 90, 65),
        ("sell", "sell", "卖出", 10, 35),
        ("add", "buy", "加仓", 90, 65),
        ("reduce", "sell", "减仓", 10, 35),
        ("avoid", "hold", "回避", 90, 59),
        ("alert", "hold", "警惕", 10, 45),
    ],
)
def test_final_score_bands_for_all_actions(
    action, decision_type, advice, raw, expected
):
    result = _result(
        sentiment_score=raw,
        action=action,
        action_label=advice,
        operation_advice=advice,
        decision_type=decision_type,
        dashboard=_dashboard(time_sensitivity="本周内"),
    )
    _, report = _run_chain(result)
    assert result.sentiment_score == expected
    calibration = result.dashboard["decision_score_calibration"]
    assert calibration["raw_score"] == raw
    assert calibration["adjusted_score"] == expected
    assert calibration["final_action"] == action
    assert f"评分 {expected}" in report or f"评分：{expected}" in report or str(expected) in report


def test_unparseable_sniper_points_are_cleared_and_logged(caplog):
    result = _result(
        dashboard=_dashboard(
            time_sensitivity="本周内",
            sniper_points={
                "ideal_buy": "理想买入点：等待确认",
                "stop_loss": "止损位：待定",
                "take_profit": "目标位：未知",
            },
        )
    )
    with caplog.at_level(logging.WARNING):
        _, report = _run_chain(result)
    assert result.dashboard["battle_plan"]["sniper_points"] == {}
    assert result.sniper_points_invalid is True
    assert "位点无效" in report
    assert "unparseable_levels" in caplog.text


def test_skhy_currency_rendering_and_mismatch_note():
    result = _result(
        code="SKHY",
        name="SK hynix ADR",
        sentiment_score=35,
        dashboard=_dashboard(time_sensitivity="本周内"),
        fundamental_context={
            "earnings": {
                "data": {
                    "financial_report": {
                        "report_date": "2026-09-30",
                        "currency": "KRW",
                        "revenue": 269_337_164_000_000,
                        "net_profit_parent": 10_000_000_000_000,
                        "operating_cash_flow": 12_000_000_000_000,
                    },
                    "dividend": {
                        "currency": "KRW",
                        "dividend_currency": "KRW",
                        "price_currency": "USD",
                        "currency_mismatch": True,
                        "ttm_cash_dividend_per_share": 13_750,
                        "ttm_event_count": 4,
                        "ttm_dividend_yield_pct": None,
                        "events": [{"ex_dividend_date": "2026-08-01"}],
                    },
                }
            }
        },
    )
    _, report = _run_chain(result)
    assert "269.34 万亿韩元" in report
    assert "13750.0000 韩元" in report
    assert "分红币种与股价币种不一致（KRW vs USD）" in report
    assert "2693371.64 亿元" not in report
    assert NotificationService._format_amount_cn(1e12, "USD") == "1.00 万亿美元"
    assert NotificationService._format_amount_cn(1e8, "ZZZ") == "1.00 亿ZZZ"
    assert NotificationService._format_per_share(100, "JPY") == "100.0000 日元"


def test_forced_degradation_banner_marker_and_gate_log(caplog):
    result = _result(dashboard=_dashboard(time_sensitivity="本周内"))
    with caplog.at_level(logging.INFO):
        adjustments, report = _run_chain(
            result, overview=_overview(score=60), daily_bar_count=42
        )
    assert "data_degraded" in adjustments
    assert result.dashboard["data_degraded"] is True
    assert '<span style="color:red"><b>⚠️ 以下股票数据不全' in report
    assert "Rocket Lab(RKLB)" in report
    assert "⚠️ 数据不全" in report
    assert "[B4] data gate decision RKLB" in caplog.text
    assert "data_score=60" in caplog.text
    assert "daily_bar_count=42" in caplog.text
    assert "degraded=True" in caplog.text


def test_agent_decision_temperature_is_logged(caplog):
    from src.agent.llm_adapter import LLMToolAdapter

    config = SimpleNamespace(
        agent_litellm_model="",
        litellm_model="openai/qwen-test",
        litellm_fallback_models=[],
        llm_model_list=[],
        llm_temperature=0.7,
        llm_decision_temperature=0.1,
        gemini_api_keys=[],
        anthropic_api_keys=[],
        openai_api_keys=[],
        deepseek_api_keys=[],
        openai_base_url=None,
    )
    adapter = LLMToolAdapter(config=config)
    adapter._router = None
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="agent ok", tool_calls=[])
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    with mock.patch(
        "src.agent.llm_adapter.dispatch_completion", return_value=response
    ) as dispatch, caplog.at_level(logging.INFO):
        result = adapter._call_litellm_model(
            [{"role": "user", "content": "hi"}],
            [],
            "openai/qwen-test",
            decision=True,
        )
    assert result.content == "agent ok"
    assert dispatch.call_args.kwargs["temperature"] == 0.1
    assert "[Temperature] path=agent decision=True" in caplog.text
    assert "requested=0.1 effective=0.1" in caplog.text


def test_transport_temperature_omission_is_logged(caplog):
    from src.llm.native_types import DeploymentSpec
    from src.llm.transport import _apply_deployment_generation_policy

    spec = DeploymentSpec(
        alias="m",
        wire_model="gpt-5",
        protocol="openai_responses",
        provider="openai",
    )
    with caplog.at_level(logging.INFO):
        effective = _apply_deployment_generation_policy(
            spec, {"temperature": 0.1}
        )
    assert "temperature" not in effective
    assert "[Temperature] path=transport model=gpt-5" in caplog.text
    assert "requested=0.1 effective=omitted" in caplog.text
