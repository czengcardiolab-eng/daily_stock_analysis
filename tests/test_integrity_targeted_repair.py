# -*- coding: utf-8 -*-
"""Task C: targeted integrity repair, placeholder visibility, empty-response classification.

Covers:
- merge_integrity_repair only fills missing fields with type-valid values.
- The targeted repair prompt names missing fields and carries a context summary
  instead of the full base prompt.
- analyze() end-to-end (mocked LLM): first answer missing 3 phase_decision fields
  + valid repair answer -> all seven fields present, no placeholders;
  invalid repair answer -> placeholders with explicit report/log markers.
- Empty stream responses are classified separately from interruptions/timeouts.
"""

import json
import logging
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.analyzer import (
    AnalysisResult,
    GeminiAnalyzer,
    _AllModelsFailedError,
    _LiteLLMStreamError,
    apply_placeholder_fill,
    check_content_integrity,
    merge_integrity_repair,
)
from src.config import Config
from src.notification import NotificationService


def _make_config(**overrides) -> Config:
    defaults = dict(
        stock_list=["SKHY"],
        llm_model_list=[],
        llm_channels=[],
        litellm_config_path=None,
        litellm_model="openai/test-model",
        litellm_fallback_models=["openai/fallback-model"],
        llm_temperature=0.3,
        gemini_request_delay=0.0,
        gemini_api_keys=[],
        anthropic_api_keys=[],
        openai_api_keys=["test-key"],
        deepseek_api_keys=[],
        report_language="zh",
        report_integrity_enabled=True,
        report_integrity_retry=1,
        config_validate_mode="warn",
    )
    defaults.update(overrides)
    return Config(**defaults)


def _make_analyzer(**config_overrides) -> GeminiAnalyzer:
    return GeminiAnalyzer(config=_make_config(**config_overrides))


def _base_result(**overrides) -> AnalysisResult:
    defaults = dict(
        code="SKHY",
        name="SKHY",
        trend_prediction="看多",
        sentiment_score=62,
        operation_advice="持有",
        analysis_summary="半导体板块走强，趋势偏多。",
        decision_type="hold",
        dashboard={
            "core_conclusion": {"one_sentence": "持有观察"},
            "intelligence": {"risk_alerts": []},
            "battle_plan": {"sniper_points": {"stop_loss": "100"}},
            "phase_decision": {
                "phase_context": {"phase": "intraday"},
                "immediate_action": "观察",
                "watch_conditions": ["放量突破"],
                "data_limitations": [],
            },
        },
    )
    defaults.update(overrides)
    return AnalysisResult(**defaults)


_MISSING_THREE = [
    "dashboard.phase_decision.action_window",
    "dashboard.phase_decision.next_check_time",
    "dashboard.phase_decision.confidence_reason",
]


def _first_response_payload() -> dict:
    return {
        "stock_name": "SKHY",
        "sentiment_score": 62,
        "trend_prediction": "看多",
        "operation_advice": "持有",
        "decision_type": "hold",
        "confidence_level": "中",
        "analysis_summary": "半导体板块走强，SKHY 趋势偏多。",
        "dashboard": {
            "core_conclusion": {"one_sentence": "持有观察"},
            "intelligence": {"risk_alerts": []},
            "battle_plan": {"sniper_points": {"stop_loss": "100"}},
            "phase_decision": {
                "phase_context": {"phase": "intraday"},
                "immediate_action": "观察",
                "watch_conditions": ["放量突破"],
                "data_limitations": [],
            },
        },
    }


def _good_repair_payload() -> dict:
    return {
        "dashboard": {
            "phase_decision": {
                "action_window": "盘中跟踪",
                "next_check_time": "14:30 ET",
                "confidence_reason": "量价配合，数据齐全",
            }
        }
    }


class TestMergeIntegrityRepair(unittest.TestCase):
    def test_fills_only_missing_fields_and_keeps_existing_values(self) -> None:
        result = _base_result()
        repair = {
            "dashboard": {
                "phase_decision": {
                    "action_window": "盘中跟踪",
                    "next_check_time": "14:30 ET",
                    "confidence_reason": "量价配合",
                    # Not in the missing list: must not overwrite.
                    "immediate_action": "篡改动作",
                }
            }
        }
        applied = merge_integrity_repair(result, repair, _MISSING_THREE)
        self.assertEqual(applied, _MISSING_THREE)
        phase = result.dashboard["phase_decision"]
        self.assertEqual(phase["action_window"], "盘中跟踪")
        self.assertEqual(phase["immediate_action"], "观察")
        ok, missing = check_content_integrity(result, require_phase_decision=True)
        self.assertTrue(ok)
        self.assertEqual(missing, [])

    def test_rejects_invalid_types_and_blank_text(self) -> None:
        result = _base_result()
        repair = {
            "dashboard": {
                "phase_decision": {
                    "action_window": "   ",
                    "next_check_time": 1430,
                    "confidence_reason": None,
                }
            }
        }
        applied = merge_integrity_repair(result, repair, _MISSING_THREE)
        self.assertEqual(applied, [])
        ok, missing = check_content_integrity(result, require_phase_decision=True)
        self.assertFalse(ok)
        self.assertEqual(missing, _MISSING_THREE)

    def test_accepts_flat_dotted_keys_and_unwrapped_dashboard_path(self) -> None:
        result = _base_result()
        repair = {
            "dashboard.phase_decision.action_window": "盘中跟踪",
            "phase_decision": {
                "next_check_time": "14:30 ET",
                "confidence_reason": "量价配合",
            },
        }
        applied = merge_integrity_repair(result, repair, _MISSING_THREE)
        self.assertEqual(applied, _MISSING_THREE)

    def test_creates_phase_decision_when_absent(self) -> None:
        result = _base_result()
        result.dashboard.pop("phase_decision")
        missing = [
            "dashboard.phase_decision.phase_context",
            "dashboard.phase_decision.action_window",
            "dashboard.phase_decision.immediate_action",
            "dashboard.phase_decision.watch_conditions",
            "dashboard.phase_decision.next_check_time",
            "dashboard.phase_decision.confidence_reason",
            "dashboard.phase_decision.data_limitations",
        ]
        repair = {
            "dashboard": {
                "phase_decision": {
                    "phase_context": {"phase": "intraday"},
                    "action_window": "盘中跟踪",
                    "immediate_action": "观察",
                    "watch_conditions": ["放量突破"],
                    "next_check_time": "14:30 ET",
                    "confidence_reason": "量价配合",
                    "data_limitations": [],
                }
            }
        }
        applied = merge_integrity_repair(result, repair, missing)
        self.assertEqual(applied, missing)
        ok, still = check_content_integrity(result, require_phase_decision=True)
        self.assertTrue(ok)
        self.assertEqual(still, [])

    def test_list_and_dict_fields_require_matching_types(self) -> None:
        result = _base_result()
        result.dashboard["phase_decision"] = {
            "action_window": "盘中跟踪",
            "immediate_action": "观察",
            "next_check_time": "14:30 ET",
            "confidence_reason": "量价配合",
        }
        missing = [
            "dashboard.phase_decision.phase_context",
            "dashboard.phase_decision.watch_conditions",
            "dashboard.phase_decision.data_limitations",
        ]
        bad = {"dashboard": {"phase_decision": {
            "phase_context": "intraday",
            "watch_conditions": "放量突破",
            "data_limitations": None,
        }}}
        self.assertEqual(merge_integrity_repair(result, bad, missing), [])
        good = {"dashboard": {"phase_decision": {
            "phase_context": {"phase": "intraday"},
            "watch_conditions": [],
            "data_limitations": [],
        }}}
        self.assertEqual(merge_integrity_repair(result, good, missing), missing)

    def test_non_dict_repair_payload_is_ignored(self) -> None:
        result = _base_result()
        self.assertEqual(merge_integrity_repair(result, None, _MISSING_THREE), [])
        self.assertEqual(merge_integrity_repair(result, "text", _MISSING_THREE), [])


class TestIntegrityRepairPrompt(unittest.TestCase):
    def test_repair_prompt_names_missing_fields_with_context_summary(self) -> None:
        analyzer = _make_analyzer()
        result = _base_result()
        prompt = analyzer._build_integrity_repair_prompt(
            result,
            _MISSING_THREE,
            report_language="zh",
            market_phase_context={"phase": "intraday"},
        )
        for field in _MISSING_THREE:
            self.assertIn(field, prompt)
        self.assertIn("SKHY", prompt)
        self.assertIn("intraday", prompt)
        self.assertIn("观察", prompt)  # existing phase_decision content fed back
        self.assertIn("只输出", prompt)
        self.assertNotIn("输出完整 JSON", prompt)

    def test_repair_prompt_english_variant(self) -> None:
        analyzer = _make_analyzer()
        prompt = analyzer._build_integrity_repair_prompt(
            _base_result(), _MISSING_THREE, report_language="en",
        )
        self.assertIn("ONLY", prompt)
        for field in _MISSING_THREE:
            self.assertIn(field, prompt)

    def test_legacy_complement_prompt_still_requests_full_json(self) -> None:
        analyzer = _make_analyzer()
        prompt = analyzer._build_integrity_complement_prompt(_MISSING_THREE, report_language="zh")
        self.assertIn("输出完整 JSON", prompt)
        for field in _MISSING_THREE:
            self.assertIn(field, prompt)


class TestTargetedRepairAnalyzeFlow(unittest.TestCase):
    """Acceptance: mocked first answer missing 3 fields + repair answer."""

    def _run_analyze(self, analyzer, side_effect):
        context = {
            "code": "SKHY",
            "stock_name": "SKHY",
            "market_phase_context": {"phase": "intraday"},
        }
        with patch.object(analyzer, "_format_prompt", return_value="BASE PROMPT MARKER"), \
                patch.object(analyzer, "_call_litellm", side_effect=side_effect) as call_mock, \
                patch("src.analyzer.persist_llm_usage"):
            result = analyzer.analyze(context)
        return result, call_mock

    def test_valid_repair_merges_back_all_seven_fields_without_placeholders(self) -> None:
        analyzer = _make_analyzer()
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        side_effect = [
            (json.dumps(_first_response_payload(), ensure_ascii=False), "openai/test-model", usage),
            (json.dumps(_good_repair_payload(), ensure_ascii=False), "openai/test-model", usage),
        ]
        result, call_mock = self._run_analyze(analyzer, side_effect)

        ok, missing = check_content_integrity(result, require_phase_decision=True)
        self.assertTrue(ok, f"still missing: {missing}")
        phase = result.dashboard["phase_decision"]
        self.assertEqual(set(phase.keys()), {
            "phase_context", "action_window", "immediate_action",
            "watch_conditions", "next_check_time", "confidence_reason",
            "data_limitations",
        })
        self.assertEqual(phase["action_window"], "盘中跟踪")
        self.assertEqual(phase["next_check_time"], "14:30 ET")
        self.assertEqual(phase["confidence_reason"], "量价配合，数据齐全")
        self.assertIsNone(result.integrity_placeholder_fields)
        for value in phase.values():
            self.assertNotIn("模型未提供", str(value))

        self.assertEqual(call_mock.call_count, 2)
        repair_prompt = call_mock.call_args_list[1].args[0]
        for field in _MISSING_THREE:
            self.assertIn(field, repair_prompt)
        # Targeted repair must not resend the full base prompt.
        self.assertNotIn("BASE PROMPT MARKER", repair_prompt)

    def test_invalid_repair_falls_back_to_placeholders_with_explicit_markers(self) -> None:
        analyzer = _make_analyzer()
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        bad_repair = {"dashboard": {"phase_decision": {
            "action_window": "   ",
            "next_check_time": 1430,
        }}}
        side_effect = [
            (json.dumps(_first_response_payload(), ensure_ascii=False), "openai/test-model", usage),
            (json.dumps(bad_repair, ensure_ascii=False), "openai/test-model", usage),
        ]
        with self.assertLogs("src.analyzer", level="WARNING") as log_ctx:
            result, call_mock = self._run_analyze(analyzer, side_effect)

        phase = result.dashboard["phase_decision"]
        self.assertEqual(phase["action_window"], "模型未提供阶段化行动窗口")
        self.assertEqual(phase["next_check_time"], "模型未提供下一次检查点")
        self.assertEqual(phase["confidence_reason"], "模型未提供阶段化置信度理由")
        self.assertEqual(result.integrity_placeholder_fields, _MISSING_THREE)
        self.assertTrue(any(
            "placeholder_fill applied" in message for message in log_ctx.output
        ), log_ctx.output)

        report = NotificationService().generate_dashboard_report([result])
        self.assertIn("占位符填充", report)
        self.assertIn("完整性提示", report)
        self.assertIn("dashboard.phase_decision.action_window", report)

    def test_repair_call_failure_keeps_original_and_marks_placeholders(self) -> None:
        analyzer = _make_analyzer()
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        side_effect = [
            (json.dumps(_first_response_payload(), ensure_ascii=False), "openai/test-model", usage),
            _AllModelsFailedError("All LLM models failed", last_response_text=None),
        ]
        with self.assertLogs("src.analyzer", level="WARNING") as log_ctx:
            result, call_mock = self._run_analyze(analyzer, side_effect)
        self.assertEqual(call_mock.call_count, 2)
        self.assertEqual(result.integrity_placeholder_fields, _MISSING_THREE)
        self.assertEqual(
            result.dashboard["phase_decision"]["action_window"],
            "模型未提供阶段化行动窗口",
        )
        self.assertTrue(any(
            "targeted repair call failed" in message for message in log_ctx.output
        ), log_ctx.output)
        self.assertTrue(any(
            "placeholder_fill applied" in message for message in log_ctx.output
        ), log_ctx.output)

    def test_zero_retry_budget_goes_straight_to_marked_placeholders(self) -> None:
        analyzer = _make_analyzer(report_integrity_retry=0)
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        side_effect = [
            (json.dumps(_first_response_payload(), ensure_ascii=False), "openai/test-model", usage),
        ]
        with self.assertLogs("src.analyzer", level="WARNING") as log_ctx:
            result, call_mock = self._run_analyze(analyzer, side_effect)
        self.assertEqual(call_mock.call_count, 1)
        self.assertEqual(result.integrity_placeholder_fields, _MISSING_THREE)
        self.assertTrue(any(
            "placeholder_fill applied" in message for message in log_ctx.output
        ), log_ctx.output)

    def test_english_report_marks_placeholders_explicitly(self) -> None:
        result = _base_result(report_language="en")
        ok, missing = check_content_integrity(result, require_phase_decision=True)
        self.assertFalse(ok)
        apply_placeholder_fill(result, missing)
        report = NotificationService().generate_dashboard_report([result])
        self.assertIn("Placeholder-filled", report)
        self.assertIn("Integrity notice", report)

    def test_targeted_repair_keeps_progress_monotonic(self) -> None:
        """Successor intent of test_analyze_integrity_retry_keeps_progress_monotonic:
        progress must stay monotonic through the targeted-repair retry."""
        analyzer = _make_analyzer()
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        side_effect = [
            (json.dumps(_first_response_payload(), ensure_ascii=False), "openai/test-model", usage),
            (json.dumps(_good_repair_payload(), ensure_ascii=False), "openai/test-model", usage),
        ]
        progress_updates = []
        context = {
            "code": "SKHY",
            "stock_name": "SKHY",
            "market_phase_context": {"phase": "intraday"},
        }
        with patch.object(analyzer, "_format_prompt", return_value="BASE PROMPT MARKER"), \
                patch.object(analyzer, "_call_litellm", side_effect=side_effect), \
                patch("src.analyzer.persist_llm_usage"):
            result = analyzer.analyze(
                context,
                progress_callback=lambda p, m: progress_updates.append((p, m)),
            )
        ok, missing = check_content_integrity(result, require_phase_decision=True)
        self.assertTrue(ok, f"still missing: {missing}")
        progresses = [p for p, _ in progress_updates]
        self.assertEqual(progresses, sorted(progresses))
        self.assertTrue(any("补全重试" in m for _, m in progress_updates))

    def test_all_models_invalid_json_still_fills_marked_placeholders(self) -> None:
        """Successor intent of test_analyze_all_models_invalid_json_goes_through_post_processing:
        non-JSON from all models must still run integrity check, placeholder fill
        and usage persistence — no early return."""
        analyzer = _make_analyzer()
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        all_models_error = _AllModelsFailedError(
            "all failed",
            last_response_text="这不是 JSON，而是纯文本分析结果",
            last_model="openai/fallback-model",
            last_usage=usage,
        )
        context = {"code": "SKHY", "stock_name": "SKHY"}
        with patch.object(analyzer, "_format_prompt", return_value="BASE PROMPT MARKER"), \
                patch.object(analyzer, "_call_litellm", side_effect=all_models_error) as call_mock, \
                patch("src.analyzer.persist_llm_usage") as usage_mock, \
                self.assertLogs("src.analyzer", level="WARNING") as log_ctx:
            result = analyzer.analyze(context)
        self.assertFalse(result.success)
        self.assertEqual(call_mock.call_count, 2)  # initial + targeted repair
        self.assertTrue(result.integrity_placeholder_fields)
        self.assertEqual(usage_mock.call_count, 2)
        for call in usage_mock.call_args_list:
            self.assertEqual(call.args[0], usage)
        self.assertTrue(any(
            "placeholder_fill applied" in message for message in log_ctx.output
        ), log_ctx.output)


def _stream_chunk(text: str):
    return SimpleNamespace(
        model="openai/test-model",
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))],
        usage=None,
    )


class TestEmptyResponseClassification:
    def test_empty_stream_is_flagged_as_empty_response(self):
        analyzer = _make_analyzer()
        with pytest.raises(_LiteLLMStreamError) as excinfo:
            analyzer._consume_litellm_stream(iter([]), model="openai/test-model")
        assert excinfo.value.empty_response is True
        assert excinfo.value.partial_received is False

    def test_interrupted_stream_is_not_flagged_as_empty_response(self):
        analyzer = _make_analyzer()

        def _interrupted():
            yield _stream_chunk("partial")
            raise RuntimeError("connection reset")

        with pytest.raises(_LiteLLMStreamError) as excinfo:
            analyzer._consume_litellm_stream(_interrupted(), model="openai/test-model")
        assert excinfo.value.empty_response is False
        assert excinfo.value.partial_received is True

    def test_slow_empty_stream_logs_empty_classification_and_skips_to_fallback(self, caplog):
        cfg = _make_config(
            litellm_model="openai/some-streaming-model",
            llm_stream_slow_failure_skip_retry_seconds=0.05,
        )
        analyzer = GeminiAnalyzer(config=cfg)
        calls = []

        def dispatch(model, kwargs, **_kw):
            calls.append((model, dict(kwargs)))
            if kwargs.get("stream") and model == "openai/some-streaming-model":
                time.sleep(0.08)  # slow failure, like the 77s empty Cloudflare stream
                return iter([])
            if model == "openai/some-streaming-model":
                raise AssertionError("same-model non-stream retry must be skipped")
            return SimpleNamespace(
                model=model,
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
                patch("src.analyzer.persist_llm_usage"), \
                caplog.at_level(logging.WARNING, logger="src.analyzer"):
            text, model_used, _usage = analyzer._call_litellm_impl(
                "analyze SKHY", {"temperature": 0.1}, stream=True
            )

        assert text == '{"ok": true}'
        assert model_used == "openai/fallback-model"
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "stream returned empty response (no content" in m for m in messages
        ), messages
        assert any(
            "stream failed slowly (empty response)" in m for m in messages
        ), messages

    def test_fast_empty_stream_retries_same_model_nonstream(self, caplog):
        cfg = _make_config(litellm_model="openai/some-streaming-model")
        analyzer = GeminiAnalyzer(config=cfg)
        calls = []

        def dispatch(model, kwargs, **_kw):
            calls.append((model, dict(kwargs)))
            if kwargs.get("stream"):
                return iter([])  # immediate empty stream
            return SimpleNamespace(
                model=model,
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
                patch("src.analyzer.persist_llm_usage"), \
                caplog.at_level(logging.WARNING, logger="src.analyzer"):
            text, model_used, _usage = analyzer._call_litellm_impl(
                "analyze SKHY", {"temperature": 0.1}, stream=True
            )

        assert text == '{"ok": true}'
        assert model_used == "openai/some-streaming-model"
        assert len(calls) == 2
        assert not calls[1][1].get("stream")
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "stream returned empty response (no content" in m for m in messages
        ), messages


if __name__ == "__main__":
    unittest.main()
