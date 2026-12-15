# -*- coding: utf-8 -*-
"""Regression tests for the 2026-12-15 Zhipu GLM stream-empty hang.

Run #37: glm-5.3-flash streams returned empty after ~155s, the same-model
non-stream retry then hung until the 300s per-stock timeout, and configured
fallbacks (Groq/SiliconFlow) never ran. Fixes under test:
- GLM defaults to non-stream with a bounded attempt timeout.
- A slow stream failure skips the same-model retry and goes to fallbacks.
- A hanging non-stream attempt times out and falls through.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

from src.analyzer import GeminiAnalyzer, _is_zhipu_glm_model
from src.config import Config


def _make_config(**overrides) -> Config:
    defaults = dict(
        stock_list=["GLD"],
        llm_model_list=[],
        llm_channels=[],
        litellm_config_path=None,
        litellm_model="openai/glm-5.3-flash",
        litellm_fallback_models=["openai/qwen/qwen3.8-27b", "openai/Qwen/Qwen3-8B"],
        llm_temperature=0.3,
        gemini_request_delay=0.0,
        gemini_api_keys=[],
        anthropic_api_keys=[],
        openai_api_keys=["test-key"],
        deepseek_api_keys=[],
        report_language="zh",
        report_integrity_enabled=False,
        config_validate_mode="warn",
    )
    defaults.update(overrides)
    return Config(**defaults)


def _response(text: str, model: str):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_is_zhipu_glm_model_detection():
    assert _is_zhipu_glm_model("openai/glm-5.3-flash")
    assert _is_zhipu_glm_model(
        "openai/custom-alias",
        [{"model_name": "openai/custom-alias",
          "litellm_params": {"model": "openai/custom-alias",
                             "api_base": "https://open.bigmodel.cn/api/paas/v4"}}],
    )
    assert not _is_zhipu_glm_model("openai/qwen/qwen3.8-27b")
    assert not _is_zhipu_glm_model("openai/Qwen/Qwen3-8B")


def test_glm_defaults_to_non_stream_with_bounded_timeout():
    cfg = _make_config()
    analyzer = GeminiAnalyzer(config=cfg)
    calls = []

    def dispatch(model, kwargs, **_kw):
        calls.append((model, dict(kwargs)))
        return _response('{"ok": true}', model)

    with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
            patch("src.analyzer.persist_llm_usage"):
        text, model_used, _usage = analyzer._call_litellm_impl(
            "analyze GLD", {"temperature": 0.1}, stream=True
        )

    assert text == '{"ok": true}'
    assert model_used == "openai/glm-5.3-flash"
    assert len(calls) == 1
    assert not calls[0][1].get("stream")
    assert calls[0][1].get("timeout") == cfg.llm_zhipu_timeout_seconds == 90.0


def test_glm_nonstream_hang_times_out_into_fallback():
    cfg = _make_config(llm_zhipu_timeout_seconds=0.2)
    analyzer = GeminiAnalyzer(config=cfg)
    calls = []

    def dispatch(model, kwargs, **_kw):
        calls.append((model, dict(kwargs)))
        if "glm" in model:
            # Simulate LiteLLM honouring the attempt timeout on a hang.
            time.sleep(kwargs.get("timeout") or 5)
            raise TimeoutError("The read operation timed out")
        return _response('{"ok": true}', model)

    started = time.monotonic()
    with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
            patch("src.analyzer.persist_llm_usage"):
        text, model_used, _usage = analyzer._call_litellm_impl(
            "analyze GLD", {"temperature": 0.1}, stream=True
        )
    elapsed = time.monotonic() - started

    assert text == '{"ok": true}'
    assert model_used == "openai/qwen/qwen3.8-27b"
    assert calls[0][0] == "openai/glm-5.3-flash"
    assert calls[-1][0] == "openai/qwen/qwen3.8-27b"
    assert elapsed < 5  # well inside the 300s per-stock budget


def test_slow_empty_stream_skips_same_model_retry_into_fallback():
    cfg = _make_config(
        litellm_model="openai/some-streaming-model",
        llm_stream_slow_failure_skip_retry_seconds=0.1,
    )
    analyzer = GeminiAnalyzer(config=cfg)
    calls = []

    def dispatch(model, kwargs, **_kw):
        calls.append((model, dict(kwargs)))
        if kwargs.get("stream") and model == "openai/some-streaming-model":
            time.sleep(0.15)  # slow failure, like the ~155s empty GLM stream
            return iter([])  # empty stream -> _LiteLLMStreamError
        if model == "openai/some-streaming-model":
            raise AssertionError("same-model non-stream retry must be skipped")
        return _response('{"ok": true}', model)

    with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
            patch("src.analyzer.persist_llm_usage"):
        text, model_used, _usage = analyzer._call_litellm_impl(
            "analyze GLD", {"temperature": 0.1}, stream=True
        )

    assert text == '{"ok": true}'
    assert model_used == "openai/qwen/qwen3.8-27b"
    assert calls[0][0] == "openai/some-streaming-model"
    assert all(c[0] != "openai/some-streaming-model" for c in calls[1:])


def test_fast_stream_failure_still_retries_same_model_nonstream():
    cfg = _make_config(litellm_model="openai/some-streaming-model")
    analyzer = GeminiAnalyzer(config=cfg)
    calls = []

    def dispatch(model, kwargs, **_kw):
        calls.append((model, dict(kwargs)))
        if kwargs.get("stream"):
            return iter([])  # immediate empty stream (stream unsupported)
        return _response('{"ok": true}', model)

    with patch.object(analyzer, "_dispatch_litellm_completion", side_effect=dispatch), \
            patch("src.analyzer.persist_llm_usage"):
        text, model_used, _usage = analyzer._call_litellm_impl(
            "analyze GLD", {"temperature": 0.1}, stream=True
        )

    assert text == '{"ok": true}'
    assert model_used == "openai/some-streaming-model"
    assert len(calls) == 2
    assert calls[1][1].get("timeout") == cfg.llm_nonstream_retry_timeout_seconds
