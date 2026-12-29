# -*- coding: utf-8 -*-
"""Chip failure-reason diagnostics (wave-1 batch 3, diagnostics-only subset).

Verifies the bounded reason-capture helpers ported from upstream 76281891
without changing chip routing, cooldowns, or the Massive 5m calculation.
"""

from __future__ import annotations

from http.client import RemoteDisconnected

from data_provider.realtime_types import (
    chip_error_code,
    chip_unavailable,
    fetch_chip_with_reason,
)


def test_reason_defaults_to_empty_when_provider_says_nothing():
    result, reason = fetch_chip_with_reason(lambda code: None, "GLD")
    assert result is None
    assert reason == "empty"


def test_provider_marker_is_captured():
    def fetch(code):
        chip_unavailable("Unsupported")
        return None

    result, reason = fetch_chip_with_reason(fetch, "600519")
    assert result is None
    assert reason == "Unsupported"


def test_marker_outside_capture_is_noop():
    chip_unavailable("Unsupported")  # must not leak into later captures
    _, reason = fetch_chip_with_reason(lambda code: None, "GLD")
    assert reason == "empty"


def test_capture_resets_after_exception():
    def fetch(code):
        chip_unavailable("ConnectionFailure")
        raise RuntimeError("boom")

    try:
        fetch_chip_with_reason(fetch, "GLD")
    except RuntimeError:
        pass
    _, reason = fetch_chip_with_reason(lambda code: None, "GLD")
    assert reason == "empty"


def test_error_code_classifies_transport_chain():
    try:
        try:
            raise RemoteDisconnected("closed")
        except RemoteDisconnected as inner:
            raise ValueError("wrapper") from inner
    except ValueError as outer:
        assert chip_error_code(outer) == "ConnectionFailure"
    assert chip_error_code(TimeoutError("slow")) == "ConnectionFailure"
    assert chip_error_code(ValueError("bad payload")) == "ProviderError"