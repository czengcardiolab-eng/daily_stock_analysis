# -*- coding: utf-8 -*-
"""Deterministic data-completeness checks (A2 / A8).

Pure functions only: no I/O, no config side effects. They read the shapes that
the real pipeline already produces and return plain values so that both the
guardrail (behaviour) and the report renderer (B4 warning banner) consume the
SAME verdict. Do not duplicate this logic in either caller.

Real shapes (verified against 028350b):
  analysis_context_pack_overview["data_quality"]["overall_score"] -> int
  analysis_context_pack_overview["blocks"] -> list[dict] with "key"/"status"
  bar count is NOT in the overview; the caller passes it in from the df.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Tuple

# D2 thresholds: below "usable" (70) OR daily bars missing/failed OR <60 bars.
DEGRADED_SCORE_THRESHOLD = 70
MIN_DAILY_BARS = 60
DEGRADED_DAILY_STATUSES = {"MISSING", "FETCH_FAILED"}

# A8: a premarket Longbridge quote can carry a partial-session volume ratio
# around 0.01-0.04; treat these and non-positive/absurd values as unusable.
VOLUME_RATIO_MIN = 0.05
VOLUME_RATIO_MAX = 10.0

# Fixed wording deliberately contains NO "缩量"/"放量"/"平量" substring, so a
# downstream "no volume claim when unavailable" assertion can never be
# self-contradictory.
VOLUME_UNAVAILABLE_STATUS = "数据缺失"
VOLUME_UNAVAILABLE_MEANING = "量能数据缺失，无法判断量能状态"


def compute_data_degradation(
    overview: Optional[Mapping[str, Any]],
    daily_bar_count: Optional[int] = None,
) -> Tuple[bool, List[str]]:
    """D2: decide whether a stock's data is degraded, with human reasons.

    Returns (degraded, reasons). Reasons are short Chinese labels suitable for
    the B4 banner (e.g. "缺量能", "日线不足60根"); the caller logs them in
    English separately. Never raises on malformed input — a missing overview
    simply does not contribute a score/state reason, but a daily_bar_count
    below the floor still degrades.
    """
    reasons: List[str] = []
    overview_map = overview if isinstance(overview, Mapping) else {}

    dq = overview_map.get("data_quality")
    if isinstance(dq, Mapping):
        try:
            score = int(dq.get("overall_score"))
        except (TypeError, ValueError):
            score = None
        if score is not None and score < DEGRADED_SCORE_THRESHOLD:
            reasons.append(f"数据评分{score}<70")

    blocks = overview_map.get("blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            key = str(block.get("key") or "").strip()
            status = str(block.get("status") or "").strip().upper()
            if key == "daily_bars" and status in DEGRADED_DAILY_STATUSES:
                reasons.append("日线数据缺失")
                break

    if daily_bar_count is not None:
        try:
            count = int(daily_bar_count)
        except (TypeError, ValueError):
            count = None
        if count is not None and count < MIN_DAILY_BARS:
            reasons.append("日线不足60根")

    return (bool(reasons), reasons)


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def volume_is_unavailable(volume_ratio: Any, turnover_rate: Any = None) -> bool:
    """A8: True when volume signals cannot support a 放量/缩量 claim.

    A ratio of None, <=0, below 0.05 (premarket partial-day artifacts), or
    above 10 (unit/sanity outlier) is unusable. A missing turnover_rate alone
    does NOT invalidate the ratio — the ratio is the primary signal.
    """
    ratio = _as_float(volume_ratio)
    if ratio is None:
        return True
    if ratio <= 0 or ratio < VOLUME_RATIO_MIN or ratio > VOLUME_RATIO_MAX:
        return True
    # turnover_rate is informational only; do not silently discard a valid
    # ratio because turnover is absent (stock split / ADR share-class cases).
    return False


def volume_limitations(volume_unavailable: bool) -> List[str]:
    """Pack-layer limitation text for the data_quality block (A8)."""
    if not volume_unavailable:
        return []
    return ["volume: 量能缺失（盘前部分日成交量）"]
