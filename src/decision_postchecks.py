# -*- coding: utf-8 -*-
"""Deterministic decision post-checks (A3 / A4 / A7).

Pure functions on plain dicts/primitives. The real pipeline calls them from
Step 7.7 where result.dashboard, trend_result and the parsed overview are all
in scope. They never touch AnalysisResult object attributes directly; the
caller assigns the returned values back onto result / dashboard.

Verified real shapes (branch 028350b):
  dashboard["battle_plan"]["sniper_points"] -> dict of numeric/string prices
  dashboard["battle_plan"]["action_checklist"] -> list[str] with "检查项N：" prefix
  dashboard["data_perspective"]["price_position"] -> dict (ma5/ma10/ma20/current_price)
  trend_result.quant_factors -> dict with "atr_14"
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.utils.sniper_points import parse_sniper_value

# D4: minimum distance of buy/stop/target levels from current price = 0.5*ATR(14).
ATR_MIN_DISTANCE_MULTIPLE = 0.5

# D7: single source of truth for sentiment-score bands.
SCORE_BANDS: Dict[str, Tuple[int, int]] = {
    "hold": (45, 59),
    "watch": (45, 59),
    "buy": (35, 65),
    "sell": (35, 65),
    # User-approved action mapping (2026-12-11): add uses the buy band,
    # reduce uses the sell band, and avoid/alert use the watch band.
    "add": (35, 65),
    "reduce": (35, 65),
    "avoid": (45, 59),
    "alert": (45, 59),
}
DEFAULT_BAND: Tuple[int, int] = (45, 59)


def _numeric(value: Any) -> Optional[float]:
    """Extract a finite positive price from a number or a formatted string."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v > 0 else None
    text = str(value)
    # Strip percentage/label parens: "516.00（-0.62%）" -> "516.00"
    for sep in ("（", "("):
        if sep in text:
            text = text.split(sep, 1)[0]
    text = text.replace(",", "").replace("，", "").strip()
    for unit in ("元", "USD", "US$", "$", "¥", "￥", "₩"):
        text = text.replace(unit, "").strip()
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def adjust_sniper_points(
    sniper_points: Any,
    *,
    current_price: Any,
    atr_14: Any,
) -> Tuple[Dict[str, float], List[str]]:
    """A3 (D4): enforce min distance 0.5*ATR(14), keep levels NUMERIC.

    Buy/secondary/stop are pushed DOWN away from the price; take-profit is
    pushed UP. The take-profit condition is ``(tp - price) < min_dist`` — the
    v1 bug used ``(price - tp) < min_dist`` which is always true for a healthy
    target above the price and destroyed it. After pushing, if stop<buy<target
    still fails, sniper_points is emptied and an "invalid" diagnostic is
    returned (never invent a model-made level).

    Returns (adjusted_dict, diagnostics). Prices stay numeric; percentages are
    rendered only where the report already shows them.
    """
    diags: List[str] = []
    if not isinstance(sniper_points, dict) or not sniper_points:
        return ({}, [])
    parsed_levels = {
        name: parse_sniper_value(sniper_points.get(name))
        for name in ("ideal_buy", "secondary_buy", "stop_loss", "take_profit")
    }
    if all(level is None for level in parsed_levels.values()):
        # Never silently keep model text that none of the deterministic
        # parsers can read: surface it in logs and let the caller clear the
        # invalid points instead of rendering unverified levels.
        return ({}, ["unparseable_levels"])
    price = _numeric(current_price)
    atr = _numeric(atr_14)
    if price is None or atr is None:
        return ({}, ["atr_or_price_missing"])

    min_dist = ATR_MIN_DISTANCE_MULTIPLE * atr
    adjusted: Dict[str, float] = {}
    for name in ("ideal_buy", "secondary_buy", "stop_loss", "take_profit"):
        lvl = parsed_levels.get(name)
        if lvl is None:
            continue
        if name == "take_profit":
            # CORRECT sign: only push when the target is within min_dist ABOVE
            # the price (or below it). A legit target far above is untouched.
            if (lvl - price) < min_dist:
                adjusted[name] = round(price + min_dist, 4)
                diags.append(f"{name}_pushed_up")
            else:
                adjusted[name] = lvl
        else:
            # Buy/secondary/stop pushed DOWN to price - min_dist whenever they
            # are too close to (or above) the price.
            if (lvl - price) > -min_dist:
                adjusted[name] = round(price - min_dist, 4)
                diags.append(f"{name}_pushed_down")
            else:
                adjusted[name] = lvl

    # Order repair after push: stop < buy, secondary < buy (both at least one
    # min_dist below), then buy < take-profit.
    buy = adjusted.get("ideal_buy")
    if buy is not None:
        for below in ("stop_loss", "secondary_buy"):
            lvl = adjusted.get(below)
            if lvl is not None and lvl >= buy:
                adjusted[below] = round(buy - min_dist, 4)
                diags.append(f"{below}_order_repaired")
    buy = adjusted.get("ideal_buy")
    stop = adjusted.get("stop_loss")
    target = adjusted.get("take_profit")
    if None not in (buy, stop, target) and not (stop < buy < target):
        diags.append("inverted_after_push")
        return ({}, diags)
    return (adjusted, diags)


def clamp_sentiment_score(score: Any, decision_type: str) -> Tuple[int, int, str]:
    """D7: unify band clamping for ALL final sentiment scores.

    Returns (adjusted, raw, band_name). The caller records raw/adjusted via
    _record_decision_score_calibration. hold/watch/avoid/alert -> [45,59],
    buy/sell/add/reduce -> [35,65]. This makes the keyword fallback's 65/35
    land inside the buy/sell band (Lam decision (3): 65/35 may still appear).
    """
    try:
        raw = int(score)
    except (TypeError, ValueError):
        raw = 50
    key = str(decision_type or "watch").strip().lower()
    lo, hi = SCORE_BANDS.get(key, DEFAULT_BAND)
    adjusted = min(hi, max(lo, raw))
    return (adjusted, raw, key if key in SCORE_BANDS else "watch")


# A4 checklist item prefixes (two ZH sets + EN set all use these labels).
CHECKLIST_BULL_ALIGN = "检查项1："
CHECKLIST_BIAS = "检查项2："
CHECKLIST_VOLUME = "检查项3："


def override_checklist(
    checklist: Any,
    *,
    ma5: Any,
    ma10: Any,
    ma20: Any,
    bias_ma5: Any,
    volume_unavailable: bool,
) -> Tuple[List[str], List[str]]:
    """A4: deterministically fill check items 1/2/3; leave 4/5/6 to the model.

    Only replaces list elements whose text begins with the known prefixes, so
    both ZH schema variants and the EN schema are covered. Returns the new
    list plus diagnostics. Items 4/5/6 pass through unchanged.
    """
    diags: List[str] = []
    if not isinstance(checklist, list):
        return ([], ["checklist_not_list"])
    new_list: List[str] = []
    m5, m10, m20 = _numeric(ma5), _numeric(ma10), _numeric(ma20)
    marks = ("✅", "⚠️", "❌")
    for item in checklist:
        text = str(item)
        # Real items look like "✅ 检查项1：多头排列". Strip any leading mark
        # so we can replace it rather than stack a second emoji on top.
        core = text.strip()
        for mark in marks:
            if core.startswith(mark):
                core = core[len(mark):].strip()
                break

        if CHECKLIST_BULL_ALIGN in core and None not in (m5, m10, m20):
            bull = m5 > m10 > m20
            new_list.append(f"{'✅' if bull else '❌'} {core}")
            diags.append("item1_ma_alignment")
            continue
        if CHECKLIST_BIAS in core:
            bias = _as_bias(bias_ma5)
            if bias is not None:
                mark = "✅" if abs(bias) <= 2 else ("⚠️" if abs(bias) <= 5 else "❌")
                new_list.append(f"{mark} {core}")
                diags.append("item2_bias")
                continue
        if CHECKLIST_VOLUME in core and volume_unavailable:
            new_list.append(f"⚠️ {core}")
            diags.append("item3_volume")
            continue
        new_list.append(text)
    return (new_list, diags)


def _as_bias(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
