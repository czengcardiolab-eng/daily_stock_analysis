"""Massive 5 分钟 bar 版美股筹码分布（Volume Profile）。

背景与实测口径（2026-12-22 探针验证）：
- Massive（原 Polygon.io）免费 Basic 档含分钟聚合数据、日终口径、
  5 次调用/分钟；5 分钟 bar 拉 120 个交易日每只约 1.1 万根，
  单次请求（上限 5 万根）即可取回。
- 常规时段（美东 09:30-16:00）分钟量只占日线量约六至八成：
  收盘集合竞价与大宗延迟汇报成交按汇报时间落在 16:00-17:00 的
  bar 里，均价贴近收盘价，价格归属正确。因此取数窗口定为
  美东 09:30-17:00，开盘竞价、盘中、收盘竞价全计入；
  覆盖率实测 SPY 约 91%、QQQ/GLD 约 99%。
- 每根 5 分钟 bar 的成交量按其均价（vw，缺失时用 typical price）
  落入价格桶，粒度远细于日线版的日内均匀分摊。

启用条件：环境变量 MASSIVE_API_KEY 已设置。未设置、取数失败或
数据不足时返回 None，调用方回退日线版 Volume Profile，不中断主流程。
免费档限速 5 次/分钟：模块级锁串行化调用并强制最小间隔，
8 只自选股一轮约多花 1.5 分钟。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, time as dtime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from .realtime_types import ChipDistribution
from .volume_profile import VOLUME_PROFILE_DAYS, compute_chip_from_price_volume

logger = logging.getLogger(__name__)

MASSIVE_BASE_URL = "https://api.massive.com"
MASSIVE_SOURCE = "volume_profile_massive_5m"
# 免费档 5 次/分钟，留余量取 13 秒最小间隔。
MASSIVE_MIN_CALL_INTERVAL_SEC = 13.0
# 120 个交易日约需 175 个自然日窗口（含假期余量）。
MASSIVE_WINDOW_CALENDAR_DAYS = 185
# 数据不足判定：可用交易日少于该值视为取数异常，回退日线版。
MASSIVE_MIN_TRADING_DAYS = 40

_ET = ZoneInfo("America/New_York")
_SESSION_START = dtime(9, 30)
_SESSION_END = dtime(17, 0)
_call_lock = threading.Lock()
_last_call_at = 0.0


def _fetch_5m_bars(code: str, api_key: str) -> list:
    """拉取窗口内全部 5 分钟 bar（分页跟随 next_url）。"""
    end = datetime.now(_ET).date()
    start = end - timedelta(days=MASSIVE_WINDOW_CALENDAR_DAYS)
    url = (
        f"{MASSIVE_BASE_URL}/v2/aggs/ticker/{code}/range/5/minute/"
        f"{start.isoformat()}/{end.isoformat()}"
        "?adjusted=true&sort=asc&limit=50000"
    )
    bars: list = []
    while url:
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        bars.extend(payload.get("results") or [])
        url = payload.get("next_url")
    return bars


def _session_points(bars: list) -> tuple:
    """过滤到美东 09:30-17:00 且只保留最近 VOLUME_PROFILE_DAYS 个交易日。

    Returns:
        (points, price_low, price_high, current_price, last_date, n_days)
        points 为 (均价, 成交量) 列表；数据不足时 points 为空。
    """
    now_et = datetime.now(_ET)
    today = now_et.date()
    by_date: dict = {}
    for bar in bars:
        ts = bar.get("t")
        if not ts:
            continue
        dt = datetime.fromtimestamp(ts / 1000, tz=_ET)
        if not (_SESSION_START <= dt.time() < _SESSION_END):
            continue
        # 当日未收盘完（美东 17:00 前）时不纳入半日数据。
        if dt.date() == today and now_et.time() < _SESSION_END:
            continue
        by_date.setdefault(dt.date(), []).append((dt, bar))
    dates = sorted(by_date)[-VOLUME_PROFILE_DAYS:]
    if len(dates) < MASSIVE_MIN_TRADING_DAYS:
        return [], 0.0, 0.0, 0.0, "", len(dates)

    points = []
    price_low = float("inf")
    price_high = float("-inf")
    current_price = 0.0
    for date in dates:
        for dt, bar in by_date[date]:
            vol = float(bar.get("v") or 0)
            if vol <= 0:
                continue
            vw = bar.get("vw")
            if vw:
                price = float(vw)
            else:
                price = (float(bar["h"]) + float(bar["l"]) + float(bar["c"])) / 3.0
            points.append((price, vol))
            price_low = min(price_low, float(bar["l"]))
            price_high = max(price_high, float(bar["h"]))
            # 现价取最后一日 16:00 前最后一根 bar 的收盘（官方收盘附近），
            # 避免盘后 bar 价格漂移影响获利比例。
            if date == dates[-1] and dt.time() < dtime(16, 0):
                current_price = float(bar["c"])
    if not points:
        return [], 0.0, 0.0, 0.0, "", len(dates)
    if current_price <= 0:
        current_price = points[-1][0]
    return points, price_low, price_high, current_price, dates[-1].isoformat(), len(dates)


def try_massive_chip(code: str) -> Optional[ChipDistribution]:
    """尝试用 Massive 5 分钟 bar 计算筹码分布；不可用时返回 None。

    任何异常都吞掉并记录英文日志，由调用方回退日线版，
    保证单一数据源失败不拖垮分析主流程。
    """
    api_key = os.environ.get("MASSIVE_API_KEY", "").strip()
    if not api_key:
        return None
    global _last_call_at
    try:
        with _call_lock:
            wait = MASSIVE_MIN_CALL_INTERVAL_SEC - (time.monotonic() - _last_call_at)
            if _last_call_at and wait > 0:
                time.sleep(wait)
            try:
                bars = _fetch_5m_bars(code, api_key)
            finally:
                _last_call_at = time.monotonic()
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        logger.warning(f"[MassiveVP] {code} fetch failed, falling back to daily VP: {e}")
        return None
    try:
        points, price_low, price_high, current_price, date_str, n_days = _session_points(bars)
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f"[MassiveVP] {code} bar parsing failed, falling back to daily VP: {e}")
        return None
    if not points:
        logger.warning(
            f"[MassiveVP] {code} only {n_days} usable trading days, "
            "falling back to daily VP"
        )
        return None
    logger.info(
        f"[MassiveVP] {code} using {len(points)} 5m bars over {n_days} trading days "
        f"(ET 09:30-17:00), last date {date_str}"
    )
    return compute_chip_from_price_volume(
        code, points, price_low, price_high, current_price,
        date_str=date_str, source=MASSIVE_SOURCE,
    )
