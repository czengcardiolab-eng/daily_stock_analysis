"""美股筹码分布的 Volume Profile 近似实现。

背景：A 股筹码分布（CYQ）来自交易所逐笔成交，美股没有等价的官方
数据，akshare / tushare / 妙想三家筹码源又全是 A 股专属，导致美股
标的的筹码章节每次都是缺失。本模块用最近 120 个交易日的日线
（high / low / close / volume）按价格区间汇总成交量，近似“筹码
集中在哪个价位”，填充同一份 ChipDistribution 结构，供 pipeline /
邮件的筹码章节直接复用，不改任何调用方。

方法：
- 价格区间取窗口内最低 low 到最高 high，等分 50 个桶；
- 每根日线按其 [low, high] 与各桶的重叠宽度成比例分摊当日成交量
  （日内价格均匀分布假设；只有日线精度时最稳妥的近似）；
- 平均成本 = 以 typical price (high + low + close) / 3 为权重的成交量
  加权均价；
- 获利比例 = 位于现价下方的成交量占比（跨越现价的桶按宽度比例拆分）；
- 90% / 70% 成本区间 = 包含该比例成交量的最窄连续价格区间；
- 集中度 = 区间宽度 / 区间中点（越小越集中，与东财 CYQ 集中度同口径，
  90% 集中度 < 15% 表示筹码集中）。
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from .realtime_types import ChipDistribution

logger = logging.getLogger(__name__)

VOLUME_PROFILE_DAYS = 120
VOLUME_PROFILE_BUCKETS = 50
VOLUME_PROFILE_MIN_BARS = 10


def compute_volume_profile_chip(
    code: str,
    bars: pd.DataFrame,
    current_price: Optional[float] = None,
    date_str: str = "",
) -> Optional[ChipDistribution]:
    """由日线成交量分布计算筹码分布（Volume Profile 近似）。

    Args:
        code: 股票代码。
        bars: 日线 DataFrame，须含 date / high / low / close / volume 列。
        current_price: 现价；不传则用最后一根日线的收盘价。
        date_str: 报告日期；不传则用最后一根日线的日期。

    Returns:
        ChipDistribution（source="volume_profile"），数据不足返回 None。
    """
    if bars is None or bars.empty:
        return None
    required = {"high", "low", "close", "volume"}
    if not required.issubset(set(bars.columns)):
        logger.debug(f"[VolumeProfile] {code} missing columns: {sorted(required - set(bars.columns))}")
        return None

    df = bars.tail(VOLUME_PROFILE_DAYS).copy()
    for col in ("high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["high", "low", "close", "volume"])
    df = df[df["volume"] > 0]
    if len(df) < VOLUME_PROFILE_MIN_BARS:
        logger.debug(f"[VolumeProfile] {code} only {len(df)} usable bars, need >= {VOLUME_PROFILE_MIN_BARS}")
        return None

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    volumes = df["volume"].to_numpy(dtype=float)
    total_volume = float(volumes.sum())
    if total_volume <= 0:
        return None

    price_low = float(lows.min())
    price_high = float(highs.max())

    if current_price is None:
        current_price = float(closes[-1])
    current_price = float(current_price)

    if not date_str:
        if "date" in df.columns:
            date_str = str(df["date"].iloc[-1])
        else:
            date_str = ""

    # 全程横盘：所有筹码都在同一价位。
    if price_high <= price_low:
        profit = 1.0 if current_price >= price_low else 0.0
        return ChipDistribution(
            code=code,
            date=date_str,
            source="volume_profile",
            profit_ratio=profit,
            avg_cost=price_low,
            cost_90_low=price_low,
            cost_90_high=price_low,
            concentration_90=0.0,
            cost_70_low=price_low,
            cost_70_high=price_low,
            concentration_70=0.0,
        )

    n_buckets = VOLUME_PROFILE_BUCKETS
    width = (price_high - price_low) / n_buckets
    # edges[i] 是第 i 个桶的下沿；bucket_volume[i] 是落入该桶的成交量。
    edges = [price_low + i * width for i in range(n_buckets + 1)]
    bucket_volume = [0.0] * n_buckets

    for lo, hi, vol in zip(lows, highs, volumes):
        span = hi - lo
        if span <= 0:
            idx = min(n_buckets - 1, max(0, int((lo - price_low) / width)))
            bucket_volume[idx] += float(vol)
            continue
        first = max(0, int((lo - price_low) / width))
        last = min(n_buckets - 1, int((hi - price_low) / width))
        for idx in range(first, last + 1):
            overlap = min(hi, edges[idx + 1]) - max(lo, edges[idx])
            if overlap > 0:
                bucket_volume[idx] += float(vol) * overlap / span

    # 平均成本：typical price 的成交量加权均价。
    typical = (highs + lows + closes) / 3.0
    avg_cost = float((typical * volumes).sum() / total_volume)

    # 获利比例：现价下方的成交量占比（跨越现价的桶按宽度比例拆分）。
    profit_volume = 0.0
    for idx in range(n_buckets):
        if edges[idx + 1] <= current_price:
            profit_volume += bucket_volume[idx]
        elif edges[idx] < current_price:
            profit_volume += bucket_volume[idx] * (current_price - edges[idx]) / width
    profit_ratio = profit_volume / total_volume if total_volume > 0 else 0.0

    def narrowest_window(target_share: float) -> tuple:
        """包含目标比例成交量的最窄连续价格区间。(low, high, concentration)"""
        target = total_volume * target_share
        # 前缀和 + 双指针：窗口内成交量 >= target 时左端右移找最窄。
        prefix = [0.0]
        for v in bucket_volume:
            prefix.append(prefix[-1] + v)
        best = None  # (width_in_buckets, left, right)
        left = 0
        for right in range(n_buckets):
            while prefix[right + 1] - prefix[left] >= target and left <= right:
                span_buckets = right - left + 1
                if best is None or span_buckets < best[0]:
                    best = (span_buckets, left, right)
                left += 1
        if best is None:
            return price_low, price_high, 0.0
        _, l, r = best
        win_low = edges[l]
        win_high = edges[r + 1]
        mid = (win_low + win_high) / 2.0
        concentration = (win_high - win_low) / mid if mid > 0 else 0.0
        return win_low, win_high, concentration

    cost_90_low, cost_90_high, concentration_90 = narrowest_window(0.90)
    cost_70_low, cost_70_high, concentration_70 = narrowest_window(0.70)

    chip = ChipDistribution(
        code=code,
        date=date_str,
        source="volume_profile",
        profit_ratio=max(0.0, min(1.0, profit_ratio)),
        avg_cost=avg_cost,
        cost_90_low=cost_90_low,
        cost_90_high=cost_90_high,
        concentration_90=concentration_90,
        cost_70_low=cost_70_low,
        cost_70_high=cost_70_high,
        concentration_70=concentration_70,
    )
    logger.info(
        f"[VolumeProfile] {code} date={date_str}: profit_ratio={chip.profit_ratio:.1%}, "
        f"avg_cost={chip.avg_cost:.2f}, 90%_concentration={chip.concentration_90:.2%}, "
        f"70%_concentration={chip.concentration_70:.2%}"
    )
    return chip


def compute_chip_from_price_volume(
    code: str,
    points: list,
    price_low: float,
    price_high: float,
    current_price: float,
    date_str: str = "",
    source: str = "volume_profile",
) -> Optional[ChipDistribution]:
    """由 (价格, 成交量) 点列计算筹码分布（细粒度 Volume Profile）。

    与日线版 compute_volume_profile_chip 的区别：每个点是一根细粒度
    bar 的均价与成交量，直接落入对应价格桶，不做日内均匀分摊。
    价格区间 [price_low, price_high] 等分 VOLUME_PROFILE_BUCKETS 个桶；
    获利比例 / 平均成本 / 90% 与 70% 成本区间 / 集中度口径与日线版一致。
    """
    clean = [(float(p), float(v)) for p, v in points if p and v and float(v) > 0]
    total_volume = sum(v for _, v in clean)
    if not clean or total_volume <= 0:
        return None
    if price_high <= price_low:
        profit = 1.0 if current_price >= price_low else 0.0
        return ChipDistribution(
            code=code, date=date_str, source=source, profit_ratio=profit,
            avg_cost=price_low, cost_90_low=price_low, cost_90_high=price_low,
            concentration_90=0.0, cost_70_low=price_low,
            cost_70_high=price_low, concentration_70=0.0,
        )
    n_buckets = VOLUME_PROFILE_BUCKETS
    width = (price_high - price_low) / n_buckets
    edges = [price_low + i * width for i in range(n_buckets + 1)]
    bucket_volume = [0.0] * n_buckets
    for price, vol in clean:
        idx = min(n_buckets - 1, max(0, int((price - price_low) / width)))
        bucket_volume[idx] += vol
    avg_cost = sum(p * v for p, v in clean) / total_volume
    profit_volume = 0.0
    for idx in range(n_buckets):
        if edges[idx + 1] <= current_price:
            profit_volume += bucket_volume[idx]
        elif edges[idx] < current_price:
            profit_volume += bucket_volume[idx] * (current_price - edges[idx]) / width
    profit_ratio = profit_volume / total_volume

    def narrowest_window(target_share: float) -> tuple:
        target = total_volume * target_share
        prefix = [0.0]
        for v in bucket_volume:
            prefix.append(prefix[-1] + v)
        best = None
        left = 0
        for right in range(n_buckets):
            while prefix[right + 1] - prefix[left] >= target and left <= right:
                span_buckets = right - left + 1
                if best is None or span_buckets < best[0]:
                    best = (span_buckets, left, right)
                left += 1
        if best is None:
            return price_low, price_high, 0.0
        _, l, r = best
        win_low, win_high = edges[l], edges[r + 1]
        mid = (win_low + win_high) / 2.0
        concentration = (win_high - win_low) / mid if mid > 0 else 0.0
        return win_low, win_high, concentration

    cost_90_low, cost_90_high, concentration_90 = narrowest_window(0.90)
    cost_70_low, cost_70_high, concentration_70 = narrowest_window(0.70)
    chip = ChipDistribution(
        code=code, date=date_str, source=source,
        profit_ratio=max(0.0, min(1.0, profit_ratio)), avg_cost=avg_cost,
        cost_90_low=cost_90_low, cost_90_high=cost_90_high,
        concentration_90=concentration_90, cost_70_low=cost_70_low,
        cost_70_high=cost_70_high, concentration_70=concentration_70,
    )
    logger.info(
        f"[VolumeProfile] {code} source={source} date={date_str}: "
        f"profit_ratio={chip.profit_ratio:.1%}, avg_cost={chip.avg_cost:.2f}, "
        f"90%_concentration={chip.concentration_90:.2%}, "
        f"70%_concentration={chip.concentration_70:.2%}"
    )
    return chip
