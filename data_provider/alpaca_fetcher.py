# -*- coding: utf-8 -*-
"""
AlpacaFetcher — US market data source (Priority 1)

DRAFT — not yet placed into the repo. Written 2026-12-05 against
daily_stock_analysis main @ c7c3a40, modelled line-for-line on
data_provider/finnhub_fetcher.py (same BaseFetcher contract).

Data source: Alpaca Market Data API (https://data.alpaca.markets)
Rate limit: 200 calls/min historical data (free Basic tier), no published
    daily cap. A daily run needs ~8 bars calls + ~8 snapshot calls.
Markets: US only (stocks & ETFs; NO index values such as ^GSPC — the
    pipeline's US-index leg stays on YfinanceFetcher, unchanged).

Endpoints verified 2026-12-05 against Alpaca's own docs / API reference
(see IMPLEMENTATION_NOTES.md §6 for sources):
- GET /v2/stocks/bars?symbols=SPY&timeframe=1Day&start=YYYY-MM-DD
        &end=YYYY-MM-DD&limit=10000&adjustment=all&feed=sip&sort=asc
  -> {"bars": {"SPY": [{"t","o","h","l","c","v","n","vw"}, ...]},
      "next_page_token": "..."}   (absent when no more pages)
- GET /v2/stocks/{symbol}/snapshot
  -> {"latestTrade": {"t","p","s","x","c","z","i"},
      "latestQuote": {"t","ax","ap","as","bx","bp","bs","c","z"},
      "minuteBar": {...}, "dailyBar": {"t","o","h","l","c","v","n","vw"},
      "prevDailyBar": {...}}
- GET /v1beta1/news?symbols=SPY&start=&end=&limit=10&sort=desc
  -> {"news": [{"id","headline","summary","author","created_at","url",
                "symbols","source"}], "next_page_token": ...}  (max limit 50)

Auth: request headers APCA-API-KEY-ID / APCA-API-SECRET-KEY.
Paper-account keys work for the Market Data API on the same host.

Free Basic behaviour baked into this draft:
- SIP consolidated bars go back to 2016; SIP data newer than 15 minutes is
  NOT served on free (HTTP 403). The pipeline runs at 18:00 Beijing
  (05:00-06:00 ET, market closed), so every bar requested is hours old.
- feed=sip is passed explicitly so closes are consolidated closes, not
  IEX-only prints. If a free key ever 403s on feed=sip, drop the param
  (account default feed) — see _fetch_raw_data.
- No fundamentals, no server-side indicators, no symbol-name endpoint:
  get_stock_name is intentionally NOT implemented (names keep coming from
  YfinanceFetcher / the static map), and volume_ratio / turnover_rate /
  pe_ratio / pb_ratio / market-cap fields stay None for Alpaca quotes —
  the manager's existing supplement step fills what it can from Yfinance.
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from .base import BaseFetcher, DataFetchError, STANDARD_COLUMNS
from .realtime_types import ChipDistribution, UnifiedRealtimeQuote, RealtimeSource, safe_float
from .us_index_mapping import is_us_stock_code
from .massive_volume_profile import try_massive_chip
from .volume_profile import VOLUME_PROFILE_DAYS, compute_volume_profile_chip

logger = logging.getLogger(__name__)

_ALPACA_BASE_URL = "https://data.alpaca.markets"


def _alpaca_credentials(config: Any = None) -> Tuple[Optional[str], Optional[str]]:
    """Read Alpaca key id + secret from runtime config, else environment.

    Mirrors the Finnhub pattern (config attr first, os.getenv fallback).
    Env/secret names use underscores (APCA_API_KEY_ID): GitHub secret names
    only allow letters, digits and underscores, so hyphens are not usable.
    """
    key_id = None
    secret = None
    if config is not None:
        key_id = getattr(config, "alpaca_api_key_id", None)
        secret = getattr(config, "alpaca_api_secret_key", None)
    key_id = (key_id or os.getenv("APCA_API_KEY_ID") or "").strip() or None
    secret = (secret or os.getenv("APCA_API_SECRET_KEY") or "").strip() or None
    return key_id, secret


class AlpacaFetcher(BaseFetcher):
    name = "AlpacaFetcher"
    # Lowest number = tried first. US chain: Finnhub=2 / AlphaVantage=3 /
    # Yfinance=4 / Longbridge=5. 1 makes Alpaca the US primary; the runtime
    # US chains pin it first anyway (see IMPLEMENTATION_NOTES.md §2).
    priority = int(os.getenv("ALPACA_PRIORITY", "1"))

    def __init__(self):
        from src.config import get_config
        config = get_config()
        self._api_key_id, self._api_secret_key = _alpaca_credentials(config)
        if not self._api_key_id or not self._api_secret_key:
            logger.debug("[Alpaca] API credentials not configured, fetcher disabled")

    @classmethod
    def has_configured_credentials(cls, config: Any = None) -> bool:
        """Return True when both the key id and the secret are present.

        Used by DataFetcherManager._init_default_fetchers to decide whether
        to instantiate this fetcher at all (same pattern as
        LongbridgeFetcher.has_configured_credentials).
        """
        if config is None:
            try:
                from src.config import get_config
                config = get_config()
            except Exception:
                config = None
        key_id, secret = _alpaca_credentials(config)
        return bool(key_id and secret)

    def _is_us_stock(self, stock_code: str) -> bool:
        return is_us_stock_code(stock_code)

    @property
    def _headers(self) -> Dict[str, str]:
        return {
            "APCA-API-KEY-ID": self._api_key_id or "",
            "APCA-API-SECRET-KEY": self._api_secret_key or "",
        }

    def _get(self, path: str, params: Dict[str, Any], timeout: int = 15) -> Dict[str, Any]:
        """Single authenticated GET against the Alpaca data host.

        Raises DataFetchError (so the manager fails over) on any HTTP or
        transport error. A 401/403 is surfaced explicitly: on the free plan
        a 403 can also mean "SIP data newer than 15 minutes" rather than a
        bad key — the caller decides whether to retry without feed=sip.
        """
        url = f"{_ALPACA_BASE_URL}{path}"
        try:
            self.random_sleep(0.2, 0.5)
            resp = requests.get(url, headers=self._headers, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "?"
            raise DataFetchError(
                f"[Alpaca] HTTP {status} for {path}: {e}"
            ) from e
        except Exception as e:
            raise DataFetchError(f"[Alpaca] HTTP request failed for {path}: {e}") from e

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        if not self._api_key_id or not self._api_secret_key:
            raise DataFetchError("[Alpaca] API credentials not configured")
        if not self._is_us_stock(stock_code):
            raise DataFetchError(f"[Alpaca] {stock_code} is not a US stock")

        symbol = stock_code.strip().upper()
        # start/end accept plain YYYY-MM-DD and are INCLUSIVE (unlike the
        # Finnhub unix-timestamp bounds, no +1 day adjustment is needed).
        params: Dict[str, Any] = {
            "symbols": symbol,
            "timeframe": "1Day",
            "start": start_date,
            "end": end_date,
            "limit": 10000,
            "adjustment": "all",  # split+dividend adjusted closes, matching
            "feed": "sip",        # yfinance (adjusted) / Longbridge (ForwardAdjust)
            "sort": "asc",
        }
        rows: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        try:
            for _page in range(20):  # ~60-120 rows expected; loop is belt & braces
                if page_token:
                    params["page_token"] = page_token
                data = self._get("/v2/stocks/bars", params)
                bars = (data.get("bars") or {}).get(symbol) or []
                rows.extend(bars)
                page_token = data.get("next_page_token")
                if not page_token:
                    break
        except DataFetchError as exc:
            # A1: a 403 on the bars endpoint often means "SIP data newer than
            # 15 minutes" on the free plan (see _get). Retry ONCE without the
            # feed param (account default feed), same everything else; a
            # second failure propagates into the existing failover chain.
            if "HTTP 403" not in str(exc):
                raise
            retry_params = {k: v for k, v in params.items() if k != "page_token"}
            retry_params.pop("feed", None)
            logger.warning(
                "[Alpaca] bars 403 for %s: retrying once without feed param "
                "(account default feed)", symbol
            )
            # A1 fix: reset rows before the retry. A 403 mid-pagination
            # would otherwise re-fetch page 1 and double-count its bars.
            rows = []
            for _page in range(20):
                data = self._get("/v2/stocks/bars", retry_params)
                bars = (data.get("bars") or {}).get(symbol) or []
                rows.extend(bars)
                page_token = data.get("next_page_token")
                if not page_token:
                    break
                retry_params["page_token"] = page_token

        if not rows:
            raise DataFetchError(f"[Alpaca] No data returned for {symbol}")

        return pd.DataFrame({
            "t": [b.get("t") for b in rows],
            "o": [b.get("o") for b in rows],
            "h": [b.get("h") for b in rows],
            "l": [b.get("l") for b in rows],
            "c": [b.get("c") for b in rows],
            "v": [b.get("v") for b in rows],
        })

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        # Bar timestamps are RFC3339 at midnight ET ("2021-01-04T05:00:00Z");
        # the UTC calendar date equals the ET trading date.
        df["date"] = pd.to_datetime(df["t"]).dt.date
        df = df.rename(columns={
            "o": "open", "h": "high", "l": "low",
            "c": "close", "v": "volume",
        })
        df["pct_chg"] = df["close"].pct_change() * 100
        df["pct_chg"] = df["pct_chg"].fillna(0).round(2)
        df["amount"] = df["volume"] * df["close"]
        df["code"] = stock_code

        keep = ["code"] + STANDARD_COLUMNS
        df = df[[col for col in keep if col in df.columns]]
        return df

    def get_realtime_quote(self, stock_code: str) -> Optional[UnifiedRealtimeQuote]:
        if not self._api_key_id or not self._api_secret_key:
            return None
        if not self._is_us_stock(stock_code):
            return None

        symbol = stock_code.strip().upper()
        try:
            snap = self._get(f"/v2/stocks/{symbol}/snapshot", {})
        except DataFetchError as e:
            logger.warning(f"[Alpaca] Snapshot failed for {symbol}: {e}")
            snap = None

        if snap:
            quote = self._quote_from_snapshot(symbol, snap)
            if quote is not None and quote.has_basic_data():
                return quote

        # Snapshot unusable (e.g. free-plan 403 on fresh SIP data, or an
        # empty pre-market snapshot): fall back to the last two daily bars.
        return self._quote_from_bars(symbol)

    def _quote_from_snapshot(
        self, symbol: str, snap: Dict[str, Any]
    ) -> Optional[UnifiedRealtimeQuote]:
        trade = snap.get("latestTrade") or {}
        daily_bar = snap.get("dailyBar") or {}
        prev_bar = snap.get("prevDailyBar") or {}

        price = safe_float(trade.get("p"))
        if price is None or price <= 0:
            price = safe_float(daily_bar.get("c"))
        if price is None or price <= 0:
            price = safe_float(prev_bar.get("c"))
        if price is None or price <= 0:
            return None

        prev_close = safe_float(prev_bar.get("c"))

        # OHLCV from the bar of the same session as the latest trade.
        # At 18:00 Beijing (05:00-06:00 ET, pre-market) dailyBar is the last
        # completed session and prevDailyBar the one before; the date check
        # keeps the fields consistent either way.
        bar = self._session_bar(trade, daily_bar, prev_bar)

        open_price = safe_float(bar.get("o")) if bar else None
        high = safe_float(bar.get("h")) if bar else None
        low = safe_float(bar.get("l")) if bar else None
        volume = bar.get("v") if bar else None
        try:
            volume = int(volume) if volume is not None else None
        except (TypeError, ValueError):
            volume = None

        change_amount = None
        change_pct = None
        amplitude = None
        if prev_close and prev_close > 0:
            change_amount = round(price - prev_close, 4)
            change_pct = round((price - prev_close) / prev_close * 100, 2)
            if high is not None and low is not None:
                amplitude = round((high - low) / prev_close * 100, 2)

        return UnifiedRealtimeQuote(
            code=symbol,
            source=RealtimeSource.ALPACA,  # NEW enum member — see notes §2.1
            price=price,
            change_pct=change_pct,
            change_amount=change_amount,
            volume=volume,
            amount=None,          # Alpaca snapshot has no turnover amount
            volume_ratio=None,    # needs a 5-day average volume; the manager's
            turnover_rate=None,   # supplement step may fill these from Yfinance
            amplitude=amplitude,
            open_price=open_price,
            high=high,
            low=low,
            pre_close=prev_close,
            provider_timestamp=trade.get("t"),  # ISO 8601; manager enriches staleness
        )

    @staticmethod
    def _bar_date(bar: Dict[str, Any]) -> Optional[str]:
        """Trading date (UTC == ET date for midnight-ET bar stamps) or None."""
        ts = bar.get("t")
        if not ts:
            return None
        try:
            return pd.to_datetime(ts).date().isoformat()
        except Exception:
            return None

    def _session_bar(
        self,
        trade: Dict[str, Any],
        daily_bar: Dict[str, Any],
        prev_bar: Dict[str, Any],
    ) -> Dict[str, Any]:
        trade_date = None
        if trade.get("t"):
            try:
                trade_date = pd.to_datetime(trade["t"]).date().isoformat()
            except Exception:
                trade_date = None
        if trade_date:
            if self._bar_date(daily_bar) == trade_date:
                return daily_bar
            if self._bar_date(prev_bar) == trade_date:
                return prev_bar
        return daily_bar or prev_bar or {}

    def _quote_from_bars(self, symbol: str) -> Optional[UnifiedRealtimeQuote]:
        """Last-two-daily-bars quote. Used only when the snapshot is unusable."""
        end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        start = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
        try:
            raw = self._fetch_raw_data(symbol, start, end)
            df = self._normalize_data(raw, symbol)
        except DataFetchError as e:
            logger.warning(f"[Alpaca] Bars fallback failed for {symbol}: {e}")
            return None
        if df is None or len(df) < 1:
            return None

        last = df.iloc[-1]
        prev_close = float(df.iloc[-2]["close"]) if len(df) >= 2 else None
        price = float(last["close"])
        change_amount = None
        change_pct = None
        amplitude = None
        if prev_close and prev_close > 0:
            change_amount = round(price - prev_close, 4)
            change_pct = round((price - prev_close) / prev_close * 100, 2)
            if last.get("high") is not None and last.get("low") is not None:
                amplitude = round(
                    (float(last["high"]) - float(last["low"])) / prev_close * 100, 2
                )

        return UnifiedRealtimeQuote(
            code=symbol,
            source=RealtimeSource.ALPACA,
            price=price,
            change_pct=change_pct,
            change_amount=change_amount,
            volume=int(last["volume"]) if last.get("volume") is not None else None,
            amount=None,
            volume_ratio=None,
            turnover_rate=None,
            amplitude=amplitude,
            open_price=float(last["open"]) if last.get("open") is not None else None,
            high=float(last["high"]) if last.get("high") is not None else None,
            low=float(last["low"]) if last.get("low") is not None else None,
            pre_close=prev_close,
        )

    def get_news(
        self, stock_code: str, limit: int = 10, days: int = 3
    ) -> List[Dict[str, Any]]:
        """Fetch recent news for one US symbol from Alpaca.

        NOT part of the BaseFetcher contract and NOT called by the analyzer:
        the pipeline's news still comes from Tavily search. This is a
        standalone utility for future use / manual checks. Articles carry
        headline/summary/source/URL, no sentiment score, no full body
        (Benzinga feed, history back to 2015).
        """
        if not self._api_key_id or not self._api_secret_key:
            return []
        if not self._is_us_stock(stock_code):
            return []

        symbol = stock_code.strip().upper()
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        params: Dict[str, Any] = {
            "symbols": symbol,
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": max(1, min(int(limit), 50)),
            "sort": "desc",
        }
        try:
            data = self._get("/v1beta1/news", params)
        except DataFetchError as e:
            logger.warning(f"[Alpaca] News failed for {symbol}: {e}")
            return []

        out: List[Dict[str, Any]] = []
        for item in data.get("news") or []:
            if not item.get("headline"):
                continue
            out.append({
                "id": item.get("id"),
                "headline": item.get("headline"),
                "summary": item.get("summary") or "",
                "author": item.get("author") or "",
                "source": item.get("source") or "",
                "url": item.get("url") or "",
                "published_at": item.get("created_at") or "",
                "symbols": item.get("symbols") or [symbol],
            })
        return out

    def get_chip_distribution(self, stock_code: str) -> Optional[ChipDistribution]:
        """美股筹码分布（Volume Profile 近似）。

        美股没有 A 股 CYQ 那样的官方筹码数据：用最近 120 个交易日的日线
        成交量按价格区间汇总，近似筹码集中价位（见 volume_profile.py）。
        仅对美股代码生效；A 股 / 港股仍由 akshare / tushare / 妙想的
        CYQ 实现提供，避免本近似值遮挡真实筹码数据。
        """
        if not self._is_us_stock(stock_code):
            return None
        # 优先 Massive 5 分钟 bar 版（需 MASSIVE_API_KEY）；不可用回退日线版。
        chip = try_massive_chip(stock_code)
        if chip is not None:
            return chip
        try:
            bars = self.get_daily_data(stock_code, days=VOLUME_PROFILE_DAYS)
        except Exception as e:
            logger.debug(f"[Alpaca] Volume profile bars failed for {stock_code}: {e}")
            return None
        if bars is None or bars.empty:
            return None
        try:
            return compute_volume_profile_chip(stock_code, bars)
        except Exception as e:
            logger.debug(f"[Alpaca] Volume profile failed for {stock_code}: {e}")
            return None
