# -*- coding: utf-8 -*-
"""
FinnhubFetcher — US market data source (Priority 2)

Data source: Finnhub.io REST API
Rate limit: 60 calls/min (free tier)
Markets: US only
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests

from .base import BaseFetcher, DataFetchError, STANDARD_COLUMNS
from .realtime_types import UnifiedRealtimeQuote, RealtimeSource
from .us_index_mapping import is_us_stock_code

logger = logging.getLogger(__name__)

_FINNHUB_BASE_URL = "https://finnhub.io/api/v1"

INSIDER_TXN_URL = "https://finnhub.io/api/v1/stock/insider-transactions"
INSIDER_SENTIMENT_URL = "https://finnhub.io/api/v1/stock/insider-sentiment"
INSIDER_LOOKBACK_DAYS = 90              # 汇总窗口：近 90 天
INSIDER_OPEN_MARKET_CODES = {"P", "S"}  # 仅统计公开市场：P=买入，S=卖出


class FinnhubFetcher(BaseFetcher):
    name = "FinnhubFetcher"
    priority = 2

    def __init__(self):
        from src.config import get_config
        config = get_config()
        self._api_key = getattr(config, 'finnhub_api_key', None) or os.getenv('FINNHUB_API_KEY')
        if not self._api_key:
            logger.debug("[Finnhub] API key not configured, fetcher disabled")

    def _is_us_stock(self, stock_code: str) -> bool:
        return is_us_stock_code(stock_code)

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        if not self._api_key:
            raise DataFetchError("[Finnhub] API key not configured")
        if not self._is_us_stock(stock_code):
            raise DataFetchError(f"[Finnhub] {stock_code} is not a US stock")

        symbol = stock_code.strip().upper()
        # Finnhub daily candles are stamped at 00:00 UTC, so build the bounds in
        # UTC and make the end bound cover the whole end day.
        start_ts = int(
            datetime.strptime(start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()
        )
        end_ts = int(
            (
                datetime.strptime(end_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
                + timedelta(days=1)
            ).timestamp()
        ) - 1

        url = f"{_FINNHUB_BASE_URL}/stock/candle"
        params = {
            'symbol': symbol,
            'resolution': 'D',
            'from': start_ts,
            'to': end_ts,
            'token': self._api_key,
        }

        try:
            self.random_sleep(0.3, 0.8)
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            raise DataFetchError(f"[Finnhub] HTTP request failed for {symbol}: {e}") from e

        if data.get('s') != 'ok' or not data.get('c'):
            raise DataFetchError(f"[Finnhub] No data returned for {symbol}")

        return pd.DataFrame({
            'c': data['c'],
            'h': data['h'],
            'l': data['l'],
            'o': data['o'],
            't': data['t'],
            'v': data['v'],
        })

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        df['date'] = pd.to_datetime(df['t'], unit='s').dt.date
        df = df.rename(columns={
            'o': 'open', 'h': 'high', 'l': 'low',
            'c': 'close', 'v': 'volume',
        })
        df['pct_chg'] = df['close'].pct_change() * 100
        df['pct_chg'] = df['pct_chg'].fillna(0).round(2)
        df['amount'] = df['volume'] * df['close']
        df['code'] = stock_code

        keep = ['code'] + STANDARD_COLUMNS
        df = df[[col for col in keep if col in df.columns]]
        return df

    def get_realtime_quote(self, stock_code: str) -> Optional[UnifiedRealtimeQuote]:
        if not self._api_key or not self._is_us_stock(stock_code):
            return None

        symbol = stock_code.strip().upper()
        try:
            self.random_sleep(0.3, 0.8)
            resp = requests.get(
                f"{_FINNHUB_BASE_URL}/quote",
                params={'symbol': symbol, 'token': self._api_key},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.warning(f"[Finnhub] Realtime quote failed for {symbol}: {e}")
            return None

        price = data.get('c')
        if not price:
            return None

        prev_close = data.get('pc', 0)
        change_pct = data.get('dp')
        change_amount = data.get('d')
        high = data.get('h')
        low = data.get('l')
        open_price = data.get('o')

        amplitude = None
        if high and low and prev_close and prev_close > 0:
            amplitude = round((high - low) / prev_close * 100, 2)

        return UnifiedRealtimeQuote(
            code=symbol,
            source=RealtimeSource.FALLBACK,
            price=price,
            change_pct=round(change_pct, 2) if change_pct is not None else None,
            change_amount=round(change_amount, 4) if change_amount is not None else None,
            volume=data.get('v'),
            amount=None,
            volume_ratio=None,
            turnover_rate=None,
            amplitude=amplitude,
            open_price=open_price,
            high=high,
            low=low,
            pre_close=prev_close,
        )

    def get_stock_name(self, stock_code: str) -> Optional[str]:
        if not self._api_key or not self._is_us_stock(stock_code):
            return None

        symbol = stock_code.strip().upper()
        try:
            resp = requests.get(
                f"{_FINNHUB_BASE_URL}/search",
                params={'q': symbol, 'token': self._api_key},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.debug(f"[Finnhub] Symbol search failed for {symbol}: {e}")
            return None

        for item in data.get('result', []):
            if item.get('symbol') == symbol and item.get('description'):
                return item['description']
        return None

    def _insider_request(self, url, symbol, days):
        """内幕数据通用请求：无 key / 非美股 / 请求失败 / 结构异常 → None（fail-open，不抛异常）。"""
        if not self._api_key:
            return None
        if not self._is_us_stock(symbol):  # 与 get_realtime_quote 同款市场过滤
            return None
        to_date = datetime.now(timezone.utc).date()
        from_date = to_date - timedelta(days=days)
        params = {
            "symbol": symbol,
            "from": from_date.isoformat(),
            "to": to_date.isoformat(),
            "token": self._api_key,
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("finnhub insider request failed: symbol=%s err=%s", symbol, exc)
            return None
        # transactions 返回 {"data": [...]}；sentiment 外层结构以真实响应为准，两种形态兼容
        rows = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            logger.warning("finnhub insider unexpected payload: symbol=%s", symbol)
            return None
        return rows

    def get_insider_transactions(self, symbol, days=INSIDER_LOOKBACK_DAYS):
        """近 N 天内幕交易明细（原始行，含全部 transactionCode；汇总口径见 get_insider_summary）。"""
        return self._insider_request(INSIDER_TXN_URL, symbol, days)

    def get_insider_sentiment(self, symbol, days=INSIDER_LOOKBACK_DAYS):
        """近 N 天内幕情绪（月度 MSPR 序列，字段 year/month/change/mspr）。"""
        return self._insider_request(INSIDER_SENTIMENT_URL, symbol, days)

    def get_insider_summary(self, symbol, days=INSIDER_LOOKBACK_DAYS):
        """
        近 N 天内幕交易汇总（仅公开市场 P/S），供分析上下文使用。

        口径：股数取 change 绝对值；金额 = change * transactionPrice（change 带符号，卖出为负）；
        net_amount_usd 为净买入金额（正=净买入）。MSPR 取最近一个月，取不到则为 None。
        无 key / 非美股 / 取数失败 → None，调用方必须 fail-open。
        """
        if not self._is_us_stock(symbol):  # 与 get_realtime_quote 同款市场过滤
            return None
        rows = self.get_insider_transactions(symbol, days=days)
        if rows is None:
            return None
        buy_shares = sell_shares = 0
        buy_amount = sell_amount = 0.0
        buy_count = sell_count = 0
        for row in rows:
            code = str(row.get("transactionCode") or "").strip().upper()
            if code not in INSIDER_OPEN_MARKET_CODES:
                continue  # 授予(A)/转换等非公开市场交易不计入
            try:
                change = int(row.get("change") or 0)
                price = float(row.get("transactionPrice") or 0.0)  # price 缺失的行按 0 计入
            except (TypeError, ValueError):
                continue
            if code == "P":
                buy_count += 1
                buy_shares += abs(change)
                buy_amount += change * price
            else:
                sell_count += 1
                sell_shares += abs(change)
                sell_amount += change * price
        summary = {
            "symbol": symbol,
            "window_days": days,
            "buy_txn_count": buy_count,
            "sell_txn_count": sell_count,
            "buy_shares": buy_shares,
            "sell_shares": sell_shares,
            "net_shares": buy_shares - sell_shares,
            "buy_amount_usd": round(buy_amount, 2),
            "sell_amount_usd": round(sell_amount, 2),  # 负值，表示卖出方向金额
            "net_amount_usd": round(buy_amount + sell_amount, 2),
            "latest_mspr": None,
        }
        sentiment = self.get_insider_sentiment(symbol, days=days)
        if sentiment:
            latest = max(sentiment, key=lambda m: (m.get("year") or 0, m.get("month") or 0))
            summary["latest_mspr"] = {
                "year": latest.get("year"),
                "month": latest.get("month"),
                "mspr": latest.get("mspr"),
            }
        return summary
