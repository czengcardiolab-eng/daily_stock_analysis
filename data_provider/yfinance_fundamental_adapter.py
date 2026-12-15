# -*- coding: utf-8 -*-
"""
Yfinance fundamental adapter for HK/US markets (fail-open).

Mirrors the bundle shape of `AkshareFundamentalAdapter.get_fundamental_bundle`
so it can be plugged into `data_provider.base.get_fundamental_context()`
without changing downstream consumers. Adds HK/US-specific fields:

- ``earnings.financial_report.currency`` — financial statement currency
  (``USD`` / ``HKD`` / ``CNY``) from ``info.financialCurrency``. For HK ADRs
  yfinance commonly reports ``financialCurrency=CNY`` while trades settle in
  HKD, so this differs from the dividend currency below.
- ``earnings.dividend.currency`` — trading / dividend currency from
  ``info.currency`` (e.g. HKD for 0700.HK). Used to suffix 港元/美元/元 for
  per-share cash dividends and to scope the TTM yield denominator.
- ``earnings.dividend.ttm_dividend_yield_pct`` — computed as
  ``ttm_cash_dividend_per_share / latest_price * 100``, both sides in the
  trading currency (info.currentPrice/regularMarketPrice/previousClose).
  ``info.dividendYield`` is only used as a last-resort fallback and is
  passed through as-is (current yfinance reports it in percent units).
- ``belong_boards`` — derived from ``info.sector`` + ``info.industry``; the CN
  pipeline derives it from AkShare 板块名单, this is the HK/US analogue.

This adapter intentionally treats every yfinance call as best-effort and never
raises to caller. Partial data is allowed; downstream `_infer_block_status` will
mark the block as ``partial`` when only some fields are populated.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .us_index_mapping import get_us_stock_yf_symbol
from src.services.market_symbol_utils import normalize_suffix_market_symbol

logger = logging.getLogger(__name__)


_INCOME_REVENUE_KEYS = ("Total Revenue", "TotalRevenue", "Revenue")
_INCOME_NET_PROFIT_KEYS = (
    "Net Income Common Stockholders",
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income",
    "NetIncome",
)
_CASHFLOW_OP_KEYS = (
    "Operating Cash Flow",
    "Cash Flow From Continuing Operating Activities",
    "Total Cash From Operating Activities",
)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:  # NaN guard
        return None
    return result


def _ratio_to_pct(value: Any) -> Optional[float]:
    """yfinance returns ratios as decimal (0.166 = 16.6%); convert to percent."""
    raw = _safe_float(value)
    if raw is None:
        return None
    return round(raw * 100.0, 4)


def _pick_row(df: pd.DataFrame, keys) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for key in keys:
        if key in df.index:
            try:
                return df.loc[key]
            except KeyError:
                continue
    return None


def _latest_value(row: Optional[pd.Series]) -> Optional[float]:
    if row is None or row.empty:
        return None
    try:
        return _safe_float(row.iloc[0])
    except IndexError:
        return None


def _yoy_from_row(row: Optional[pd.Series]) -> Optional[float]:
    """Statement-derived YoY: requires the same quarter one year earlier.

    The prior-year quarter is matched by date (within 45 days), not by
    position, so a quarter missing from the statement cannot shift the base.
    yfinance ``quarterly_*_stmt`` returns 4 quarters by default, so this
    typically returns None and callers fall back to ``info.revenueGrowth`` /
    ``info.earningsGrowth`` (already TTM YoY ratios). Doing QoQ via ``iloc[1]``
    is wrong for seasonal businesses — explicitly refuse it.
    """
    if row is None or row.empty:
        return None
    try:
        dates = pd.to_datetime(row.index)
    except (TypeError, ValueError):
        return None
    series = pd.Series(row.values, index=dates).sort_index(ascending=False)
    latest_date = series.index[0]
    latest = _safe_float(series.iloc[0])
    target = latest_date - pd.DateOffset(years=1)
    candidates = [(abs((d - target).days), d) for d in series.index[1:] if abs((d - target).days) <= 45]
    if not candidates:
        return None
    prev_year = _safe_float(series[min(candidates)[1]])
    if latest is None or prev_year in (None, 0):
        return None
    return round((latest - prev_year) / abs(prev_year) * 100.0, 4)


def _epoch_to_date(value: Any) -> Optional[str]:
    raw = _safe_float(value)
    if raw is None:
        return None
    try:
        return datetime.fromtimestamp(raw, tz=timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _detect_dividend_currency(ticker: Any, info: Dict[str, Any]) -> Optional[str]:
    """A5: detect the dividend currency for ADR mismatch checks (heuristic).

    Order: dividends series attrs ``currency`` (usually empty in yfinance)
    -> financialCurrency-vs-currency heuristic (``financialCurrency`` is the
    financial-statement currency, an approximation of the dividend currency,
    not identical to it; e.g. SKHY KRW financials traded in USD). Returns
    None when undetectable (treated as no mismatch)."""
    try:
        dividends = getattr(ticker, "dividends", None)
    except Exception:
        dividends = None
    if dividends is not None:
        attrs = getattr(dividends, "attrs", None)
        if isinstance(attrs, dict):
            series_currency = str(attrs.get("currency") or "").upper() or None
            if series_currency:
                return series_currency
    financial_currency = str(info.get("financialCurrency") or "").upper() or None
    trading_currency = str(info.get("currency") or "").upper() or None
    if financial_currency and trading_currency and financial_currency != trading_currency:
        return financial_currency
    return None


def _convert_to_yf_symbol(stock_code: str) -> str:
    """Convert internal code to yfinance ticker. Lightweight inline reproduction
    of YFinanceFetcher._convert_stock_code to avoid pulling the full fetcher
    into the fundamental path.
    """
    code = (stock_code or "").strip().upper()
    if not code:
        return code
    yf_symbol = get_us_stock_yf_symbol(code)
    if yf_symbol:
        return yf_symbol
    suffix_symbol = normalize_suffix_market_symbol(code)
    if suffix_symbol:
        return suffix_symbol
    if code.startswith("HK"):
        digits = code[2:].lstrip("0") or "0"
        return f"{digits.zfill(4)}.HK"
    if "." in code:
        return code
    # Assume US ticker by default for non-HK / non-CN callers
    return code


class YfinanceFundamentalAdapter:
    """HK/US fundamental adapter backed by yfinance.

    Returns the same bundle keys as :class:`AkshareFundamentalAdapter` so the
    aggregation in :func:`data_provider.base.get_fundamental_context` can stay
    market-agnostic.
    """

    def get_fundamental_bundle(self, stock_code: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "boards": {},
            "belong_boards": [],
            "source_chain": [],
            "errors": [],
        }

        try:
            import yfinance as yf
        except Exception as exc:
            result["errors"].append(f"import_yfinance:{type(exc).__name__}")
            return result

        symbol = _convert_to_yf_symbol(stock_code)
        if not symbol:
            result["errors"].append("empty_symbol")
            return result

        ticker = yf.Ticker(symbol)
        info: Dict[str, Any] = {}
        try:
            info = ticker.get_info() if hasattr(ticker, "get_info") else (ticker.info or {})
            if not isinstance(info, dict):
                info = {}
        except Exception as exc:
            result["errors"].append(f"info:{type(exc).__name__}:{exc}")
            info = {}

        # Financial statements (income/cashflow) are reported in `financialCurrency`;
        # for HK ADRs that is often CNY even when the stock trades in HKD. Dividends
        # and live price are paid/quoted in `currency` — keep them separate so the
        # renderer can suffix per-block currency tags correctly.
        financial_currency = str(info.get("financialCurrency") or info.get("currency") or "").upper() or None
        dividend_currency = str(info.get("currency") or info.get("financialCurrency") or "").upper() or None
        # A5 (D5): dividend currency detection for ADR mismatch. `info.currency`
        # is the TRADING currency and must not silently stand in for the
        # dividend currency (SKHY: KRW dividends traded in USD). Heuristic:
        # dividends series attrs currency first (usually empty), then
        # financialCurrency-vs-currency — financialCurrency is the financial
        # statement currency, an APPROXIMATION of the dividend currency, not
        # the same thing (to be re-verified against real yfinance payloads).
        detected_dividend_currency = _detect_dividend_currency(ticker, info)

        # ---------------- growth block ----------------
        growth_payload: Dict[str, Any] = {
            "revenue_yoy": _ratio_to_pct(info.get("revenueGrowth")),
            "net_profit_yoy": _ratio_to_pct(info.get("earningsGrowth")),
            "roe": _ratio_to_pct(info.get("returnOnEquity")),
            "gross_margin": _ratio_to_pct(info.get("grossMargins")),
        }
        if any(v is not None for v in growth_payload.values()):
            result["growth"] = growth_payload
            result["source_chain"].append("growth:yfinance.info")

        # ---------------- financial_report ----------------
        report_date: Optional[str] = None
        revenue_latest: Optional[float] = None
        net_profit_latest: Optional[float] = None
        operating_cash_flow_latest: Optional[float] = None
        revenue_row = None
        net_profit_row = None

        try:
            income_df = ticker.quarterly_income_stmt
        except Exception as exc:
            result["errors"].append(f"quarterly_income_stmt:{type(exc).__name__}")
            income_df = None
        if income_df is not None and not income_df.empty:
            try:
                if all(hasattr(col, "to_pydatetime") or isinstance(col, (datetime, pd.Timestamp)) for col in income_df.columns):
                    income_df = income_df.reindex(columns=sorted(income_df.columns, reverse=True))
                first_col = income_df.columns[0]
                ts = pd.to_datetime(first_col, errors="coerce")
                if pd.notna(ts):
                    report_date = ts.date().isoformat()
            except Exception:
                pass
            revenue_row = _pick_row(income_df, _INCOME_REVENUE_KEYS)
            net_profit_row = _pick_row(income_df, _INCOME_NET_PROFIT_KEYS)
            revenue_latest = _latest_value(revenue_row)
            net_profit_latest = _latest_value(net_profit_row)

        try:
            cashflow_df = ticker.quarterly_cashflow
        except Exception as exc:
            result["errors"].append(f"quarterly_cashflow:{type(exc).__name__}")
            cashflow_df = None
        if cashflow_df is not None and not cashflow_df.empty:
            operating_cash_flow_latest = _latest_value(_pick_row(cashflow_df, _CASHFLOW_OP_KEYS))

        # Fallback to TTM aggregates from .info when quarterly statements are
        # unavailable — still produces a non-empty row.
        revenue_from_ttm_fallback = False
        if revenue_latest is None:
            revenue_latest = _safe_float(info.get("totalRevenue"))
            revenue_from_ttm_fallback = revenue_latest is not None
        if operating_cash_flow_latest is None:
            operating_cash_flow_latest = _safe_float(info.get("operatingCashflow"))
        if net_profit_latest is None and revenue_latest is not None:
            margin = _safe_float(info.get("profitMargins"))
            if margin is not None:
                net_profit_latest = revenue_latest * margin

        # Statement-derived YoY (requires the same quarter a year earlier) is preferred
        # over .info ratios; otherwise keep the TTM growth values already set
        # from info.revenueGrowth / info.earningsGrowth above. Refuse QoQ
        # fallback — it produces misleading numbers for seasonal businesses.
        statement_revenue_yoy = _yoy_from_row(revenue_row)
        statement_net_profit_yoy = _yoy_from_row(net_profit_row)
        if statement_revenue_yoy is not None:
            growth_payload["revenue_yoy"] = statement_revenue_yoy
        if statement_net_profit_yoy is not None:
            growth_payload["net_profit_yoy"] = statement_net_profit_yoy
        if any(v is not None for v in growth_payload.values()):
            result["growth"] = growth_payload

        # --- Freshness + unit validation (2026-12-14 repair batch) ---
        # A quarterly period-end older than 120 days means the NEXT quarter
        # ended ~29+ days ago and most filers have reported it (large
        # accelerated filers: 40-day deadline, typically report in 25-35
        # days). The original 150-day threshold missed CRWD on 2026-12-14:
        # period 2026-07-31 was 136 days old while Q3 (ended 2026-10-31)
        # had been filed on 2026-11-23. 120d may flag a slow filer a few
        # days early; that only adds a warning label, never hides data.
        report_age_days = None
        is_stale = False
        if report_date:
            try:
                report_age_days = (datetime.now(timezone.utc).date()
                                   - datetime.fromisoformat(report_date).date()).days
                is_stale = report_age_days > 120
            except (ValueError, TypeError):
                # Unparseable report date: freshness unverified, treat as
                # stale (fail-closed) instead of silently passing.
                is_stale = True
                result["errors"].append("financial_report:freshness_unparseable")
        # info.mostRecentQuarter newer than statement period => statement lag.
        most_recent_quarter = _epoch_to_date(info.get("mostRecentQuarter"))
        if most_recent_quarter and report_date and most_recent_quarter > report_date:
            is_stale = True
            result["errors"].append(
                f"financial_report:statement_lag:{report_date}<{most_recent_quarter}")
        # A past earnings announcement well after this period-end means a
        # newer quarter was reported but the statement fetch lagged (info
        # mostRecentQuarter can itself be stale, as with CRWD). The current
        # period's own earnings land ~25-45 days after period-end, so only
        # announcements >60 days after period-end count. Future timestamps
        # (next scheduled earnings) are ignored.
        if report_date:
            today_iso = datetime.now(timezone.utc).date().isoformat()
            for key in ("earningsTimestampStart", "earningsTimestamp",
                        "earningsTimestampEnd"):
                earnings_date = _epoch_to_date(info.get(key))
                if not earnings_date or earnings_date > today_iso:
                    continue
                try:
                    gap_days = (datetime.fromisoformat(earnings_date).date()
                                - datetime.fromisoformat(report_date).date()).days
                except (ValueError, TypeError):
                    continue
                if gap_days > 60:
                    is_stale = True
                    result["errors"].append(
                        f"financial_report:earnings_after_period:"
                        f"{report_date}<{earnings_date}")
                    break
        if is_stale:
            result["errors"].append(f"financial_report:stale:age_days={report_age_days}")
            logger.warning("[fundamental] %s financial report stale: report_date=%s age=%s",
                           stock_code, report_date, report_age_days)
        # TTM masquerading as a single quarter: quarterly revenue is ~1/4 of
        # TTM totalRevenue; >60% of TTM cannot be one quarter.
        period_type = "ttm" if revenue_from_ttm_fallback else "quarterly"
        info_total_revenue_early = _safe_float(info.get("totalRevenue"))
        if (not revenue_from_ttm_fallback and revenue_latest is not None
                and info_total_revenue_early and info_total_revenue_early > 0
                and revenue_latest > 0.6 * info_total_revenue_early):
            period_type = "ttm_suspected"
            result["errors"].append("financial_report:revenue_ttm_suspected")
            logger.warning("[fundamental] %s revenue %.4g is >60%% of TTM %.4g; "
                           "labelled ttm_suspected, not a single quarter",
                           stock_code, revenue_latest, info_total_revenue_early)
        # Net-profit unit check: implied margin vs info.profitMargins (TTM).
        # A ~10x scale error shows up as an order-of-magnitude margin gap.
        profit_margin = _safe_float(info.get("profitMargins"))
        if net_profit_latest is not None and revenue_latest:
            implied_margin = net_profit_latest / revenue_latest
            # |margin| > 100% is impossible for a real quarter regardless
            # of sign vs TTM margin (catches unit errors when quarterly
            # and TTM margins have opposite signs, e.g. seasonal names).
            unit_suspected = abs(implied_margin) > 1.0 or (
                profit_margin not in (None, 0)
                and implied_margin * profit_margin > 0
                and (implied_margin / profit_margin > 5
                     or implied_margin / profit_margin < 0.2))
            if unit_suspected:
                result["errors"].append(
                    f"financial_report:net_profit_unit_suspected:"
                    f"implied_margin={implied_margin:.4f},info_margin={profit_margin}")
                logger.warning("[fundamental] %s net profit unit suspected "
                               "(implied margin %.4f vs info %s); nulled",
                               stock_code, implied_margin, profit_margin)
                net_profit_latest = None

        financial_report = {
            "report_date": report_date,
            "report_age_days": report_age_days,
            "is_stale": is_stale,
            "most_recent_quarter": most_recent_quarter,
            # Hard flag for guardrail/clamp consumers: stale, TTM-suspected
            # or TTM-fallback figures must not drive valuation scoring.
            # period_type="ttm" (quarterly revenue missing, info.totalRevenue
            # substituted) was previously excluded, so CRWD's 57.45B TTM
            # revenue sat on a 2026-07-31 row with no flag at all.
            "stale_do_not_use": bool(
                is_stale or period_type in ("ttm", "ttm_suspected")),
            "period_type": period_type,
            "revenue": revenue_latest,
            "net_profit_parent": net_profit_latest,
            "operating_cash_flow": operating_cash_flow_latest,
            "roe": growth_payload.get("roe"),
            "currency": financial_currency,
        }
        # A5: revenue magnitude sanity vs info.totalRevenue (same-currency
        # cross-check). A >10x discrepancy between the statement revenue and
        # the info aggregate indicates a scale mix-up (e.g. SKHY 10x distortion);
        # the value is nulled and an error recorded instead of propagating.
        info_total_revenue = _safe_float(info.get("totalRevenue"))
        if (
            revenue_latest is not None
            and info_total_revenue is not None
            and info_total_revenue > 0
            and revenue_latest > 0
        ):
            magnitude_ratio = max(revenue_latest, info_total_revenue) / min(
                revenue_latest, info_total_revenue)
            if magnitude_ratio > 10.0:
                result["errors"].append(
                    f"financial_report:revenue_magnitude:{magnitude_ratio:.1f}"
                )
                logger.warning(
                    "[A5] %s revenue magnitude off by %.1fx vs info.totalRevenue; "
                    "nulled to avoid scale mix-up",
                    stock_code, magnitude_ratio,
                )
                financial_report["revenue"] = None
        if any(financial_report.get(k) not in (None, "")
               for k in ("report_date", "revenue", "net_profit_parent",
                         "operating_cash_flow")):
            result.setdefault("earnings", {})["financial_report"] = financial_report
            result["source_chain"].append("earnings.financial_report:yfinance")

        # ---------------- dividend block ----------------
        events: List[Dict[str, Any]] = []
        as_of_date = datetime.now(timezone.utc).date()
        try:
            div_series = ticker.dividends
        except Exception as exc:
            result["errors"].append(f"dividends:{type(exc).__name__}")
            div_series = None
        if div_series is not None and not div_series.empty:
            # yfinance 1.2.x returns Ticker.dividends as a single-column DataFrame, not a
            # Series; coerce so `.items()` yields (timestamp, value) rather than
            # (column_name, Series). Otherwise every event is dropped (`_safe_float(Series)`
            # -> None) and TTM silently falls back to the annual-rate estimate.
            if hasattr(div_series, "columns"):
                div_series = div_series.iloc[:, 0]
            try:
                cutoff = pd.Timestamp(as_of_date).tz_localize(div_series.index.tz) - pd.Timedelta(days=365)
                for ts, value in div_series.items():
                    per_share = _safe_float(value)
                    if per_share is None or per_share <= 0:
                        continue
                    try:
                        event_date = pd.Timestamp(ts).date().isoformat()
                    except Exception:
                        continue
                    events.append({
                        "event_date": event_date,
                        "ex_dividend_date": event_date,
                        "record_date": None,
                        "announcement_date": None,
                        "cash_dividend_per_share": per_share,
                        "is_pre_tax": True,
                    })
                ttm_events = []
                for item in events:
                    try:
                        event_ts = pd.Timestamp(item["event_date"]).tz_localize(div_series.index.tz)
                    except Exception:
                        continue
                    if event_ts >= cutoff:
                        ttm_events.append(item)
            except Exception as exc:
                result["errors"].append(f"dividend_window:{type(exc).__name__}")
                ttm_events = []
        else:
            ttm_events = []

        ttm_cash = sum(item["cash_dividend_per_share"] for item in ttm_events) if ttm_events else None
        if ttm_cash is None:
            ttm_cash = _safe_float(info.get("trailingAnnualDividendRate"))

        if events or ttm_cash is not None:
            events.sort(key=lambda item: item.get("event_date") or "", reverse=True)
            dividend_payload: Dict[str, Any] = {
                "events": events[:5],
                "ttm_event_count": len(ttm_events),
                "ttm_cash_dividend_per_share": round(ttm_cash, 6) if ttm_cash is not None else None,
                "coverage": "cash_dividend_pre_tax",
                "currency": dividend_currency,
                "as_of": as_of_date.isoformat(),
            }

            # Yield: prefer recomputing from TTM cash / latest price so the
            # numerator and denominator are consistent (and both in the trading
            # currency). yfinance's `info.dividendYield` is now reported in
            # percent units, but past versions returned a ratio and some ADR
            # payloads still drift — keep it as a last-resort passthrough only.
            latest_price = (
                _safe_float(info.get("currentPrice"))
                or _safe_float(info.get("regularMarketPrice"))
                or _safe_float(info.get("previousClose"))
            )
            # A5 (D5): when the dividend currency is detected as different
            # from the trading/price currency (ADR, e.g. SKHY: KRW dividends
            # / USD price), the yield is NOT computed — no FX conversion.
            # The raw TTM cash keeps its ACTUAL currency label; the payload
            # carries currency_mismatch + both currencies and an error is
            # appended (existing string-error convention).
            price_currency = str(info.get("currency") or "").upper() or None
            currency_mismatch = bool(
                detected_dividend_currency
                and price_currency
                and detected_dividend_currency != price_currency
            )
            if currency_mismatch:
                dividend_payload["currency"] = detected_dividend_currency
                dividend_payload["currency_mismatch"] = True
                dividend_payload["dividend_currency"] = detected_dividend_currency
                dividend_payload["price_currency"] = price_currency
                result["errors"].append(
                    f"dividends:currency_mismatch:"
                    f"{detected_dividend_currency}/{price_currency}"
                )
                logger.warning(
                    "[A5] %s dividend currency mismatch: dividends in %s but "
                    "price in %s; yield not computed",
                    stock_code, detected_dividend_currency, price_currency,
                )
            else:
                yield_pct: Optional[float] = None
                if ttm_cash is not None and latest_price not in (None, 0):
                    yield_pct = round(float(ttm_cash) / float(latest_price) * 100.0, 4)
                elif _safe_float(info.get("trailingAnnualDividendYield")) is not None:
                    yield_pct = _ratio_to_pct(info.get("trailingAnnualDividendYield"))
                else:
                    raw_yield = _safe_float(info.get("dividendYield"))
                    if raw_yield is not None:
                        # Pass through as-is; current yfinance already returns percent.
                        yield_pct = round(raw_yield, 4)
                # A5 (D5): hard cap — a computed/passthrough yield above 20%
                # is anomalous (ADR mix-ups produce e.g. 10763%); null it.
                if yield_pct is not None and yield_pct > 20.0:
                    result["errors"].append(
                        f"dividends:yield_out_of_range:{yield_pct}"
                    )
                    logger.warning(
                        "[A5] %s dividend yield %.2f%% exceeds 20%% cap; "
                        "treated as anomalous, not reported",
                        stock_code, yield_pct,
                    )
                    yield_pct = None
                if yield_pct is not None:
                    dividend_payload["ttm_dividend_yield_pct"] = yield_pct
            result.setdefault("earnings", {})["dividend"] = dividend_payload
            result["source_chain"].append("earnings.dividend:yfinance")

        # ---------------- belong_boards (sector + industry) ----------------
        belong_boards: List[Dict[str, Any]] = []
        sector_name = str(info.get("sector") or info.get("sectorDisp") or "").strip()
        if sector_name:
            belong_boards.append({"name": sector_name, "type": "行业"})
        industry_name = str(info.get("industry") or info.get("industryDisp") or "").strip()
        if industry_name and industry_name != sector_name:
            belong_boards.append({"name": industry_name, "type": "概念"})
        if belong_boards:
            result["belong_boards"] = belong_boards
            result["source_chain"].append("belong_boards:yfinance.info")

        has_content = bool(
            result.get("growth")
            or result.get("earnings")
            or result.get("belong_boards")
        )
        result["status"] = "partial" if has_content else "not_supported"
        return result
