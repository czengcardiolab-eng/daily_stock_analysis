#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch-replay DSA scoring prompts on historical dates via Zhipu GLM.

Purpose: consume expiring Zhipu free-token packs with useful output --
historical score calibration data (score vs forward 5/10-day returns).

Design notes:
- Reuses the canonical DSA score scale (src.schemas.decision_scale) and the
  repo YfinanceFetcher for daily bars. Longbridge is the production primary
  source, but its credentials/session are not available to a plain batch
  job and historical replay only needs daily OHLCV, so Yfinance (the repo
  cross-check source) is used; the data source is recorded per result.
- Prompts are anonymized to reduce hindsight bias: no ticker, no company
  name, no calendar dates (relative T-n indices), prices normalized so the
  last close = 100. This lowers but cannot eliminate look-ahead bias.
- Resume: results append to JSONL; (model, stock, date) keys already
  present with status=ok are skipped on rerun.
- Budget: --token-budget caps total tokens recorded in the output file for
  the selected model (including previous runs). In-flight concurrent calls
  may exceed it by at most (concurrency - 1) calls.
- The API key is read from env LLM_ZHIPU_API_KEY only; never logged.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from src.schemas.decision_scale import CANONICAL_DECISION_SCALE_PROMPT_ZH
except Exception:  # pragma: no cover - fallback if package layout changes
    CANONICAL_DECISION_SCALE_PROMPT_ZH = (
        "80-100 strong buy; 60-79 buy; 40-59 watch; 20-39 reduce; 0-19 sell."
    )

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
DEFAULT_STOCKS = "SPY,QQQ,GLD,CRWD,SKHY,MSFT,GOOG,RKLB"

SYSTEM_PROMPT = """You are a US-equity analyst producing a decision-dashboard score.
Below are daily bars of one anonymized instrument (prices normalized, last
close = 100; dates as relative T-n indices). You do not know the ticker or
the calendar date. Judge only from the price/volume structure given; do not
guess the instrument identity and do not cite news or fundamentals.

""" + CANONICAL_DECISION_SCALE_PROMPT_ZH + """

Score bands: 80-100 strong buy; 60-79 buy; 40-59 watch; 20-39 reduce;
0-19 sell. Output exactly one JSON object, no other text:
{
  "sentiment_score": integer 0-100,
  "trend_prediction": "strongly bullish/bullish/neutral/bearish/strongly bearish",
  "operation_advice": "buy/add/hold/reduce/sell/watch",
  "decision_type": "buy/hold/sell",
  "action": "buy/add/hold/reduce/sell/watch/avoid/alert",
  "confidence_level": "high/medium/low",
  "core_conclusion": "one-sentence conclusion",
  "trend_status": "trend and moving-average alignment description",
  "volume_analysis": "volume interpretation",
  "support_level": normalized support price number,
  "resistance_level": normalized resistance price number,
  "risk_alerts": ["risk 1", "risk 2"],
  "positive_catalysts": ["positive 1", "positive 2"],
  "analysis_summary": "about 150 words summary",
  "trend_analysis": "pattern analysis",
  "short_term_outlook": "1-3 day outlook",
  "medium_term_outlook": "1-2 week outlook",
  "key_points": "3-5 key points, comma separated",
  "risk_warning": "risk warning"
}"""


@dataclass
class Bar:
    day: str  # ISO date, kept locally only; never sent to the model
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Job:
    stock: str
    day: str
    bars: List[Bar]
    fwd_5d: Optional[float]
    fwd_10d: Optional[float]
    lookback: int = 120

    @property
    def key(self) -> Tuple[str, str, int]:
        return (self.stock, self.day, self.lookback)


def fetch_bars_yfinance(stock: str, start: str, end: str) -> List[Bar]:
    """Reuse the repo YfinanceFetcher (production cross-check source)."""
    from data_provider.yfinance_fetcher import YfinanceFetcher

    fetcher = YfinanceFetcher()
    df = fetcher._fetch_raw_data(stock, start, end)
    df = fetcher._normalize_data(df, stock)
    bars: List[Bar] = []
    for row in df.itertuples(index=False):
        d = row.date
        day = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
        bars.append(Bar(day=day, open=float(row.open), high=float(row.high),
                        low=float(row.low), close=float(row.close),
                        volume=float(row.volume or 0)))
    bars.sort(key=lambda b: b.day)
    return bars


def synthetic_bars(stock: str, start: str, end: str) -> List[Bar]:
    """Deterministic fake bars for dry-run / tests. No network."""
    import hashlib
    import math

    seed = int(hashlib.md5(stock.encode()).hexdigest()[:6], 16)
    bars, price = [], 100.0 + seed % 50
    cur, last = date.fromisoformat(start), date.fromisoformat(end)
    i = 0
    while cur <= last:
        if cur.weekday() < 5:
            drift = math.sin((i + seed) / 9.0) * 0.01
            open_ = price
            close = price * (1 + drift)
            bars.append(Bar(day=cur.isoformat(), open=open_,
                            high=max(open_, close) * 1.005,
                            low=min(open_, close) * 0.995,
                            close=close,
                            volume=1_000_000 + (i * 7919 + seed) % 500_000))
            price, i = close, i + 1
        cur += timedelta(days=1)
    return bars


def build_jobs(bars_by_stock: Dict[str, List[Bar]], start: str, end: str,
               lookback: int = 120, sample_every: int = 1,
               lookbacks: Optional[Sequence[int]] = None) -> List[Job]:
    # Multiple lookback windows per date = sensitivity analysis of how much
    # history the score needs; each (stock, date, lookback) is one call.
    windows = list(lookbacks) if lookbacks else [lookback]
    jobs: List[Job] = []
    for stock, bars in bars_by_stock.items():
        idx = {b.day: i for i, b in enumerate(bars)}
        candidates = [b.day for b in bars if start <= b.day <= end]
        for n, day in enumerate(candidates):
            if sample_every > 1 and n % sample_every != 0:
                continue
            i = idx[day]
            if i + 1 < min(windows):
                continue

            def fwd(k: int, i: int = i) -> Optional[float]:
                if i + k < len(bars) and bars[i].close:
                    return round((bars[i + k].close / bars[i].close - 1) * 100, 3)
                return None

            for window in windows:
                if i + 1 < window:
                    continue
                jobs.append(Job(stock=stock, day=day,
                                bars=bars[i + 1 - window: i + 1],
                                fwd_5d=fwd(5), fwd_10d=fwd(10),
                                lookback=window))
    jobs.sort(key=lambda j: (j.day, j.stock))
    return jobs


def _ma(values: Sequence[float], n: int) -> Optional[float]:
    if len(values) < n:
        return None
    return sum(values[-n:]) / n


def build_user_prompt(job: Job) -> str:
    bars = job.bars
    scale = 100.0 / bars[-1].close if bars[-1].close else 1.0
    closes = [b.close * scale for b in bars]
    vols = [b.volume for b in bars]
    # RSI(14) series on normalized closes
    rsi = [50.0] * len(closes)
    for j in range(1, len(closes)):
        window = [closes[k] - closes[k - 1]
                  for k in range(max(1, j - 13), j + 1)]
        gains = sum(d for d in window if d > 0)
        losses = -sum(d for d in window if d < 0)
        rsi[j] = 100.0 if losses == 0 else 100 - 100 / (1 + gains / losses)
    lines = [
        f"Anonymized daily bars ({len(bars)} sessions, normalized, T close=100):",
        "index open high low close volume_10k pct_chg ma5 ma20 rsi14",
    ]
    for j, b in enumerate(bars):
        rel = len(bars) - 1 - j
        pct = (b.close / bars[j - 1].close - 1) * 100 if j else 0.0
        ma5 = _ma(closes[:j + 1], 5) or closes[j]
        ma20 = _ma(closes[:j + 1], 20) or closes[j]
        lines.append(
            f"T-{rel} {b.open*scale:.2f} {b.high*scale:.2f} {b.low*scale:.2f} "
            f"{b.close*scale:.2f} {b.volume/1e4:.0f} {pct:+.2f} "
            f"{ma5:.2f} {ma20:.2f} {rsi[j]:.0f}"
        )
    mas = {n: _ma(closes, n) for n in (5, 10, 20, 60)}
    ma_text = ", ".join(
        f"MA{n}={v:.2f}" if v else f"MA{n}=NA" for n, v in mas.items())
    prev20 = sum(vols[-21:-1]) / 20 if len(vols) > 20 else 0
    vol_ratio = vols[-1] / prev20 if prev20 else 0
    lines += [
        "",
        f"T normalized close=100.00; {ma_text}; volume ratio vs prior 20d "
        f"average={vol_ratio:.2f}; 20d high={max(closes[-20:]):.2f}, "
        f"20d low={min(closes[-20:]):.2f}; 60d high={max(closes[-60:]):.2f}, "
        f"60d low={min(closes[-60:]):.2f}.",
        "Return the JSON score object described in the system prompt, "
        "based only on the price/volume data above.",
    ]
    return "\n".join(lines)


class ZhipuClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL,
                 timeout: int = 180, max_retries: int = 4):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, model: str, system: str, user: str) -> Tuple[str, Dict[str, Any]]:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.1,
        }).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=payload, method="POST",
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"]
                return text, data.get("usage") or {}
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise RuntimeError(f"HTTP {e.code}") from e
                wait = min(60.0, 2.0 ** attempt * 5)
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    wait = min(120.0, float(retry_after))
                print(f"rate/server error {e.code}, backoff {wait:.0f}s", flush=True)
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                if attempt == self.max_retries:
                    raise RuntimeError(f"network error: {e}") from e
                time.sleep(min(60.0, 2.0 ** attempt * 5))
        raise RuntimeError(str(last_err))


class MockClient:
    """Dry-run client: deterministic fake score, fake usage. No network."""

    def chat(self, model: str, system: str, user: str) -> Tuple[str, Dict[str, Any]]:
        score = 35 + (len(user) % 40)
        text = json.dumps({
            "sentiment_score": score, "trend_prediction": "neutral",
            "operation_advice": "watch", "decision_type": "hold",
            "action": "watch", "confidence_level": "medium",
            "core_conclusion": "mock", "analysis_summary": "mock dry-run",
        })
        usage = {"prompt_tokens": len(user) // 2, "completion_tokens": 200,
                 "total_tokens": len(user) // 2 + 200}
        return text, usage


def parse_score(text: str) -> Dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in response")
    obj = json.loads(text[start:end + 1])
    score = obj.get("sentiment_score")
    if not isinstance(score, (int, float)) or not 0 <= score <= 100:
        raise ValueError(f"invalid sentiment_score: {score!r}")
    obj["sentiment_score"] = int(round(score))
    return obj


@dataclass
class RunState:
    done_keys: set = field(default_factory=set)
    spent_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def load_existing(path: Path, model: str) -> RunState:
    state = RunState()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model") != model:
                continue
            state.spent_tokens += int(
                (rec.get("usage") or {}).get("total_tokens") or 0)
            if rec.get("status") == "ok":
                state.done_keys.add((rec["stock"], rec["date"], int(rec.get("lookback") or 120)))
    return state


def run_batch(jobs: List[Job], client: Any, model: str, output: Path,
              token_budget: int, concurrency: int = 2,
              max_calls: Optional[int] = None) -> Dict[str, int]:
    state = load_existing(output, model)
    remaining = [j for j in jobs if j.key not in state.done_keys]
    pending = remaining[:max_calls] if max_calls else remaining
    stats = {"planned": len(jobs),
             "skipped_done": len(jobs) - len(remaining),
             "ok": 0, "failed": 0, "budget_stopped": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    fh = output.open("a", encoding="utf-8")

    def work(job: Job) -> None:
        with state.lock:
            if state.spent_tokens >= token_budget:
                stats["budget_stopped"] += 1
                return
        rec: Dict[str, Any] = {"model": model, "stock": job.stock,
                               "date": job.day, "lookback": job.lookback,
                               "fwd_5d_pct": job.fwd_5d,
                               "fwd_10d_pct": job.fwd_10d,
                               "data_source": "yfinance"}
        try:
            text, usage = client.chat(
                model, SYSTEM_PROMPT, build_user_prompt(job))
            rec.update(status="ok", usage=usage, result=parse_score(text))
        except Exception as e:  # single failure must not kill the batch
            rec.update(status="error", error=str(e)[:300], usage={})
        with state.lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            state.spent_tokens += int(
                (rec.get("usage") or {}).get("total_tokens") or 0)
            stats["ok" if rec["status"] == "ok" else "failed"] += 1
            print(f"{rec['status']} {job.stock} {job.day} "
                  f"spent={state.spent_tokens}/{token_budget}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [pool.submit(work, j) for j in pending]
            for f in as_completed(futures):
                f.result()
    finally:
        fh.close()
    stats["spent_tokens_total"] = state.spent_tokens
    return stats


def write_summary(output: Path, summary_path: Path) -> None:
    records = []
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    ok = [r for r in records if r.get("status") == "ok"]
    lines = [
        "# Zhipu batch scoring summary",
        "",
        "> Hindsight-bias disclaimer: prompts hide ticker, company name and "
        "calendar dates and normalize prices, but the model may still "
        "recognize historical price patterns. Score-vs-forward-return "
        "relations below are a calibration upper bound only, not live "
        "win-rate evidence.",
        "",
        f"- records: {len(records)} (ok={len(ok)}, "
        f"error={len(records) - len(ok)})",
    ]
    by_model: Dict[str, List[dict]] = {}
    for r in ok:
        by_model.setdefault(r["model"], []).append(r)
    for model, recs in sorted(by_model.items()):
        tokens = sum(int((r.get("usage") or {}).get("total_tokens") or 0)
                     for r in recs)
        lines.append(f"- {model}: n={len(recs)}, tokens={tokens}, "
                     f"avg_tokens/call={tokens // max(1, len(recs))}")
        for horizon in ("fwd_5d_pct", "fwd_10d_pct"):
            lines.append(f"  - {horizon} by score band (mean % / n):")
            for lo, hi in ((80, 100), (60, 79), (40, 59), (20, 39), (0, 19)):
                vals = [r[horizon] for r in recs
                        if lo <= r["result"]["sentiment_score"] <= hi
                        and r.get(horizon) is not None]
                if vals:
                    lines.append(
                        f"    - {lo}-{hi}: {statistics.mean(vals):+.2f}% "
                        f"/ {len(vals)}")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--stocks", default=DEFAULT_STOCKS)
    p.add_argument("--start", required=True, help="first scoring date YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last scoring date YYYY-MM-DD")
    p.add_argument("--token-budget", type=int, default=14_000_000)
    p.add_argument("--output", default="batch_scoring_results.jsonl")
    p.add_argument("--lookback", type=int, default=120)
    p.add_argument("--lookbacks", default="",
                   help="comma list of lookback windows, e.g. 60,120,180 "
                        "(overrides --lookback; one call per window)")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--sample-every", type=int, default=1,
                   help="score every Nth trading day (subset sampling)")
    p.add_argument("--max-calls", type=int, default=None)
    p.add_argument("--base-url",
                   default=os.getenv("LLM_ZHIPU_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--dry-run", action="store_true",
                   help="mock API + synthetic bars; no network, no key")
    args = p.parse_args(argv)

    stocks = [s.strip().upper() for s in args.stocks.split(",") if s.strip()]
    fetch_start = (date.fromisoformat(args.start)
                   - timedelta(days=max(args.lookback, 250) * 2)).isoformat()
    fetch_end = (date.fromisoformat(args.end) + timedelta(days=20)).isoformat()
    fetch: Callable[[str, str, str], List[Bar]] = (
        synthetic_bars if args.dry_run else fetch_bars_yfinance)
    bars_by_stock: Dict[str, List[Bar]] = {}
    for stock in stocks:
        try:
            bars_by_stock[stock] = fetch(stock, fetch_start, fetch_end)
            print(f"{stock}: {len(bars_by_stock[stock])} bars", flush=True)
        except Exception as e:
            print(f"WARN {stock} data fetch failed, skipped: {e}", flush=True)
    if not bars_by_stock:
        print("ERROR: no market data for any stock", flush=True)
        return 2

    windows = ([int(x) for x in args.lookbacks.split(",") if x.strip()]
               if args.lookbacks else None)
    jobs = build_jobs(bars_by_stock, args.start, args.end,
                      args.lookback, args.sample_every, lookbacks=windows)
    print(f"planned jobs: {len(jobs)} model={args.model} "
          f"budget={args.token_budget}")
    if args.dry_run:
        client: Any = MockClient()
    else:
        api_key = os.getenv("LLM_ZHIPU_API_KEY", "").strip()
        if not api_key:
            print("ERROR: LLM_ZHIPU_API_KEY env not set", flush=True)
            return 2
        client = ZhipuClient(api_key, args.base_url)

    output = Path(args.output)
    stats = run_batch(jobs, client, args.model, output,
                      args.token_budget, args.concurrency, args.max_calls)
    write_summary(output, output.with_suffix(".summary.md"))
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
