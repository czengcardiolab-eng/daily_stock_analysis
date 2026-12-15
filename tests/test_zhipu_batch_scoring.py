# -*- coding: utf-8 -*-
"""Offline tests for scripts/zhipu_batch_scoring.py (mock API, no network)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "zhipu_batch_scoring", ROOT / "scripts" / "zhipu_batch_scoring.py")
zbs = importlib.util.module_from_spec(spec)
sys.modules["zhipu_batch_scoring"] = zbs
spec.loader.exec_module(zbs)


def _jobs(days=10):
    bars = {"SPY": zbs.synthetic_bars("SPY", "2026-01-01", "2026-12-31")}
    cand = [b.day for b in bars["SPY"] if b.day >= "2026-06-01"][:days]
    return zbs.build_jobs(bars, cand[0], cand[-1], lookback=60), cand


def test_prompt_anonymized():
    jobs, _ = _jobs(1)
    prompt = zbs.build_user_prompt(jobs[0])
    assert "SPY" not in prompt
    assert jobs[0].day not in prompt
    assert "T-0" in prompt and "100.00" in prompt


def test_resume_skips_done(tmp_path):
    jobs, _ = _jobs(5)
    out = tmp_path / "r.jsonl"
    s1 = zbs.run_batch(jobs, zbs.MockClient(), "glm-5.3-flash", out,
                       token_budget=10 ** 9, concurrency=2)
    assert s1["ok"] == 5
    s2 = zbs.run_batch(jobs, zbs.MockClient(), "glm-5.3-flash", out,
                       token_budget=10 ** 9, concurrency=2)
    assert s2["ok"] == 0 and s2["skipped_done"] == 5
    assert len(out.read_text().splitlines()) == 5


def test_budget_stops(tmp_path):
    jobs, _ = _jobs(10)
    out = tmp_path / "r.jsonl"
    stats = zbs.run_batch(jobs, zbs.MockClient(), "glm-5.3-flash", out,
                          token_budget=1, concurrency=1)
    assert stats["ok"] == 1
    assert stats["budget_stopped"] == 9


def test_failure_does_not_kill_batch(tmp_path):
    class Flaky:
        def __init__(self):
            self.n = 0

        def chat(self, model, system, user):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("HTTP 429")
            return zbs.MockClient().chat(model, system, user)

    jobs, _ = _jobs(4)
    out = tmp_path / "r.jsonl"
    stats = zbs.run_batch(jobs, Flaky(), "glm-5.3-flash", out,
                          token_budget=10 ** 9, concurrency=1)
    assert stats["ok"] == 3 and stats["failed"] == 1
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert {r["status"] for r in recs} == {"ok", "error"}
    assert all("usage" in r and "model" in r for r in recs)


def test_sample_every_subset():
    bars = {"SPY": zbs.synthetic_bars("SPY", "2026-01-01", "2026-12-31")}
    cand = [b.day for b in bars["SPY"] if b.day >= "2026-06-01"][:30]
    jobs = zbs.build_jobs(bars, cand[0], cand[-1], lookback=60, sample_every=3)
    assert len(jobs) == 10


def test_summary_has_hindsight_disclaimer(tmp_path):
    jobs, _ = _jobs(3)
    out = tmp_path / "r.jsonl"
    zbs.run_batch(jobs, zbs.MockClient(), "glm-5.3-flash", out,
                  token_budget=10 ** 9, concurrency=1)
    summary = tmp_path / "r.summary.md"
    zbs.write_summary(out, summary)
    text = summary.read_text(encoding="utf-8")
    assert "Hindsight-bias" in text and "glm-5.3-flash" in text
