# -*- coding: utf-8 -*-
"""Regression tests: 30-day major-event search coverage.

2026-12-15 report #38: the major-event block rendered, but CRWD listed only
Dec 10-11 price-target raises / insider selling. Burry's short and the
Zscaler acquisition never appeared because foreign major_events routed to
Alpaca symbol news (event terms ignored, newest-only, limit 6), a single
round-robin provider, and truncation by generic relevance/recency at 3.
Four names were labelled coverage-unverified.
"""
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.search_service import SearchResponse, SearchResult, SearchService


def _days_ago(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()


def _item(title, days):
    return SearchResult(title=title, snippet=title, url="https://example.com/x",
                        source="mock", published_date=_days_ago(days))


def _provider(name, responses, cls=None):
    provider = MagicMock()
    provider.name = name
    provider.is_available = True
    provider.search.side_effect = list(responses)
    if cls is not None:
        provider.__class__ = cls
    return provider


def _service(providers):
    svc = SearchService.__new__(SearchService)
    svc._providers = providers
    svc._alpaca_news_provider = None
    svc.major_events_max_results = 5
    svc.major_events_max_providers = 2
    svc.news_max_age_days = 3
    svc.news_strategy_profile = "short"
    svc.news_window_days = 3
    return svc


DIM = {
    'name': 'major_events',
    'query': 'CrowdStrike CRWD acquisition merger short seller downgrade',
    'queries': [
        'CrowdStrike CRWD acquisition merger buyout takeover short seller',
        'CrowdStrike CRWD downgrade upgrade rating analyst',
    ],
    'desc': 'major events 30d',
    'tavily_topic': 'news',
    'strict_freshness': True,
    'window_days': 30,
}


class TestMajorEventsCoverage(unittest.TestCase):
    def test_importance_beats_recency_in_truncation(self):
        items = [
            _item("Analyst raises CrowdStrike price target", 1),
            _item("CrowdStrike insider selling disclosed", 2),
            _item("CrowdStrike price target raised again", 3),
            _item("Burry discloses short position in CrowdStrike", 20),
            _item("CrowdStrike to acquire Zscaler in merger deal", 22),
        ]
        ordered = SearchService._sort_major_events(items)
        top2 = " ".join(r.title for r in ordered[:2])
        self.assertIn("acquire Zscaler", top2)
        self.assertIn("Burry", top2)
        self.assertIn("insider selling", ordered[-1].title.lower())

    def test_single_provider_failure_falls_back_and_verifies(self):
        from src.search_service import TavilySearchProvider
        fail = SearchResponse(query="q", results=[], provider="Anspire",
                              success=False, error_message="balance insufficient")
        ok_ma = SearchResponse(
            query="q", provider="Tavily", success=True,
            results=[_item("CrowdStrike to acquire Zscaler", 22),
                     _item("Burry short seller position in CrowdStrike", 20)])
        ok_rating = SearchResponse(
            query="q", provider="Tavily", success=True,
            results=[_item("CrowdStrike downgrade by analyst", 5)])
        # Anspire listed first but dead; Tavily must answer both sub-queries.
        anspire = _provider("Anspire", [fail, fail])
        tavily = _provider("Tavily", [ok_ma, ok_rating], cls=TavilySearchProvider)
        svc = _service([anspire, tavily])
        resp = svc._search_major_events(DIM, request_days=30)
        self.assertTrue(resp.success)
        self.assertTrue(resp.coverage_verified)
        titles = [r.title for r in resp.results]
        self.assertTrue(any("Zscaler" in t for t in titles))
        self.assertTrue(any("Burry" in t for t in titles))

    def test_all_providers_fail_coverage_unverified(self):
        fail = SearchResponse(query="q", results=[], provider="X",
                              success=False, error_message="down")
        svc = _service([_provider("A", [fail, fail]),
                        _provider("B", [fail, fail])])
        resp = svc._search_major_events(DIM, request_days=30)
        self.assertFalse(resp.success)
        self.assertFalse(resp.coverage_verified)
        self.assertEqual(resp.results, [])

    def test_verified_empty_is_not_unverified(self):
        empty = SearchResponse(query="q", results=[], provider="Tavily",
                               success=True)
        svc = _service([_provider("Tavily", [empty, empty, empty, empty])])
        resp = svc._search_major_events(DIM, request_days=30)
        self.assertTrue(resp.coverage_verified)
        text = svc.format_intel_report({"major_events": resp}, "CrowdStrike")
        self.assertIn("未发现此类重大事件", text)
        self.assertNotIn("覆盖度未验证", text)

    def test_comprehensive_intel_major_events_skips_alpaca(self):
        from src.search_service import TavilySearchProvider
        svc = SearchService(tavily_keys=["dummy"])
        ok = SearchResponse(
            query="q", provider="Tavily", success=True,
            results=[_item("CrowdStrike price target raised", 1),
                     _item("Burry short seller position in CrowdStrike", 20),
                     _item("CrowdStrike to acquire Zscaler", 22)])
        tavily = _provider("Tavily", [ok] * 12, cls=TavilySearchProvider)
        svc._providers = [tavily]
        alpaca = MagicMock()
        alpaca.name = "AlpacaNews"
        alpaca.search.return_value = SearchResponse(
            query="q", provider="AlpacaNews", success=True,
            results=[_item("CrowdStrike price target raised", 1)])
        svc._alpaca_news_provider = alpaca
        results = svc.search_comprehensive_intel("CRWD", "CrowdStrike",
                                                 max_searches=7)
        major = results["major_events"]
        titles = [r.title for r in major.results]
        self.assertTrue(any("Zscaler" in t for t in titles), titles)
        self.assertTrue(any("Burry" in t for t in titles), titles)
        self.assertTrue(major.coverage_verified)

    def test_report_block_verified_none(self):
        from src.analyzer import AnalysisResult
        from src.notification import NotificationService
        result = AnalysisResult(code="CRWD", name="CrowdStrike",
                                sentiment_score=47, trend_prediction="震荡",
                                operation_advice="观望")
        result.major_events_context = {
            "searched": True, "success": True, "coverage_verified": True,
            "provider": "Tavily", "items": []}
        lines = []
        NotificationService()._append_major_events(lines, result, "zh")
        text = "\n".join(lines)
        self.assertIn("未发现此类重大事件", text)
        self.assertNotIn("覆盖度未验证", text)


class TestCoverageStatusLine(unittest.TestCase):
    """Task B: a coverage status line must render in every state.

    2026-12-16 CRWD run: items were listed but no status line, so readers
    could not tell whether the 30-day search coverage was complete.
    """

    ITEMS = [{"title": "CrowdStrike to acquire Zscaler",
              "published_date": "2026-11-23"},
             {"title": "Burry discloses CrowdStrike short",
              "published_date": "2026-12-08"}]

    def _render(self, ctx, lang="zh"):
        from src.analyzer import AnalysisResult
        from src.notification import NotificationService
        result = AnalysisResult(code="CRWD", name="CrowdStrike",
                                sentiment_score=47, trend_prediction="震荡",
                                operation_advice="观望")
        result.major_events_context = ctx
        lines = []
        NotificationService()._append_major_events(lines, result, lang)
        return "\n".join(lines)

    def test_items_verified_status_line(self):
        for lang, marker in (("zh", "搜索覆盖已验证"),
                             ("en", "Search coverage verified"),
                             ("ko", "커버리지 검증됨")):
            text = self._render({"coverage_verified": True, "items": self.ITEMS}, lang)
            self.assertIn(marker, text)
            self.assertIn("CrowdStrike to acquire Zscaler", text)
            self.assertIn("Burry discloses CrowdStrike short", text)

    def test_items_unverified_status_line(self):
        for lang, marker in (("zh", "覆盖度未验证"),
                             ("en", "coverage is unverified"),
                             ("ko", "미검증")):
            text = self._render({"coverage_verified": False, "items": self.ITEMS}, lang)
            self.assertIn(marker, text)
            self.assertIn("CrowdStrike to acquire Zscaler", text)

    def test_items_missing_flag_treated_unverified(self):
        for lang, marker in (("zh", "覆盖度未验证"),
                             ("en", "coverage is unverified"),
                             ("ko", "미검증")):
            text = self._render({"items": self.ITEMS}, lang)
            self.assertIn(marker, text)

    def test_items_unverified_warns_incomplete_not_no_events(self):
        text = self._render({"coverage_verified": False, "items": self.ITEMS}, "zh")
        self.assertIn("列表可能不完整", text)
        self.assertNotIn("不可视为无重大事件", text)

    def test_empty_states_keep_status_line(self):
        verified = self._render({"coverage_verified": True, "items": []}, "zh")
        self.assertIn("未发现此类重大事件", verified)
        self.assertIn("搜索覆盖已验证", verified)
        unverified = self._render({"coverage_verified": False, "items": []}, "zh")
        self.assertIn("覆盖度未验证", unverified)
        self.assertIn("不可视为无重大事件", unverified)


if __name__ == "__main__":
    unittest.main()
