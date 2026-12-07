"""Tests for AlpacaNewsSearchProvider (Alpaca Market Data news, US stocks/ETFs).

The provider calls GET https://data.alpaca.markets/v1beta1/news with the
same Alpaca API key pair used for market data. Auth headers MUST use
hyphens (APCA-API-KEY-ID / APCA-API-SECRET-KEY): the underscore form is
not recognised by Alpaca and returns 401 (2026-12-07).
"""

import unittest
from unittest.mock import MagicMock, patch

from src.search_service import AlpacaNewsSearchProvider, SearchService


def _fake_ok_response(articles):
    response = MagicMock()
    response.json.return_value = {"news": articles}
    response.raise_for_status.return_value = None
    return response


def _article(**overrides):
    article = {
        "headline": "Microsoft beats on cloud growth",
        "summary": "Azure revenue grew faster than expected.",
        "content": "Full article body.",
        "url": "https://example.com/news/msft-cloud",
        "source": "Benzinga",
        "created_at": "2026-12-07T14:32:00Z",
        "symbols": ["MSFT"],
    }
    article.update(overrides)
    return article


class TestAlpacaNewsSearchProvider(unittest.TestCase):
    def setUp(self):
        self.provider = AlpacaNewsSearchProvider("PKTESTKEYID", "test-secret")

    def test_extract_symbol_prefers_longest_candidate(self):
        # "S&P 500 SPY" must yield SPY, not the single letters S/P;
        # "SK hynix SKHY" must yield SKHY, not SK.
        self.assertEqual(
            AlpacaNewsSearchProvider._extract_symbol("S&P 500 SPY stock latest news"),
            "SPY",
        )
        self.assertEqual(
            AlpacaNewsSearchProvider._extract_symbol("SK hynix SKHY stock latest news"),
            "SKHY",
        )
        self.assertEqual(
            AlpacaNewsSearchProvider._extract_symbol("Microsoft MSFT stock latest news"),
            "MSFT",
        )
        self.assertIsNone(
            AlpacaNewsSearchProvider._extract_symbol("苹果 600519 股票 最新消息")
        )

    @patch("src.search_service.requests.get")
    def test_search_maps_articles_to_results(self, mock_get):
        mock_get.return_value = _fake_ok_response([_article()])
        response = self.provider.search(
            "Microsoft MSFT stock latest news", max_results=5, days=3
        )
        self.assertTrue(response.success)
        self.assertEqual(response.provider, "AlpacaNews")
        self.assertEqual(len(response.results), 1)
        result = response.results[0]
        self.assertEqual(result.title, "Microsoft beats on cloud growth")
        self.assertEqual(result.url, "https://example.com/news/msft-cloud")
        self.assertEqual(result.source, "Benzinga")
        self.assertEqual(result.published_date, "2026-12-07T14:32:00Z")
        params = mock_get.call_args.kwargs["params"]
        self.assertEqual(params["symbols"], "MSFT")
        self.assertEqual(params["sort"], "desc")

    @patch("src.search_service.requests.get")
    def test_search_uses_hyphenated_auth_headers(self, mock_get):
        mock_get.return_value = _fake_ok_response([])
        self.provider.search("Microsoft MSFT stock latest news", max_results=5, days=3)
        headers = mock_get.call_args.kwargs["headers"]
        self.assertEqual(headers["APCA-API-KEY-ID"], "PKTESTKEYID")
        self.assertEqual(headers["APCA-API-SECRET-KEY"], "test-secret")
        self.assertNotIn("APCA_API_KEY_ID", headers)
        self.assertNotIn("APCA_API_SECRET_KEY", headers)

    @patch("src.search_service.requests.get")
    def test_search_without_symbol_makes_no_http_call(self, mock_get):
        response = self.provider.search("苹果 600519 股票 最新消息", max_results=5, days=3)
        self.assertFalse(response.success)
        mock_get.assert_not_called()

    @patch("src.search_service.requests.get")
    def test_search_http_error_returns_failure(self, mock_get):
        import requests

        error_response = MagicMock()
        error_response.status_code = 401
        mock_get.side_effect = requests.HTTPError(
            "401 Client Error", response=error_response
        )
        response = self.provider.search(
            "Microsoft MSFT stock latest news", max_results=5, days=3
        )
        self.assertFalse(response.success)
        self.assertIn("401", response.error_message)

    def test_is_available_requires_both_key_and_secret(self):
        self.assertTrue(self.provider.is_available)
        provider_no_secret = AlpacaNewsSearchProvider("PKTESTKEYID", "")
        self.assertFalse(provider_no_secret.is_available)


class TestAlpacaNewsServiceWiring(unittest.TestCase):
    def test_provider_is_configured_but_not_in_chain(self):
        # Alpaca must NOT join self._providers: search_comprehensive_intel
        # round-robins providers per dimension, and test_anspire_search.py
        # asserts the fixed _providers order.
        service = SearchService(
            tavily_keys=["dummy"],
            alpaca_api_key_id="PKTESTKEYID",
            alpaca_api_secret_key="test-secret",
        )
        self.assertIsNotNone(service._alpaca_news_provider)
        self.assertNotIn(service._alpaca_news_provider, service._providers)
        self.assertEqual([p.name for p in service._providers], ["Tavily"])

    def test_provider_absent_without_keys(self):
        service = SearchService(tavily_keys=["dummy"])
        self.assertIsNone(service._alpaca_news_provider)


if __name__ == "__main__":
    unittest.main()
