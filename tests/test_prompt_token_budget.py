# -*- coding: utf-8 -*-
"""Prompt token budget guard (2026-12-16 run #39 Groq ITPM rejection).

Task B (2026-12-16): budget tiered by effective primary model (Groq keeps
6500; Cloudflare and other quota-free primaries use a relaxed 12000
ceiling), major-events section never trimmed away, explicit
LLM_PROMPT_TOKEN_BUDGET overrides.
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.analyzer import (
    GeminiAnalyzer,
    _split_news_sections,
    enforce_prompt_token_budget,
    estimate_prompt_tokens,
    resolve_prompt_token_budget,
    trim_news_context_to_budget,
)


def _fat_news(items=4, snippet_chars=150):
    dims = ["📰 最新消息", "📌 近30天重大事件（并购/做空/评级）", "📋 公司公告",
            "📈 机构分析", "⚠️ 风险排查", "📊 业绩预期", "🏭 行业分析"]
    lines = ["【CRWD 情报搜索结果】"]
    for d in dims:
        lines.append(f"\n{d} (来源: tavily):")
        for i in range(1, items + 1):
            lines.append(f"  {i}. CrowdStrike headline number {i} about {d} [2026-12-10 · 6天前]")
            lines.append("     " + ("detailed snippet text " * 20)[:snippet_chars] + "...")
    return "\n".join(lines)


class PromptBudgetTest(unittest.TestCase):
    def test_estimate_cjk_heavier(self):
        self.assertGreater(estimate_prompt_tokens("股" * 300), estimate_prompt_tokens("a" * 300))

    def test_trim_drops_low_priority_keeps_major_events(self):
        news = _fat_news()
        trimmed = trim_news_context_to_budget(news, 600)
        self.assertLessEqual(estimate_prompt_tokens(trimmed), 600)
        self.assertIn("📌", trimmed)
        self.assertNotIn("🏭", trimmed)

    def test_trim_noop_when_fits(self):
        news = _fat_news(items=1, snippet_chars=50)
        self.assertEqual(trim_news_context_to_budget(news, 100000), news)

    def test_crwd_skh_like_prompt_fits_budget(self):
        # Reconstruct a fat CRWD/SKHY-style prompt: full news (7 dims x 4
        # items) must be trimmable so system+user estimate < 6500.
        with patch.object(GeminiAnalyzer, "_init_litellm", return_value=None):
            analyzer = GeminiAnalyzer()
        for code in ("CRWD", "SKHY"):
            context = {"code": code, "stock_name": code, "today": {"close": 100.0}}
            news = _fat_news()
            system = analyzer._get_analysis_system_prompt("zh", stock_code=code)
            prompt = analyzer._format_prompt(context, code, news, report_language="zh")
            est = estimate_prompt_tokens(system) + estimate_prompt_tokens(prompt)
            allowed = max(0, estimate_prompt_tokens(news) - (est - 6500))
            trimmed = trim_news_context_to_budget(news, allowed)
            prompt2 = analyzer._format_prompt(context, code, trimmed, report_language="zh")
            est2 = estimate_prompt_tokens(system) + estimate_prompt_tokens(prompt2)
            self.assertLess(est2, 6500, f"{code} est {est} -> {est2}")
            self.assertIn("📌", trimmed)


GROQ_CHANNEL = [{
    "model_name": "openai/qwen/qwen3.8-27b",
    "litellm_params": {"model": "openai/qwen/qwen3.8-27b",
                       "api_base": "https://api.groq.com/openai/v1"},
}]
CLOUDFLARE_CHANNEL = [{
    "model_name": "openai/@cf/zai-org/glm-4.7-flash",
    "litellm_params": {
        "model": "openai/@cf/zai-org/glm-4.7-flash",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1",
    },
}]


def _cfg(**overrides):
    base = dict(llm_prompt_token_budget=None, litellm_model="",
                llm_model_routes={}, llm_model_list=[])
    base.update(overrides)
    return SimpleNamespace(**base)


class BudgetTierResolutionTest(unittest.TestCase):
    def test_groq_prefix_primary_gets_6500(self):
        cfg = _cfg(litellm_model="groq/qwen/qwen3-32b")
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 6500)

    def test_groq_openai_channel_primary_gets_6500(self):
        cfg = _cfg(litellm_model="openai/qwen/qwen3.8-27b",
                   llm_model_list=GROQ_CHANNEL)
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 6500)

    def test_cloudflare_primary_gets_relaxed_12000(self):
        cfg = _cfg(litellm_model="openai/@cf/zai-org/glm-4.7-flash",
                   llm_model_list=CLOUDFLARE_CHANNEL)
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 12000)

    def test_explicit_override_wins_over_tier(self):
        cfg = _cfg(litellm_model="openai/@cf/zai-org/glm-4.7-flash",
                   llm_model_list=CLOUDFLARE_CHANNEL,
                   llm_prompt_token_budget=1234)
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 1234)
        cfg = _cfg(litellm_model="groq/qwen/qwen3-32b",
                   llm_prompt_token_budget=0)
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 0)

    def test_per_stock_route_primary_used_for_tier(self):
        cfg = _cfg(litellm_model="openai/qwen/qwen3.8-27b",
                   llm_model_list=GROQ_CHANNEL + [{
                       "model_name": "openai/Qwen/Qwen3-8B",
                       "litellm_params": {
                           "model": "openai/Qwen/Qwen3-8B",
                           "api_base": "https://api.siliconflow.cn/v1"},
                   }],
                   llm_model_routes={"SPY": ["openai/Qwen/Qwen3-8B"]})
        self.assertEqual(resolve_prompt_token_budget(cfg, "SPY"), 12000)
        self.assertEqual(resolve_prompt_token_budget(cfg, "CRWD"), 6500)
        cfg.llm_model_routes = {"SPY": ["openai/qwen/qwen3.8-27b"]}
        self.assertEqual(resolve_prompt_token_budget(cfg, "spy"), 6500)

    def test_empty_primary_gets_relaxed_12000(self):
        self.assertEqual(resolve_prompt_token_budget(_cfg(), "CRWD"), 12000)

    def test_env_unset_is_auto_explicit_is_override(self):
        from src.config import Config
        with patch.dict(os.environ, {"LLM_PROMPT_TOKEN_BUDGET": ""}):
            self.assertIsNone(Config._load_from_env().llm_prompt_token_budget)
        with patch.dict(os.environ, {"LLM_PROMPT_TOKEN_BUDGET": "1234"}):
            self.assertEqual(Config._load_from_env().llm_prompt_token_budget, 1234)
        with patch.dict(os.environ, {"LLM_PROMPT_TOKEN_BUDGET": "0"}):
            self.assertEqual(Config._load_from_env().llm_prompt_token_budget, 0)


class PromptBudgetGuardTest(unittest.TestCase):
    """Guard-level behavior: tier semantics + major-events floor."""

    BASE = "## 📈 技术面数据\n收盘 100.0\n"

    def _rebuild(self, trimmed_news):
        return self.BASE + ("\n" + trimmed_news if trimmed_news else "")

    def test_cloudflare_tier_system_over_6500_news_intact(self):
        # Acceptance: system+technical alone > 6500 (old one-size budget);
        # the relaxed Cloudflare tier (12000) must keep news untouched,
        # major events fully preserved.
        cfg = _cfg(litellm_model="openai/@cf/zai-org/glm-4.7-flash",
                   llm_model_list=CLOUDFLARE_CHANNEL)
        budget = resolve_prompt_token_budget(cfg, "CRWD")
        self.assertEqual(budget, 12000)
        system = "技" * 7000
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        out = enforce_prompt_token_budget(
            system, prompt, news, budget, code="CRWD",
            rebuild_prompt=self._rebuild)
        self.assertEqual(out, prompt)
        self.assertIn(news, out)
        self.assertIn("📌", out)

    def test_cloudflare_tier_over_12000_trims_but_keeps_major_events(self):
        # Pathological bloat above the relaxed ceiling is still bounded:
        # low-value sections go first, major events survive.
        system = "技" * 11000
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        self.assertGreater(
            estimate_prompt_tokens(system) + estimate_prompt_tokens(prompt), 12000)
        out = enforce_prompt_token_budget(
            system, prompt, news, 12000, code="CRWD",
            rebuild_prompt=self._rebuild)
        self.assertLessEqual(
            estimate_prompt_tokens(system) + estimate_prompt_tokens(out), 12000)
        self.assertIn("📌", out)
        self.assertNotIn("🏭", out)

    def test_cloudflare_system_over_12000_keeps_major_events_whole(self):
        system = "技" * 13000  # est 13000 > 12000 before any news
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        with self.assertLogs("src.analyzer", level="WARNING") as logs:
            out = enforce_prompt_token_budget(
                system, prompt, news, 12000, code="CRWD",
                rebuild_prompt=self._rebuild)
        self.assertTrue(any("system+technical content alone" in m
                            for m in logs.output))
        major = "".join(t for m, t in _split_news_sections(news)[1] if m == "📌")
        self.assertIn(major, out)
        self.assertNotIn("🏭", out)
        self.assertNotIn("📰", out)

    def test_groq_system_over_budget_keeps_major_events_whole(self):
        system = "技" * 7000  # est 7000 > 6500 before any news
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        with self.assertLogs("src.analyzer", level="WARNING") as logs:
            out = enforce_prompt_token_budget(
                system, prompt, news, 6500, code="CRWD",
                rebuild_prompt=self._rebuild)
        self.assertTrue(any("system+technical content alone" in m
                            for m in logs.output))
        _, sections = _split_news_sections(news)
        major = "".join(t for m, t in sections if m == "📌")
        self.assertTrue(major)
        self.assertIn(major, out)  # every major-event item line survives
        self.assertNotIn("🏭", out)
        self.assertNotIn("📰", out)

    def test_groq_floor_when_allowed_below_major_section(self):
        # Overage squeezes allowed news below the major-events section
        # size; the floor must keep the whole section anyway.
        system = "技" * 6400
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        news_est = estimate_prompt_tokens(news)
        over = estimate_prompt_tokens(system) + estimate_prompt_tokens(prompt) - 6500
        self.assertLess(news_est - over, estimate_prompt_tokens(
            "".join(t for m, t in _split_news_sections(news)[1] if m == "📌")))
        out = enforce_prompt_token_budget(
            system, prompt, news, 6500, code="CRWD",
            rebuild_prompt=self._rebuild)
        major = "".join(t for m, t in _split_news_sections(news)[1] if m == "📌")
        self.assertIn(major, out)

    def test_groq_crwd_like_prompt_fits_budget_via_guard(self):
        with patch.object(GeminiAnalyzer, "_init_litellm", return_value=None):
            analyzer = GeminiAnalyzer()
        system = analyzer._get_analysis_system_prompt("zh", stock_code="CRWD")
        news = _fat_news()
        context = {"code": "CRWD", "stock_name": "CRWD", "today": {"close": 100.0}}
        prompt = analyzer._format_prompt(context, "CRWD", news, report_language="zh")
        out = enforce_prompt_token_budget(
            system, prompt, news, 6500, code="CRWD",
            rebuild_prompt=lambda t: analyzer._format_prompt(
                context, "CRWD", t, report_language="zh"))
        self.assertLess(estimate_prompt_tokens(system) + estimate_prompt_tokens(out), 6500)
        self.assertIn("📌", out)

    def test_no_major_section_legacy_trim_to_zero(self):
        system = "技" * 7000
        news = "📰 最新消息 (来源: tavily):\n" + "headline text " * 300
        prompt = self.BASE + "\n" + news
        out = enforce_prompt_token_budget(
            system, prompt, news, 6500, code="CRWD",
            rebuild_prompt=self._rebuild)
        self.assertEqual(out, self.BASE)  # no 📌 floor: legacy behavior kept

    def test_fits_budget_is_noop(self):
        system = "你是分析师"
        news = _fat_news(items=1, snippet_chars=50)
        prompt = self.BASE + "\n" + news
        out = enforce_prompt_token_budget(
            system, prompt, news, 6500, code="CRWD",
            rebuild_prompt=self._rebuild)
        self.assertEqual(out, prompt)

    def test_budget_zero_disables_guard(self):
        system = "技" * 7000
        news = _fat_news()
        prompt = self.BASE + "\n" + news
        out = enforce_prompt_token_budget(
            system, prompt, news, 0, code="CRWD",
            rebuild_prompt=self._rebuild)
        self.assertEqual(out, prompt)


if __name__ == "__main__":
    unittest.main()
