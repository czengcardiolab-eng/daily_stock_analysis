# -*- coding: utf-8 -*-
"""Prompt token budget guard (2026-12-16 run #39 Groq ITPM rejection)."""
import unittest
from unittest.mock import patch

from src.analyzer import GeminiAnalyzer, estimate_prompt_tokens, trim_news_context_to_budget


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


if __name__ == "__main__":
    unittest.main()
