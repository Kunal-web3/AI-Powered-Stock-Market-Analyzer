import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_PATH = PROJECT_ROOT / "utils" / "tools.py"


class MarketNewsContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = TOOLS_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)

    def test_nifty_constituent_list_has_50_unique_symbols(self):
        market_news = next(
            node for node in self.tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "get_market_news"
        )
        assignment = next(
            node for node in ast.walk(market_news)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "constituents" for target in node.targets)
        )
        constituents = ast.literal_eval(assignment.value)
        symbols = [row[1] for row in constituents]
        self.assertEqual(len(constituents), 50)
        self.assertEqual(len(set(symbols)), 50)

    def test_market_news_uses_finbert_not_keyword_heuristic(self):
        self.assertIn('"sentiment_method": "finbert" if sentiment_status == "success"', self.source)
        self.assertNotIn('"sentiment_method": "headline_keyword_heuristic"', self.source)


    def test_market_news_uses_two_hour_cache_for_free_plan_quota(self):
        self.assertIn("_NIFTY50_NEWS_CACHE_TTL_SECONDS = 2 * 60 * 60", self.source)
        self.assertIn("< _NIFTY50_NEWS_CACHE_TTL_SECONDS", self.source)

    def test_disambiguation_helper_is_used_by_both_news_tools(self):
        self.assertGreaterEqual(
            self.source.count("is_false_positive_company_match("),
            3,
        )


if __name__ == "__main__":
    unittest.main()
