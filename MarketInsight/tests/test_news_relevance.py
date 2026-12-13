import unittest

from MarketInsight.utils.news_relevance import is_false_positive_company_match


class NewsRelevanceTests(unittest.TestCase):
    def test_rrb_ntpc_exam_headline_is_rejected(self):
        title = "RRB NTPC 10+2 UG Application Status & Exam Date 2026 Out"
        self.assertTrue(is_false_positive_company_match(title, "NTPC"))

    def test_rrb_ntpc_is_rejected_for_exchange_ticker_form(self):
        self.assertTrue(
            is_false_positive_company_match(
                "RRB NTPC Graduate Level Exam City Slip",
                "NTPC.NS",
            )
        )

    def test_ntpc_company_news_is_kept(self):
        self.assertFalse(
            is_false_positive_company_match(
                "NTPC reports higher power generation and quarterly revenue",
                "NTPC",
            )
        )

    def test_other_constituents_are_not_affected(self):
        self.assertFalse(
            is_false_positive_company_match(
                "RRB NTPC recruitment update",
                "HDFCBANK",
            )
        )

    def test_empty_title_is_not_blocked(self):
        self.assertFalse(is_false_positive_company_match("", "NTPC"))


if __name__ == "__main__":
    unittest.main()
