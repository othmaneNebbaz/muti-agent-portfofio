"""Unit tests for JSON portfolio loading, Pydantic validation, and summary metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import DEFAULT_PORTFOLIO_PATH
from src.domain.validation import (
    PortfolioValidationError,
    load_and_validate_portfolio,
    summarize_portfolio,
)


class TestPortfolioValidation(unittest.TestCase):
    """Verify portfolio schema validation and deterministic calculations."""

    def test_sample_portfolio_is_valid_and_summarized(self) -> None:
        portfolio = load_and_validate_portfolio(DEFAULT_PORTFOLIO_PATH)
        summary = summarize_portfolio(portfolio)

        self.assertEqual(summary.holding_count, 5)
        self.assertIn("AAPL", summary.tickers)
        self.assertAlmostEqual(summary.total_invested, 17945.0, places=2)
        self.assertEqual(summary.top_holding_ticker, "MSFT")
        total_weight = sum(s.weight_pct for s in summary.sector_allocations)
        self.assertAlmostEqual(total_weight, 100.0, delta=0.05)

    def test_missing_file_raises_validation_error(self) -> None:
        with self.assertRaises(PortfolioValidationError):
            load_and_validate_portfolio("non_existent_portfolio.json")

    def test_invalid_json_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / "bad.json"
            bad_file.write_text("{invalid json", encoding="utf-8")
            with self.assertRaises(PortfolioValidationError):
                load_and_validate_portfolio(bad_file)

    def test_negative_quantity_raises_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_schema = Path(tmpdir) / "negative.json"
            bad_schema.write_text(
                '{"holdings": [{"ticker": "AAPL", "sector": "Tech", "quantity": -5, '
                '"purchase_price": 100, "invested_amount": 500, "purchase_date": "2024-01-01"}]}',
                encoding="utf-8",
            )
            with self.assertRaises(PortfolioValidationError):
                load_and_validate_portfolio(bad_schema)


if __name__ == "__main__":
    unittest.main()
