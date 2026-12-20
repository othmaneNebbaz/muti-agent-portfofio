"""Portfolio reading and summarization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.domain.validation import load_and_validate_portfolio, summarize_portfolio


def read_portfolio_snapshot(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load, validate, and summarize a JSON portfolio file."""
    portfolio = load_and_validate_portfolio(path)
    summary = summarize_portfolio(portfolio)
    return portfolio.model_dump(mode="json"), summary.model_dump(mode="json")
