"""JSON portfolio loading, Pydantic validation, and summary calculations."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from src.domain.models import PortfolioData, PortfolioSummary, SectorAllocation


class PortfolioValidationError(ValueError):
    """Raised when a portfolio JSON file cannot be read or fails validation."""


def load_and_validate_portfolio(path: str | Path) -> PortfolioData:
    """Load a JSON file from disk and validate it against `PortfolioData`."""
    file_path = Path(path)
    if not file_path.exists():
        raise PortfolioValidationError(f"Portfolio file not found: {file_path}")
    if not file_path.is_file():
        raise PortfolioValidationError(f"Portfolio path is not a file: {file_path}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        raw_data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise PortfolioValidationError(f"Invalid JSON syntax in {file_path}: {exc}") from exc
    except OSError as exc:
        raise PortfolioValidationError(f"Unable to read {file_path}: {exc}") from exc

    try:
        return PortfolioData.model_validate(raw_data)
    except ValidationError as exc:
        raise PortfolioValidationError(f"Portfolio schema validation failed: {exc}") from exc


def summarize_portfolio(portfolio: PortfolioData) -> PortfolioSummary:
    """Compute deterministic totals, sector weights, and top concentration."""
    total_invested = round(sum(h.invested_amount for h in portfolio.holdings), 2)
    sector_totals: dict[str, float] = defaultdict(float)
    for holding in portfolio.holdings:
        sector_totals[holding.sector] += holding.invested_amount

    allocations = [
        SectorAllocation(
            sector=sector,
            invested_amount=round(amount, 2),
            weight_pct=round((amount / total_invested) * 100, 2) if total_invested > 0 else 0.0,
        )
        for sector, amount in sorted(sector_totals.items(), key=lambda item: item[1], reverse=True)
    ]

    top_holding = max(portfolio.holdings, key=lambda h: h.invested_amount)
    top_weight = (
        round((top_holding.invested_amount / total_invested) * 100, 2)
        if total_invested > 0
        else 0.0
    )

    return PortfolioSummary(
        portfolio_name=portfolio.portfolio_name,
        currency=portfolio.currency,
        total_invested=total_invested,
        holding_count=len(portfolio.holdings),
        tickers=[h.ticker for h in portfolio.holdings],
        sector_allocations=allocations,
        top_holding_ticker=top_holding.ticker,
        top_holding_weight_pct=top_weight,
    )
