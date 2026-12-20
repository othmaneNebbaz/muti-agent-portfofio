"""Pydantic schemas for portfolio data, market research, and supervisor routing."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PortfolioHolding(BaseModel):
    """Single asset holding inside an investment portfolio."""

    ticker: str = Field(..., min_length=1, max_length=12, description="Asset ticker symbol (e.g., AAPL)")
    company_name: str | None = Field(default=None, description="Company or asset name")
    sector: str = Field(..., min_length=1, description="Market sector")
    quantity: float = Field(..., gt=0, description="Number of units held")
    purchase_price: float = Field(..., gt=0, description="Unit purchase price")
    invested_amount: float = Field(..., gt=0, description="Total capital invested in this position")
    purchase_date: date = Field(..., description="Purchase date in YYYY-MM-DD format")

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        """Strip whitespace and normalize ticker symbols to uppercase."""
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("Ticker symbol cannot be blank.")
        return cleaned

    @field_validator("sector")
    @classmethod
    def clean_sector(cls, value: str) -> str:
        """Ensure sector is non-blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Sector cannot be blank.")
        return cleaned


class PortfolioData(BaseModel):
    """Validated investment portfolio JSON structure."""

    portfolio_name: str = Field(default="Investment Portfolio", min_length=1)
    owner: str = Field(default="Investor", min_length=1)
    currency: str = Field(default="USD", min_length=3, max_length=5)
    investment_horizon: str = Field(default="Medium-to-Long Term")
    risk_profile: str = Field(default="Moderate")
    holdings: list[PortfolioHolding] = Field(..., min_length=1)


class SectorAllocation(BaseModel):
    """Aggregated investment allocation per sector."""

    sector: str
    invested_amount: float
    weight_pct: float


class PortfolioSummary(BaseModel):
    """Deterministic metrics computed from validated portfolio holdings."""

    portfolio_name: str
    currency: str
    total_invested: float
    holding_count: int
    tickers: list[str]
    sector_allocations: list[SectorAllocation]
    top_holding_ticker: str
    top_holding_weight_pct: float


class SearchResultItem(BaseModel):
    """Normalized web search result returned by Tavily or mock search."""

    ticker: str
    query: str
    title: str
    url: str
    snippet: str


AgentRoute = Literal[
    "read_portfolio_agent",
    "search_agent",
    "doc_writer_agent",
    "FINISH",
]


class SupervisorDecision(BaseModel):
    """Structured routing decision emitted by the team supervisor."""

    next_agent: AgentRoute
    reasoning: str = Field(..., min_length=1)
