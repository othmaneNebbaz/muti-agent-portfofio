"""Market web search tools backed by Tavily with offline mock fallback."""

from __future__ import annotations

from typing import Any

from langchain_tavily import TavilySearch

from src.domain.models import SearchResultItem


def _mock_search_for_ticker(ticker: str, sector: str) -> list[SearchResultItem]:
    """Return deterministic offline market news for testing without API calls."""
    query = f"{ticker} {sector} stock market performance outlook"
    return [
        SearchResultItem(
            ticker=ticker,
            query=query,
            title=f"{ticker} Quarterly Earnings & {sector} Sector Momentum",
            url=f"https://example.com/research/{ticker.lower()}-outlook",
            snippet=(
                f"Mock market analysis for {ticker} ({sector}): steady revenue growth, "
                "healthy operating margins, and continued institutional interest amid sector trends."
            ),
        ),
        SearchResultItem(
            ticker=ticker,
            query=query,
            title=f"{sector} Industry Macro Drivers Impacting {ticker}",
            url=f"https://example.com/sector/{sector.lower().replace(' ', '-')}",
            snippet=(
                f"Mock macro brief for {sector}: interest rate expectations and AI/digital "
                f"demand remain key catalysts for {ticker} over the medium term."
            ),
        ),
    ]


def _normalize_tavily_response(
    ticker: str,
    query: str,
    raw_response: Any,
) -> list[SearchResultItem]:
    """Normalize TavilySearch output into `SearchResultItem` records."""
    results_list: list[dict[str, Any]] = []
    if isinstance(raw_response, dict) and isinstance(raw_response.get("results"), list):
        results_list = raw_response["results"]
    elif isinstance(raw_response, list):
        results_list = raw_response

    normalized: list[SearchResultItem] = []
    for item in results_list:
        if not isinstance(item, dict):
            continue
        normalized.append(
            SearchResultItem(
                ticker=ticker,
                query=query,
                title=str(item.get("title") or f"{ticker} Market Update"),
                url=str(item.get("url") or "https://tavily.com"),
                snippet=str(item.get("content") or item.get("snippet") or "")[:400],
            )
        )
    return normalized


def search_market_news(
    holdings: list[dict[str, Any]],
    *,
    mock_mode: bool = False,
    max_results_per_ticker: int = 2,
) -> list[dict[str, Any]]:
    """Fetch recent market context for each holding via Tavily or mock data."""
    if mock_mode:
        mock_items: list[dict[str, Any]] = []
        for holding in holdings:
            ticker = str(holding["ticker"])
            sector = str(holding["sector"])
            for item in _mock_search_for_ticker(ticker, sector):
                mock_items.append(item.model_dump(mode="json"))
        return mock_items

    tavily_tool = TavilySearch(max_results=max_results_per_ticker, topic="news")
    collected: list[dict[str, Any]] = []

    for holding in holdings:
        ticker = str(holding["ticker"])
        sector = str(holding["sector"])
        query = f"{ticker} stock {sector} market performance news outlook"
        raw = tavily_tool.invoke({"query": query})
        for item in _normalize_tavily_response(ticker, query, raw):
            collected.append(item.model_dump(mode="json"))

    return collected
