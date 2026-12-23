"""Markdown report writer agent node."""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings
from src.state import AgentState

REQUIRED_SECTIONS = (
    "Introduction on market landscape",
    "Portfolio Overview",
    "Investment Strategy",
    "Performance Analysis",
    "Recommendations",
    "Conclusion",
    "References",
)


def _render_mock_report(
    portfolio_data: dict[str, Any],
    portfolio_summary: dict[str, Any],
    research_results: list[dict[str, Any]],
) -> str:
    """Generate a deterministic 7-section Markdown report without external API calls."""
    currency = portfolio_summary["currency"]
    holdings = portfolio_data.get("holdings", [])
    allocations = portfolio_summary.get("sector_allocations", [])

    holdings_rows = "\n".join(
        f"| {h['ticker']} | {h.get('company_name') or h['ticker']} | {h['sector']} | "
        f"{h['quantity']} | {h['purchase_price']:.2f} {currency} | "
        f"{h['invested_amount']:.2f} {currency} | {h['purchase_date']} |"
        for h in holdings
    )
    sector_bullets = "\n".join(
        f"- **{s['sector']}**: {s['invested_amount']:.2f} {currency} ({s['weight_pct']}%)"
        for s in allocations
    )
    reference_bullets = "\n".join(
        f"- [{r['title']}]({r['url']}) — *{r['ticker']}*"
        for r in research_results
    ) or "- No external references collected."

    return f"""# Investment Portfolio Analysis Report: {portfolio_summary['portfolio_name']}

## Introduction on market landscape

Global equity markets remain shaped by interest-rate expectations, enterprise AI adoption, and sector rotation between high-growth technology leaders and defensive cash-flow businesses. Recent market intelligence across the portfolio's core tickers ({', '.join(portfolio_summary['tickers'])}) highlights steady earnings resilience alongside elevated valuation sensitivity in growth sectors.

## Portfolio Overview

- **Owner**: {portfolio_data.get('owner', 'Investor')}
- **Total Invested**: {portfolio_summary['total_invested']:.2f} {currency}
- **Number of Holdings**: {portfolio_summary['holding_count']}
- **Largest Position**: {portfolio_summary['top_holding_ticker']} ({portfolio_summary['top_holding_weight_pct']}%)

| Ticker | Company | Sector | Quantity | Purchase Price | Invested Amount | Purchase Date |
| --- | --- | --- | ---: | ---: | ---: | --- |
{holdings_rows}

### Sector Allocation
{sector_bullets}

## Investment Strategy

The portfolio follows a **{portfolio_data.get('risk_profile', 'Moderate')}** risk profile with a **{portfolio_data.get('investment_horizon', 'Long-term')}** horizon. Capital is anchored in large-cap technology and semiconductor leaders for growth, balanced by healthcare and financial services exposure to dampen volatility.

## Performance Analysis

- **Concentration Check**: The largest single position ({portfolio_summary['top_holding_ticker']}) represents {portfolio_summary['top_holding_weight_pct']}% of invested capital, keeping single-stock concentration within a manageable range.
- **Sector Balance**: Sector weights show primary exposure to {allocations[0]['sector']} ({allocations[0]['weight_pct']}%), while defensive and financial holdings provide diversification benefits.
- **Market Sentiment**: Research notes indicate constructive fundamentals across core holdings, though macro rate shifts and sector cyclicality warrant ongoing monitoring.

## Recommendations

1. **Rebalance Sector Weights Periodically**: Monitor combined technology and semiconductor exposure so it stays aligned with the target risk profile.
2. **Maintain Diversification**: Consider adding defensive or fixed-income/dividend exposure if growth positions appreciate significantly.
3. **Review Entry Cost Basis**: Track upcoming quarterly earnings against purchase prices to identify opportunistic averaging or profit-taking levels.

## Conclusion

Overall, **{portfolio_summary['portfolio_name']}** is well-structured for long-term capital appreciation with a clear core-growth tilt and foundational diversification. Disciplined rebalancing and regular earnings reviews will help preserve risk-adjusted returns.

## References

{reference_bullets}
"""

def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content).strip()

def create_doc_writer_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Build the `doc_writer_agent` LangGraph node."""
    llm = (
        None
        if settings.mock_mode
        else ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.3,
        )
    )

    def doc_writer_agent(state: AgentState) -> dict[str, Any]:
        completed = list(state.get("completed_agents", []))
        if "doc_writer_agent" not in completed:
            completed.append("doc_writer_agent")

        portfolio_data = state.get("portfolio_data") or {}
        portfolio_summary = state.get("portfolio_summary") or {}
        research_results = state.get("research_results", [])
        research_summary = state.get("research_summary", "")

        if settings.mock_mode or llm is None:
            report_md = _render_mock_report(portfolio_data, portfolio_summary, research_results)
        else:
            sections_list = "\n".join(f"- `## {sec}`" for sec in REQUIRED_SECTIONS)
            prompt = (
                "Write a comprehensive, professional Markdown investment report using ONLY the provided data.\n"
                f"You MUST include these exact level-2 headings in order:\n{sections_list}\n\n"
                f"Portfolio Summary:\n{json.dumps(portfolio_summary, indent=2)}\n\n"
                f"Portfolio Holdings:\n{json.dumps(portfolio_data.get('holdings', []), indent=2)}\n\n"
                f"Market Research Summary:\n{research_summary}\n\n"
                f"Raw Sources:\n{json.dumps(research_results, indent=2)}"
            )
            response = llm.invoke(
                [
                    SystemMessage(
                        content="You are an institutional investment analyst writing a structured Markdown report."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            report_md = _extract_text(response.content)

        return {
            "report_markdown": report_md,
            "completed_agents": completed,
            "messages": [
                AIMessage(
                    content="[doc_writer_agent] Generated structured 7-section Markdown report.",
                    name="doc_writer_agent",
                )
            ],
        }

    return doc_writer_agent

