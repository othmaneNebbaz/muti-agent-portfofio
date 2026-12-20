"""Web research agent node powered by Tavily."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings
from src.state import AgentState
from src.tools.search_tools import search_market_news


def _format_mock_summary(results: list[dict[str, Any]]) -> str:
    """Build a concise offline summary from search result records."""
    lines = ["Market research summary (mock mode):"]
    for item in results:
        lines.append(f"- {item['ticker']}: {item['title']} ({item['url']}) — {item['snippet']}")
    return "\n".join(lines)


def create_search_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Build the `search_agent` LangGraph node."""
    llm = (
        None
        if settings.mock_mode
        else ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.2,
        )
    )

    def search_agent(state: AgentState) -> dict[str, Any]:
        completed = list(state.get("completed_agents", []))
        if "search_agent" not in completed:
            completed.append("search_agent")

        portfolio_data = state.get("portfolio_data") or {}
        holdings = portfolio_data.get("holdings", [])

        if not holdings:
            return {
                "error": "Cannot run search_agent: portfolio_data has no holdings.",
                "completed_agents": completed,
                "messages": [
                    AIMessage(
                        content="[search_agent] Missing portfolio holdings; aborting search.",
                        name="search_agent",
                    )
                ],
            }

        results = search_market_news(holdings, mock_mode=settings.mock_mode)

        if settings.mock_mode or llm is None:
            research_summary = _format_mock_summary(results)
        else:
            raw_bullets = "\n".join(
                f"- [{r['ticker']}] {r['title']} ({r['url']}): {r['snippet']}" for r in results
            )
            response = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a financial research analyst. Summarize the web search findings "
                            "by ticker and macro theme, keeping URLs intact for citations."
                        )
                    ),
                    HumanMessage(content=f"Summarize these search results:\n{raw_bullets}"),
                ]
            )
            research_summary = str(response.content)

        return {
            "research_results": results,
            "research_summary": research_summary,
            "completed_agents": completed,
            "messages": [
                AIMessage(
                    content=f"[search_agent] Collected {len(results)} market research items.",
                    name="search_agent",
                )
            ],
        }

    return search_agent
