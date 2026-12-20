"""Portfolio reader agent node."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage

from src.domain.validation import PortfolioValidationError
from src.state import AgentState
from src.tools.portfolio_tools import read_portfolio_snapshot


def create_read_portfolio_node() -> Callable[[AgentState], dict[str, Any]]:
    """Build the `read_portfolio_agent` LangGraph node."""

    def read_portfolio_agent(state: AgentState) -> dict[str, Any]:
        completed = list(state.get("completed_agents", []))
        if "read_portfolio_agent" not in completed:
            completed.append("read_portfolio_agent")

        try:
            portfolio_data, portfolio_summary = read_portfolio_snapshot(state["portfolio_path"])
        except PortfolioValidationError as exc:
            return {
                "error": str(exc),
                "completed_agents": completed,
                "messages": [
                    AIMessage(
                        content=f"[read_portfolio_agent] Validation failed: {exc}",
                        name="read_portfolio_agent",
                    )
                ],
            }

        summary_msg = (
            f"[read_portfolio_agent] Loaded '{portfolio_summary['portfolio_name']}' with "
            f"{portfolio_summary['holding_count']} holdings "
            f"(Total: {portfolio_summary['total_invested']} {portfolio_summary['currency']}, "
            f"Top position: {portfolio_summary['top_holding_ticker']} "
            f"at {portfolio_summary['top_holding_weight_pct']}%)."
        )
        return {
            "portfolio_data": portfolio_data,
            "portfolio_summary": portfolio_summary,
            "completed_agents": completed,
            "messages": [AIMessage(content=summary_msg, name="read_portfolio_agent")],
        }

    return read_portfolio_agent
