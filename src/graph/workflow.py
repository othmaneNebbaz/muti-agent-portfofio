"""LangGraph StateGraph assembly and pipeline runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agents import (
    create_doc_writer_node,
    create_read_portfolio_node,
    create_search_node,
    create_supervisor_node,
)
from src.config import Settings
from src.state import AgentState


def _route_from_supervisor(state: AgentState) -> str:
    """Map supervisor `next_agent` state value to a graph node or END."""
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "FINISH":
        return END
    return next_agent


def build_portfolio_graph(settings: Settings):
    """Compile the multi-agent supervisor StateGraph."""
    graph = StateGraph(AgentState)

    graph.add_node("team_supervisor", create_supervisor_node(settings))
    graph.add_node("read_portfolio_agent", create_read_portfolio_node())
    graph.add_node("search_agent", create_search_node(settings))
    graph.add_node("doc_writer_agent", create_doc_writer_node(settings))

    graph.add_edge(START, "team_supervisor")
    graph.add_conditional_edges(
        "team_supervisor",
        _route_from_supervisor,
        {
            "read_portfolio_agent": "read_portfolio_agent",
            "search_agent": "search_agent",
            "doc_writer_agent": "doc_writer_agent",
            END: END,
        },
    )
    graph.add_edge("read_portfolio_agent", "team_supervisor")
    graph.add_edge("search_agent", "team_supervisor")
    graph.add_edge("doc_writer_agent", "team_supervisor")

    return graph.compile()


def run_portfolio_analysis(
    portfolio_path: str | Path,
    settings: Settings,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the multi-agent portfolio analysis workflow and optionally save the report."""
    app = build_portfolio_graph(settings)
    initial_state: AgentState = {
        "messages": [
            HumanMessage(
                content=f"Analyze portfolio at '{portfolio_path}' and generate a structured Markdown report."
            )
        ],
        "portfolio_path": str(portfolio_path),
        "portfolio_data": None,
        "portfolio_summary": None,
        "research_results": [],
        "research_summary": "",
        "report_markdown": "",
        "next_agent": "read_portfolio_agent",
        "step_count": 0,
        "max_steps": settings.max_supervisor_steps,
        "completed_agents": [],
        "error": None,
    }

    final_state = app.invoke(initial_state)

    if output_path and final_state.get("report_markdown") and not final_state.get("error"):
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(final_state["report_markdown"], encoding="utf-8")

    return final_state
