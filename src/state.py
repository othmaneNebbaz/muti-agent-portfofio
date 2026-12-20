"""Shared LangGraph state definition for the multi-agent portfolio workflow."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State passed between the supervisor and worker agents in LangGraph."""

    messages: Annotated[list[BaseMessage], add_messages]
    portfolio_path: str
    portfolio_data: dict[str, Any] | None
    portfolio_summary: dict[str, Any] | None
    research_results: list[dict[str, Any]]
    research_summary: str
    report_markdown: str
    next_agent: str
    step_count: int
    max_steps: int
    completed_agents: list[str]
    error: str | None
