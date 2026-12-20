"""Team supervisor node with LLM routing and anti-loop safeguards."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings
from src.domain.models import SupervisorDecision
from src.state import AgentState

WORKER_ORDER = ("read_portfolio_agent", "search_agent", "doc_writer_agent")

SUPERVISOR_SYSTEM_PROMPT = (
    "You are the team_supervisor orchestrating an investment portfolio analysis workflow.\n"
    "Available workers:\n"
    "1. read_portfolio_agent: loads and validates the portfolio JSON and computes summary metrics.\n"
    "2. search_agent: gathers recent market news and sector context via Tavily for the holdings.\n"
    "3. doc_writer_agent: writes the final 7-section Markdown investment report.\n\n"
    "Rules:\n"
    "- Never call a worker that has already completed.\n"
    "- Once all three workers have completed (or report_markdown is ready), choose FINISH.\n"
    "- Return the next_agent and a concise reasoning."
)


def _next_pending_worker(state: AgentState) -> str:
    """Determine the next uncompleted worker in canonical order."""
    completed = set(state.get("completed_agents", []))
    for worker in WORKER_ORDER:
        if worker not in completed:
            return worker
    return "FINISH"


def _apply_anti_loop_guard(
    proposed_next: str,
    state: AgentState,
) -> tuple[str, str | None]:
    """Enforce step limits, error termination, and no-repeat worker routing."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 10)
    completed = set(state.get("completed_agents", []))

    if state.get("error"):
        return "FINISH", f"Stopping workflow due to error: {state['error']}"

    if step_count >= max_steps:
        return "FINISH", f"Anti-loop safeguard triggered: reached max_steps ({max_steps})."

    if state.get("report_markdown"):
        return "FINISH", "Report generated; completing workflow."

    if proposed_next != "FINISH" and proposed_next in completed:
        fallback = _next_pending_worker(state)
        return fallback, (
            f"Anti-loop guard prevented re-running '{proposed_next}'; "
            f"routing to '{fallback}' instead."
        )

    return proposed_next, None


def create_supervisor_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Build the `team_supervisor` LangGraph node."""
    llm = (
        None
        if settings.mock_mode
        else ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        ).with_structured_output(SupervisorDecision)
    )

    def team_supervisor(state: AgentState) -> dict[str, Any]:
        step_count = state.get("step_count", 0) + 1
        completed = state.get("completed_agents", [])

        if settings.mock_mode or llm is None:
            proposed = _next_pending_worker(state)
            reasoning = f"Mock supervisor routing to {proposed} (completed={completed})."
        else:
            status_prompt = (
                f"Current step: {step_count}/{state.get('max_steps', settings.max_supervisor_steps)}\n"
                f"Completed agents: {completed}\n"
                f"Portfolio loaded: {state.get('portfolio_data') is not None}\n"
                f"Research items collected: {len(state.get('research_results', []))}\n"
                f"Report written: {bool(state.get('report_markdown'))}\n"
                "Select the next_agent."
            )
            decision = llm.invoke(
                [
                    SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
                    HumanMessage(content=status_prompt),
                ]
            )
            proposed = decision.next_agent
            reasoning = decision.reasoning

        next_agent, guard_note = _apply_anti_loop_guard(proposed, state)
        final_reason = guard_note or reasoning

        return {
            "next_agent": next_agent,
            "step_count": step_count,
            "messages": [
                AIMessage(
                    content=f"[team_supervisor | step {step_count}] -> {next_agent}: {final_reason}",
                    name="team_supervisor",
                )
            ],
        }

    return team_supervisor
