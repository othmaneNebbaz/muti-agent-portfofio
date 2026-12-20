"""CLI entry point for the LangGraph multi-agent portfolio analyzer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import DEFAULT_OUTPUT_DIR, DEFAULT_PORTFOLIO_PATH, Settings
from src.graph.workflow import run_portfolio_analysis


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-agent investment portfolio analyzer built with LangGraph."
    )
    parser.add_argument(
        "--portfolio",
        type=Path,
        default=DEFAULT_PORTFOLIO_PATH,
        help="Path to the input portfolio JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "portfolio_report.md",
        help="Path where the generated Markdown report will be saved.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in offline test mode without calling Gemini or Tavily APIs.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override Gemini model name (e.g., gemini-2.5-flash).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum supervisor routing steps (anti-loop safeguard).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the portfolio analysis workflow from the CLI."""
    args = parse_args(argv)

    try:
        settings = Settings.from_env(
            mock_mode=args.mock,
            gemini_model=args.model,
            max_steps=args.max_steps,
        )
    except (EnvironmentError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    final_state = run_portfolio_analysis(
        args.portfolio,
        settings,
        output_path=args.output,
    )

    print("=== Execution Trace ===")
    for msg in final_state.get("messages", []):
        print(f"- {msg.content}")

    if final_state.get("error"):
        print(f"\nWorkflow stopped with error: {final_state['error']}", file=sys.stderr)
        return 1

    print(f"\nReport successfully written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
