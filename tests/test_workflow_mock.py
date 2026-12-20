"""End-to-end tests for the LangGraph workflow in mock mode and anti-loop guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.agents.doc_writer import REQUIRED_SECTIONS
from src.agents.supervisor import _apply_anti_loop_guard
from src.config import DEFAULT_PORTFOLIO_PATH, Settings
from src.graph.workflow import run_portfolio_analysis


class TestWorkflowMock(unittest.TestCase):
    """Verify full multi-agent orchestration without external API calls."""

    def test_end_to_end_mock_workflow_generates_required_sections(self) -> None:
        settings = Settings.from_env(mock_mode=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "report.md"
            final_state = run_portfolio_analysis(
                DEFAULT_PORTFOLIO_PATH,
                settings,
                output_path=out_file,
            )

            self.assertIsNone(final_state.get("error"))
            self.assertEqual(
                final_state.get("completed_agents"),
                ["read_portfolio_agent", "search_agent", "doc_writer_agent"],
            )
            self.assertEqual(final_state.get("next_agent"), "FINISH")
            self.assertLessEqual(final_state.get("step_count", 0), settings.max_supervisor_steps)
            self.assertTrue(out_file.exists())

            report = out_file.read_text(encoding="utf-8")
            for section in REQUIRED_SECTIONS:
                self.assertIn(f"## {section}", report)

    def test_anti_loop_guard_blocks_repeat_and_max_steps(self) -> None:
        state_repeat = {
            "step_count": 2,
            "max_steps": 10,
            "completed_agents": ["read_portfolio_agent"],
            "report_markdown": "",
            "error": None,
        }
        next_agent, note = _apply_anti_loop_guard("read_portfolio_agent", state_repeat)  # type: ignore[arg-type]
        self.assertEqual(next_agent, "search_agent")
        self.assertIsNotNone(note)

        state_max = {
            "step_count": 10,
            "max_steps": 10,
            "completed_agents": ["read_portfolio_agent"],
            "report_markdown": "",
            "error": None,
        }
        next_agent_max, note_max = _apply_anti_loop_guard("search_agent", state_max)  # type: ignore[arg-type]
        self.assertEqual(next_agent_max, "FINISH")
        self.assertIn("max_steps", note_max or "")


if __name__ == "__main__":
    unittest.main()
