"""Application configuration and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO_PATH = BASE_DIR / "data" / "sample_portfolio.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the multi-agent portfolio analyzer."""

    google_api_key: str | None
    tavily_api_key: str | None
    gemini_model: str = "gemini-2.5-flash"
    max_supervisor_steps: int = 10
    mock_mode: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        mock_mode: bool = False,
        gemini_model: str | None = None,
        max_steps: int | None = None,
    ) -> Settings:
        """Load settings from `.env` and environment variables."""
        load_dotenv(BASE_DIR / ".env")

        google_key = os.getenv("GOOGLE_API_KEY") or None
        tavily_key = os.getenv("TAVILY_API_KEY") or None
        model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        steps = max_steps or int(os.getenv("MAX_SUPERVISOR_STEPS", "10"))

        if steps < 4:
            raise ValueError("max_supervisor_steps must be at least 4.")

        if not mock_mode:
            missing = []
            if not google_key:
                missing.append("GOOGLE_API_KEY")
            if not tavily_key:
                missing.append("TAVILY_API_KEY")
            if missing:
                joined = ", ".join(missing)
                raise EnvironmentError(
                    f"Missing required environment variable(s): {joined}. "
                    "Set them in .env or run with --mock for offline testing."
                )

        return cls(
            google_api_key=google_key,
            tavily_api_key=tavily_key,
            gemini_model=model,
            max_supervisor_steps=steps,
            mock_mode=mock_mode,
        )
