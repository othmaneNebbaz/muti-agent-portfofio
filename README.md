# Mini Project 3: Implementing Multi-Agent Systems Using LangGraph

A layered Python multi-agent application built with **LangGraph**, **LangChain**, **Google Gemini**, **Tavily Search**, and **Pydantic**.  
The system validates an investment portfolio in JSON format, gathers live market intelligence via Tavily, and orchestrates specialized agents through a supervisor to produce a structured 7-section Markdown report.

---

## Table of Contents

- [Overview & Agents](#overview--agents)
- [Project Structure](#project-structure)
- [Diagrams](#diagrams)
  - [1. Layered Architecture](#1-layered-architecture)
  - [2. LangGraph Workflow Graph](#2-langgraph-workflow-graph)
  - [3. Domain & State Class Diagram](#3-domain--state-class-diagram)
  - [4. Execution Sequence Diagram](#4-execution-sequence-diagram)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Testing (Offline Mock Mode)](#testing-offline-mock-mode)
- [Adapting to Another Domain](#adapting-to-another-domain)

---

## Overview & Agents

The workflow is coordinated by a central supervisor (`team_supervisor`) that routes execution across three worker nodes:

1. **`team_supervisor`**: Inspects the shared `AgentState`, selects the next worker using Gemini structured output (or deterministic routing in `--mock` mode), and enforces **anti-loop safeguards** (`max_steps`, error termination, and no-repeat worker guards).
2. **`read_portfolio_agent`**: Loads the input JSON file, validates every holding against Pydantic schemas (`PortfolioData`, `PortfolioHolding`), and computes deterministic portfolio metrics (`PortfolioSummary`).
3. **`search_agent`**: Queries **Tavily** (`langchain-tavily`) for recent market news and sector drivers for each ticker, then summarizes the findings.
4. **`doc_writer_agent`**: Synthesizes portfolio metrics and web research into a structured Markdown report containing the exact 7 required sections:
   - `Introduction on market landscape`
   - `Portfolio Overview`
   - `Investment Strategy`
   - `Performance Analysis`
   - `Recommendations`
   - `Conclusion`
   - `References`

---

## Project Structure

```text
multi-agents-portfolio/
├── .env.example              # Environment variable template (GOOGLE_API_KEY, TAVILY_API_KEY)
├── .gitignore
├── requirements.txt          # Core dependencies
├── README.md                 # Documentation and architecture diagrams
├── main.py                   # CLI entry point (--portfolio, --output, --mock, --max-steps, --model)
├── data/
│   └── sample_portfolio.json # Sample portfolio (AAPL, MSFT, NVDA, JNJ, V)
├── outputs/                  # Generated Markdown reports (ignored by git)
├── src/
│   ├── __init__.py
│   ├── config.py             # Settings & .env loader
│   ├── state.py              # LangGraph AgentState TypedDict
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── models.py         # Pydantic models & SupervisorDecision
│   │   └── validation.py     # JSON loading, schema validation, summary metrics
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── portfolio_tools.py # Portfolio snapshot reader
│   │   └── search_tools.py    # TavilySearch wrapper + offline mock fallback
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── supervisor.py     # team_supervisor + anti-loop safeguard
│   │   ├── read_portfolio.py # read_portfolio_agent
│   │   ├── search.py         # search_agent
│   │   └── doc_writer.py     # doc_writer_agent
│   └── graph/
│       ├── __init__.py
│       └── workflow.py       # StateGraph assembly and run_portfolio_analysis()
└── tests/
    ├── __init__.py
    ├── test_validation.py    # JSON validation & summary unit tests
    └── test_workflow_mock.py # End-to-end mock workflow & anti-loop tests
```

---

## Diagrams

### 1. Layered Architecture

```mermaid
flowchart TD
    CLI["CLI Layer (main.py)"] --> Graph["Orchestration Layer (src/graph/workflow.py)"]
    Graph --> Agents["Agent Layer (supervisor, read_portfolio, search, doc_writer)"]
    Agents --> Tools["Tool Layer (portfolio_tools, search_tools)"]
    Agents --> Config["Config Layer (src/config.py)"]
    Tools --> Domain["Domain Layer (models.py, validation.py)"]
    Graph --> State["Shared State (src/state.py)"]
```

### 2. LangGraph Workflow Graph

```mermaid
flowchart LR
    START((START)) --> SUP["team_supervisor"]
    SUP -->|read_portfolio_agent| READ["read_portfolio_agent"]
    SUP -->|search_agent| SEARCH["search_agent"]
    SUP -->|doc_writer_agent| WRITER["doc_writer_agent"]
    SUP -->|FINISH| END((END))

    READ --> SUP
    SEARCH --> SUP
    WRITER --> SUP
```

### 3. Domain & State Class Diagram

```mermaid
classDiagram
    class PortfolioHolding {
        +str ticker
        +str company_name
        +str sector
        +float quantity
        +float purchase_price
        +float invested_amount
        +date purchase_date
    }

    class PortfolioData {
        +str portfolio_name
        +str owner
        +str currency
        +str investment_horizon
        +str risk_profile
        +list~PortfolioHolding~ holdings
    }

    class PortfolioSummary {
        +str portfolio_name
        +str currency
        +float total_invested
        +int holding_count
        +list~str~ tickers
        +list~SectorAllocation~ sector_allocations
        +str top_holding_ticker
        +float top_holding_weight_pct
    }

    class SupervisorDecision {
        +AgentRoute next_agent
        +str reasoning
    }

    PortfolioData "1" *-- "1..*" PortfolioHolding
```

### 4. Execution Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant CLI as main.py
    participant Sup as team_supervisor
    participant Read as read_portfolio_agent
    participant Search as search_agent
    participant Writer as doc_writer_agent

    User->>CLI: Run portfolio analysis
    CLI->>Sup: Invoke StateGraph(initial_state)
    Sup->>Read: Route to read_portfolio_agent
    Read-->>Sup: portfolio_data + portfolio_summary
    Sup->>Search: Route to search_agent
    Search-->>Sup: research_results + research_summary
    Sup->>Writer: Route to doc_writer_agent
    Writer-->>Sup: report_markdown (7 sections)
    Sup-->>CLI: FINISH (final_state)
    CLI-->>User: Save Markdown report to outputs/
```

---

## Installation & Setup

1. Ensure Python and the pre-configured `.venv` are available (dependencies: `langgraph`, `langchain-core`, `langchain-tavily`, `langchain-google-genai`, `python-dotenv`, `pydantic`).
2. Copy `.env.example` to `.env` and fill in your API keys for live execution:
   - `GOOGLE_API_KEY`
   - `TAVILY_API_KEY`

---

## Usage

### Live Mode (Gemini + Tavily)

```powershell
.\.venv\Scripts\python.exe main.py --portfolio data/sample_portfolio.json --output outputs/portfolio_report.md
```

### Offline Mock Mode (No API Calls)

```powershell
.\.venv\Scripts\python.exe main.py --mock --portfolio data/sample_portfolio.json --output outputs/portfolio_report.md
```

---

## Testing (Offline Mock Mode)

Run the full `unittest` suite without requiring API keys:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Adapting to Another Domain

Because the orchestration (`team_supervisor` + `StateGraph`) is decoupled from the domain schemas and tools, adapting this system to another domain requires minimal changes:

1. **Domain Schemas (`src/domain/models.py` & `validation.py`)**: Replace `PortfolioData` / `PortfolioHolding` with the target domain's JSON schema (e.g., an e-commerce product catalog, a clinical trial dataset, or a vendor risk inventory).
2. **Research Queries (`src/tools/search_tools.py`)**: Update the Tavily query templates to fetch domain-specific external context (e.g., competitor pricing, regulatory updates, or CVEs).
3. **Report Sections (`src/agents/doc_writer.py`)**: Update `REQUIRED_SECTIONS` and the writer prompt to match the target domain's report structure.
