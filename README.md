markdown# Deep Research AI Agent

> Give it a research question. 4 AI agents collaborate to search 
> the web, evaluate results, and write a structured report.

## How It Works
Question → Planner → Researcher → Critic → Synthesizer → Report

**Planner** — Breaks question into 3 focused sub-questions  
**Researcher** — Searches web via Tavily for each sub-question  
**Critic** — Scores results 1-5, triggers re-search if quality is low  
**Synthesizer** — Writes structured Markdown report with citations  

## Features
- 4-agent LangGraph workflow with self-correction loop
- Live web search via Tavily API (free tier)
- Multi-provider LLM — switch with one line in `.env`
- Reports saved as Markdown to `reports/` folder
- FastAPI server with REST endpoint
- CLI runner — no server needed for quick research

## Tech Stack
| Layer | Technology |
|---|---|
| Agent Orchestration | LangGraph |
| LLM | Groq (llama-3.3-70b-versatile) |
| Web Search | Tavily API |
| API | FastAPI + Uvicorn |
| Testing | Pytest |

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Add GROQ_API_KEY and TAVILY_API_KEY
```

### 3. Run via CLI
```bash
python -m scripts.run_research
# Enter your research question when prompted
```

### 4. Or run as API server
```bash
python -m api.app
# POST http://localhost:8001/research
# { "question": "What are the latest trends in agentic AI?" }
```

## Switch LLM Provider
Edit `.env` only — zero code changes:
```env
# Groq (free)
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile

# Claude
LLM_PROVIDER=anthropic
LLM_MODEL=claude-haiku-4-5-20251001

# GPT-4o
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
```

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/research` | Run research pipeline |

## Project Structure
deep-research-agent/
├── config/settings.py         # Centralized config
├── core/llm_factory.py        # Provider-agnostic LLM factory
├── agents/
│   ├── state.py               # Shared LangGraph state
│   ├── planner.py             # Decomposes question
│   ├── researcher.py          # Web search via Tavily
│   ├── critic.py              # Quality scoring
│   └── synthesizer.py         # Report writing
├── graph/research_graph.py    # LangGraph workflow
├── api/app.py                 # FastAPI application
├── scripts/run_research.py    # CLI runner
└── tests/                     # Unit tests

## Running Tests
```bash
python -m pytest tests/ -v
```

## Sample Output
The agent produces structured Markdown reports with:
- Executive Summary
- Key Findings
- Analysis
- Conclusion
- Sources