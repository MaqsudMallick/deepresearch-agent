# Archon: Autonomous Deep Research Agent

A production-grade autonomous agent for conducting deep research with 62 tools across 6 namespaces.

## Features

- **62 tools across 6 namespaces**: web, document, knowledge, synthesis, context, subagent
- **Subagent orchestration**: Spawn isolated subagents for parallel research threads
- **Long-horizon execution**: LangGraph state machine with checkpointing and context compression
- **Production scaffolding**: Observability, retry with backoff, rate limiting, typed errors
- **Composable tool I/O**: Pydantic-typed inputs/outputs enabling tool chains

## Installation

```bash
uv sync
```

## Usage

```bash
# Run research
uv run archon run "What are the main approaches to renewable energy storage?"

# List tools
uv run archon tools

# Run benchmarks
uv run archon evaluate
```

## Architecture

```
archon/
├── core/           # LangGraph agent, planner, context manager
├── tools/          # 62 tools in 6 namespaces
├── subagents/      # Isolated subagent implementations
├── storage/        # SQLite + Qdrant knowledge base
├── infrastructure/ # Observability, retry, rate limiting
├── evaluation/     # Benchmark harness
└── tests/          # Unit and integration tests
```

## Configuration

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:
- `ARCHON_ANTHROPIC_API_KEY` - Anthropic API key (if using Claude)
- `ARCHON_OPENAI_API_KEY` - OpenAI API key (if using GPT models)
- `ARCHON_LLM_PROVIDER` - LLM provider: `anthropic`, `openai`, or `ollama`
- `ARCHON_LLM_MODEL` - Model name (e.g., `claude-sonnet-4-20250514`)

## Tool Namespaces

| Namespace | Tools | Description |
|-----------|-------|-------------|
| web | 12 | Search, fetch, parse web content |
| document | 11 | Parse PDFs, HTML, extract citations |
| knowledge | 12 | Store facts, build knowledge graph |
| synthesis | 14 | Outline, draft, cite, format reports |
| context | 6 | Checkpoints, plan management |
| subagent | 6 | Spawn isolated research subagents |

## License

MIT
