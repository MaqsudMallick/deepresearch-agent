# Archon: Deep Research Agent - Technical Memo

## What We Built

A production-grade autonomous research agent with **61 tools across 6 namespaces**:

- **web** (12 tools): Search (Brave/SerpAPI/arXiv), fetch pages, extract tables/links, assess credibility
- **document** (11 tools): Parse PDF/HTML/Markdown, extract citations/figures, chunk, summarize
- **knowledge** (12 tools): Fact storage, entity graph, validation, clustering, timeline
- **synthesis** (14 tools): Outlining, drafting, citation formatting, fact-checking, report export
- **context** (6 tools): Plan management, checkpointing, context compression
- **subagent** (6 tools): Spawn isolated researcher/analyst/fact-checker/synthesizer subagents

**Architecture highlights:**
- LangGraph state machine with async SQLite checkpointing for long-horizon execution
- Model-driven tool selection (LLM chooses tools via schemas, no hardcoded routing)
- Typed I/O contracts via Pydantic enabling tool composability
- Rate limiting (token bucket), retry with exponential backoff, structured logging
- Provider-agnostic LLM interface (Anthropic, OpenAI, Ollama)

## What We Cut

- **Real subagent parallelism**: Subagent tools exist but spawn sequentially, not truly parallel
- **Vector search**: Qdrant integration is stubbed; knowledge tools use SQLite only
- **Evaluation harness**: Benchmark infrastructure exists but metrics are placeholder
- **Web scraping robustness**: No JavaScript rendering, limited anti-bot handling
- **Citation verification**: `synthesis.fact_check` does LLM-based checking, not source re-fetch

## What More Time Would Address

1. **Streaming output**: Currently batch-only; streaming would improve UX for long research
2. **Human-in-the-loop**: LangGraph supports interrupts; we'd add approval gates for expensive operations
3. **Persistent vector store**: Wire up Qdrant properly for semantic search over findings
4. **Better error recovery**: Currently fails fast; could retry failed tool chains or ask user
5. **Multi-modal**: PDF figure extraction exists but no image understanding

## Design Decision: Model-Driven Tool Selection

**Our approach**: All 61 tool schemas are passed to the LLM; it chooses which to call based on semantic descriptions.

**Alternative**: Hard-coded routing (e.g., "if query mentions 'paper', use academic search").

**Why we chose model-driven**:
1. **Flexibility**: Adding tools requires no routing logic changes
2. **Emergent composition**: LLM discovers tool chains we didn't anticipate
3. **Graceful degradation**: If one tool fails, LLM naturally tries alternatives
4. **Simpler code**: No decision trees to maintain

**Trade-off acknowledged**: Costs more tokens sending all schemas. Mitigation: namespace-scoped tool subsets for subagents (researcher only gets web+document tools). For 61 tools, schema overhead is ~2K tokens—acceptable for models with 128K+ context.

---

*Built in 5 days. The agent successfully conducts multi-source research using arXiv, synthesizes findings, and produces structured reports with citations.*
