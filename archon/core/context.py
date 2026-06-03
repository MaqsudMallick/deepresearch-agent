"""Context management for long-horizon execution."""

from datetime import datetime
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from ..infrastructure.observability import get_logger, metrics
from ..infrastructure.config import get_settings

logger = get_logger("core.context")


class Finding(BaseModel):
    """A research finding."""

    content: str
    source: str | None = None
    confidence: float = 0.8
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AgentState(TypedDict, total=False):
    """
    State for the main agent graph.

    This is the LangGraph state that persists across the agent's execution.
    """

    # Core state
    messages: list[Any]
    objective: str
    current_phase: str

    # Research tracking
    findings: list[Finding]
    sources_explored: list[str]
    open_questions: list[str]

    # Execution tracking
    tool_calls: int
    iteration: int
    checkpoints: list[str]

    # Control
    should_continue: bool
    error: str | None


class ContextManager:
    """
    Manages context for long-horizon agent execution.

    Provides:
    - State tracking
    - Context compression
    - Checkpoint management
    - Memory management (MemGPT-style)
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.logger = get_logger("context_manager")
        self._state_history: list[AgentState] = []

    def create_initial_state(self, objective: str) -> AgentState:
        """Create initial agent state."""
        return AgentState(
            messages=[],
            objective=objective,
            current_phase="planning",
            findings=[],
            sources_explored=[],
            open_questions=[],
            tool_calls=0,
            iteration=0,
            checkpoints=[],
            should_continue=True,
            error=None,
        )

    def update_state(
        self,
        state: AgentState,
        **updates: Any,
    ) -> AgentState:
        """Update state with new values."""
        new_state = dict(state)
        new_state.update(updates)
        return AgentState(**new_state)

    def add_finding(
        self,
        state: AgentState,
        content: str,
        source: str | None = None,
        confidence: float = 0.8,
    ) -> AgentState:
        """Add a finding to state."""
        finding = Finding(content=content, source=source, confidence=confidence)
        findings = list(state.get("findings", []))
        findings.append(finding)
        return self.update_state(state, findings=findings)

    def increment_tool_calls(self, state: AgentState) -> AgentState:
        """Increment tool call counter."""
        return self.update_state(
            state,
            tool_calls=state.get("tool_calls", 0) + 1,
        )

    def should_checkpoint(self, state: AgentState) -> bool:
        """Determine if we should create a checkpoint."""
        tool_calls = state.get("tool_calls", 0)
        interval = self.settings.checkpoint_interval
        return tool_calls > 0 and tool_calls % interval == 0

    def should_compress(self, state: AgentState) -> bool:
        """Determine if context should be compressed."""
        messages = state.get("messages", [])
        # Rough token estimate
        total_chars = sum(len(str(m)) for m in messages)
        estimated_tokens = total_chars // 4

        threshold = self.settings.context_window_tokens * 0.7
        return estimated_tokens > threshold

    async def compress_context(self, state: AgentState) -> AgentState:
        """Compress context by summarizing older messages."""
        from ..core.llm import get_default_llm

        messages = state.get("messages", [])
        if len(messages) <= 10:
            return state

        # Keep recent messages, summarize older ones
        recent = messages[-10:]
        older = messages[:-10]

        # Summarize older messages
        llm = get_default_llm()
        older_text = "\n".join(str(m)[:200] for m in older)

        summary_prompt = f"""Summarize the following conversation history concisely, keeping key facts and decisions:

{older_text[:4000]}

Summary:"""

        response = await llm.ainvoke(summary_prompt)
        summary = response.content

        # Create summary message
        from langchain_core.messages import SystemMessage
        summary_message = SystemMessage(
            content=f"[Context Summary]\n{summary}"
        )

        compressed_messages = [summary_message] + recent

        metrics.context_compressions_total.inc()
        self.logger.info(
            "context_compressed",
            original_messages=len(messages),
            compressed_messages=len(compressed_messages),
        )

        return self.update_state(state, messages=compressed_messages)

    def get_progress_summary(self, state: AgentState) -> str:
        """Get a summary of current progress."""
        findings = state.get("findings", [])
        sources = state.get("sources_explored", [])
        questions = state.get("open_questions", [])
        tool_calls = state.get("tool_calls", 0)

        return f"""Progress Summary:
- Phase: {state.get('current_phase', 'unknown')}
- Findings: {len(findings)}
- Sources explored: {len(sources)}
- Open questions: {len(questions)}
- Tool calls: {tool_calls}"""
