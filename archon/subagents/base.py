"""Base subagent class with isolated context and scoped tools."""

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from ..core.llm import get_default_llm
from ..tools.registry import ToolRegistry
from ..infrastructure.observability import get_logger, get_tracer

logger = get_logger("subagent.base")
tracer = get_tracer()


class SubagentConfig(BaseModel):
    """Configuration for a subagent."""

    max_iterations: int = Field(default=10, description="Maximum iterations")
    timeout_seconds: float = Field(default=300, description="Timeout")


class Finding(BaseModel):
    """A finding from subagent execution."""

    content: str = Field(description="Finding content")
    source: str | None = Field(default=None, description="Source")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class SubagentOutput(BaseModel):
    """Output from subagent execution."""

    findings: list[Finding] = Field(default_factory=list)
    summary: str = Field(default="")
    tool_calls: int = Field(default=0)


class SubagentState(BaseModel):
    """State for subagent graph."""

    messages: list[Any] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    tool_calls: int = Field(default=0)
    iteration: int = Field(default=0)
    complete: bool = Field(default=False)


class Subagent(ABC):
    """
    Base class for isolated subagents.

    Each subagent:
    - Runs in its own context (no memory of parent)
    - Has access to a scoped subset of tools
    - Returns structured results
    - Is built as a LangGraph graph
    """

    name: str = "subagent"
    description: str = "A subagent"

    # Override in subclasses
    ALLOWED_TOOL_NAMESPACES: list[str] = []
    SYSTEM_PROMPT: str = "You are a helpful assistant."

    def __init__(self, config: SubagentConfig | None = None) -> None:
        self.config = config or SubagentConfig()
        self.logger = get_logger(f"subagent.{self.name}")
        self.registry = ToolRegistry()
        self._setup_tools()
        self._build_graph()

    def _setup_tools(self) -> None:
        """Set up scoped tools for this subagent."""
        from ..tools.web import get_web_tools
        from ..tools.document import get_document_tools
        from ..tools.knowledge import get_knowledge_tools
        from ..tools.synthesis import get_synthesis_tools

        namespace_tools = {
            "web": get_web_tools,
            "document": get_document_tools,
            "knowledge": get_knowledge_tools,
            "synthesis": get_synthesis_tools,
        }

        for namespace in self.ALLOWED_TOOL_NAMESPACES:
            if namespace in namespace_tools:
                tools = namespace_tools[namespace]()
                self.registry.register_many(tools)

    def _build_graph(self) -> None:
        """Build the LangGraph execution graph."""

        def should_continue(state: dict) -> str:
            """Decide whether to continue or end."""
            if state.get("complete", False):
                return "end"
            if state.get("iteration", 0) >= self.config.max_iterations:
                return "end"
            messages = state.get("messages", [])
            if messages and hasattr(messages[-1], "tool_calls") and messages[-1].tool_calls:
                return "tools"
            return "end"

        async def agent_node(state: dict) -> dict:
            """Run the agent."""
            llm = get_default_llm()
            tools = self.registry.get_langchain_tools()
            llm_with_tools = llm.bind_tools(tools) if tools else llm

            messages = state.get("messages", [])
            if not messages:
                messages = [
                    SystemMessage(content=self.SYSTEM_PROMPT),
                    HumanMessage(content=self._get_task_prompt()),
                ]

            response = await llm_with_tools.ainvoke(messages)

            return {
                "messages": messages + [response],
                "iteration": state.get("iteration", 0) + 1,
            }

        async def tool_node(state: dict) -> dict:
            """Execute tool calls."""
            from langchain_core.messages import ToolMessage

            messages = state.get("messages", [])
            last_message = messages[-1]

            if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
                return state

            tools = self.registry.get_langchain_tools()
            tool_executor = ToolNode(tools, handle_tool_errors=True)

            try:
                tool_result = await tool_executor.ainvoke({"messages": [last_message]})
                tool_messages = list(tool_result.get("messages", []))
            except Exception as e:
                self.logger.error("tool_node_error", error=str(e), error_type=type(e).__name__)
                tool_messages = []

            # Ensure every tool_call_id has a response
            responded_ids = {
                msg.tool_call_id
                for msg in tool_messages
                if hasattr(msg, 'tool_call_id') and msg.tool_call_id
            }
            for tc in last_message.tool_calls:
                if tc["id"] not in responded_ids:
                    self.logger.warning("missing_tool_response", tool_call_id=tc["id"], tool_name=tc.get("name"))
                    tool_messages.append(ToolMessage(
                        content=f"Tool '{tc.get('name', 'unknown')}' did not return a response",
                        tool_call_id=tc["id"],
                    ))

            tool_call_count = state.get("tool_calls", 0) + len(last_message.tool_calls)

            return {
                "messages": messages + tool_messages,
                "tool_calls": tool_call_count,
            }

        # Build graph
        workflow = StateGraph(dict)

        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", tool_node)

        workflow.set_entry_point("agent")

        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "end": END,
            },
        )
        workflow.add_edge("tools", "agent")

        self.graph = workflow.compile()

    @abstractmethod
    def _get_task_prompt(self) -> str:
        """Get the task prompt for this subagent run."""
        pass

    @abstractmethod
    def _extract_findings(self, state: dict) -> list[Finding]:
        """Extract findings from the final state."""
        pass

    async def run(self) -> SubagentOutput:
        """Run the subagent and return structured output."""
        with tracer.start_as_current_span(f"subagent.{self.name}") as span:
            self.logger.info("subagent_starting")

            initial_state = {
                "messages": [],
                "findings": [],
                "tool_calls": 0,
                "iteration": 0,
                "complete": False,
            }

            final_state = await self.graph.ainvoke(initial_state)

            findings = self._extract_findings(final_state)

            # Generate summary
            summary = self._generate_summary(findings, final_state)

            output = SubagentOutput(
                findings=findings,
                summary=summary,
                tool_calls=final_state.get("tool_calls", 0),
            )

            self.logger.info(
                "subagent_complete",
                findings_count=len(findings),
                tool_calls=output.tool_calls,
            )

            return output

    def _generate_summary(self, findings: list[Finding], state: dict) -> str:
        """Generate a summary of the subagent's work."""
        if not findings:
            return "No findings generated."

        return f"Found {len(findings)} findings after {state.get('iteration', 0)} iterations."
