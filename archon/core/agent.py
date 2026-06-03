"""Main Archon agent built on LangGraph."""

from typing import Any, Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

from .context import AgentState, ContextManager
from .planner import ResearchPlanner, ResearchPlan
from .llm import get_default_llm
from ..tools.registry import ToolRegistry, get_registry
from ..tools.web import get_web_tools
from ..tools.document import get_document_tools
from ..tools.knowledge import get_knowledge_tools
from ..tools.synthesis import get_synthesis_tools
from ..tools.context import get_context_tools
from ..tools.subagent import get_subagent_tools
from ..storage.context_store import get_context_store
from ..infrastructure.observability import get_logger, get_tracer, metrics
from ..infrastructure.config import get_settings

logger = get_logger("core.agent")
tracer = get_tracer()


SYSTEM_PROMPT = """You are Archon, an autonomous deep research agent. Your goal is to conduct thorough research on complex topics and produce well-sourced, accurate outputs.

## Your Capabilities
You have access to tools across multiple namespaces:
- **web**: Search the web, fetch pages, analyze credibility
- **document**: Parse and analyze documents, extract citations
- **knowledge**: Store and query facts, build a knowledge graph
- **synthesis**: Create outlines, draft content, format citations
- **context**: Manage your research plan and progress
- **subagent**: Spawn specialized subagents for parallel work

## Research Process
1. **Plan**: Create a research plan with clear tasks
2. **Gather**: Search for sources, fetch relevant content
3. **Analyze**: Extract key information, identify claims
4. **Verify**: Fact-check important claims
5. **Synthesize**: Integrate findings into coherent output
6. **Review**: Check for gaps and verify citations

## Guidelines
- Stay focused on the research objective
- Prioritize credible, authoritative sources
- Track your findings in the knowledge base
- Use subagents for parallel exploration of subtopics
- Create checkpoints at key milestones
- Compress context when it gets long to maintain coherence

Always attribute information to sources. When uncertain, say so."""


class ArchonAgent:
    """
    The main Archon research agent.

    Built on LangGraph with:
    - 62 tools across 6 namespaces
    - Subagent orchestration for parallel work
    - Explicit context management
    - Checkpoint-based persistence
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.logger = get_logger("archon")
        self.registry = get_registry()
        self.context_manager = ContextManager()
        self.planner = ResearchPlanner()
        self._setup_tools()
        self._workflow = None
        self._graph = None
        self._build_workflow()

    def _setup_tools(self) -> None:
        """Register all tools."""
        tool_getters = [
            get_web_tools,
            get_document_tools,
            get_knowledge_tools,
            get_synthesis_tools,
            get_context_tools,
            get_subagent_tools,
        ]

        for getter in tool_getters:
            tools = getter()
            self.registry.register_many(tools)

        self.logger.info(
            "tools_registered",
            total=len(self.registry),
            namespaces=len(self.registry.get_namespaces()),
        )

    def _build_workflow(self) -> None:
        """Build the LangGraph workflow (without checkpointer)."""

        def should_continue(state: AgentState) -> Literal["tools", "compress", "checkpoint", "end"]:
            """Decide next action."""
            if not state.get("should_continue", True):
                return "end"

            if state.get("iteration", 0) >= self.settings.max_iterations:
                return "end"

            # ALWAYS execute pending tool calls first - OpenAI requires responses for all tool_call_ids
            messages = state.get("messages", [])
            if messages and hasattr(messages[-1], "tool_calls") and messages[-1].tool_calls:
                return "tools"

            # Only compress/checkpoint after tool calls are handled
            if self.context_manager.should_compress(state):
                return "compress"

            if self.context_manager.should_checkpoint(state):
                return "checkpoint"

            return "end"

        async def agent_node(state: AgentState) -> AgentState:
            """Main agent reasoning node."""
            llm = get_default_llm()
            tools = self.registry.get_langchain_tools()
            llm_with_tools = llm.bind_tools(tools)

            messages = state.get("messages", [])
            if not messages:
                # Initialize with system prompt and objective
                messages = [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=f"Research objective: {state.get('objective', 'Unknown')}"),
                ]

            response = await llm_with_tools.ainvoke(messages)

            metrics.agent_iterations_total.labels(agent_type="main").inc()

            return self.context_manager.update_state(
                state,
                messages=messages + [response],
                iteration=state.get("iteration", 0) + 1,
            )

        async def tool_node(state: AgentState) -> AgentState:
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
                logger.error("tool_node_error", error=str(e), error_type=type(e).__name__)
                tool_messages = []

            # Ensure every tool_call_id has a response
            responded_ids = {
                msg.tool_call_id
                for msg in tool_messages
                if hasattr(msg, 'tool_call_id') and msg.tool_call_id
            }
            for tc in last_message.tool_calls:
                if tc["id"] not in responded_ids:
                    logger.warning("missing_tool_response", tool_call_id=tc["id"], tool_name=tc.get("name"))
                    tool_messages.append(ToolMessage(
                        content=f"Tool '{tc.get('name', 'unknown')}' did not return a response",
                        tool_call_id=tc["id"],
                    ))

            tool_call_count = state.get("tool_calls", 0) + len(last_message.tool_calls)

            return self.context_manager.update_state(
                state,
                messages=messages + tool_messages,
                tool_calls=tool_call_count,
            )

        async def compress_node(state: AgentState) -> AgentState:
            """Compress context when needed."""
            return await self.context_manager.compress_context(state)

        async def checkpoint_node(state: AgentState) -> AgentState:
            """Create a checkpoint."""
            import uuid

            checkpoint_id = str(uuid.uuid4())[:8]
            checkpoints = list(state.get("checkpoints", []))
            checkpoints.append(checkpoint_id)

            metrics.checkpoints_total.inc()

            self.logger.info(
                "checkpoint_created",
                checkpoint_id=checkpoint_id,
                tool_calls=state.get("tool_calls", 0),
            )

            return self.context_manager.update_state(state, checkpoints=checkpoints)

        # Build graph
        workflow = StateGraph(AgentState)

        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", tool_node)
        workflow.add_node("compress", compress_node)
        workflow.add_node("checkpoint", checkpoint_node)

        workflow.set_entry_point("agent")

        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "compress": "compress",
                "checkpoint": "checkpoint",
                "end": END,
            },
        )

        workflow.add_edge("tools", "agent")
        workflow.add_edge("compress", "agent")
        workflow.add_edge("checkpoint", "agent")

        self._workflow = workflow

    async def _ensure_graph(self) -> None:
        """Ensure graph is compiled with async checkpointer."""
        if self._graph is None:
            context_store = get_context_store()
            checkpointer = await context_store._get_async_checkpointer()
            self._graph = self._workflow.compile(checkpointer=checkpointer)

    @property
    def graph(self):
        """Get the compiled graph. Must call _ensure_graph() first in async context."""
        if self._graph is None:
            raise RuntimeError("Call await agent._ensure_graph() first")
        return self._graph

    async def run(
        self,
        objective: str,
        thread_id: str | None = None,
    ) -> AgentState:
        """
        Run the agent on a research objective.

        Args:
            objective: The research objective
            thread_id: Optional thread ID for persistence

        Returns:
            Final agent state with findings
        """
        import uuid

        # Ensure graph is compiled with async checkpointer
        await self._ensure_graph()

        with tracer.start_as_current_span("archon.run") as span:
            span.set_attribute("objective", objective[:100])

            thread_id = thread_id or str(uuid.uuid4())

            self.logger.info(
                "agent_starting",
                objective=objective[:100],
                thread_id=thread_id,
            )

            metrics.agent_active.labels(agent_type="main").inc()

            try:
                # Create plan
                plan = await self.planner.create_plan(objective)

                # Initialize state
                initial_state = self.context_manager.create_initial_state(objective)

                # Run the graph
                config = {"configurable": {"thread_id": thread_id}}

                final_state = await self.graph.ainvoke(initial_state, config)

                self.logger.info(
                    "agent_complete",
                    thread_id=thread_id,
                    tool_calls=final_state.get("tool_calls", 0),
                    findings=len(final_state.get("findings", [])),
                )

                return final_state

            finally:
                metrics.agent_active.labels(agent_type="main").dec()

    async def resume(
        self,
        thread_id: str,
        additional_input: str | None = None,
    ) -> AgentState:
        """Resume from a previous thread."""
        await self._ensure_graph()
        config = {"configurable": {"thread_id": thread_id}}

        state = await self._graph.aget_state(config)

        if additional_input:
            messages = list(state.values.get("messages", []))
            messages.append(HumanMessage(content=additional_input))
            state = self.context_manager.update_state(
                state.values,
                messages=messages,
                should_continue=True,
            )

        return await self._graph.ainvoke(state, config)

    def describe(self) -> str:
        """Get a description of the agent's capabilities."""
        return f"""Archon Research Agent

Tools: {len(self.registry)} across {len(self.registry.get_namespaces())} namespaces
  - web: {len(self.registry.get_by_namespace('web'))} tools
  - document: {len(self.registry.get_by_namespace('document'))} tools
  - knowledge: {len(self.registry.get_by_namespace('knowledge'))} tools
  - synthesis: {len(self.registry.get_by_namespace('synthesis'))} tools
  - context: {len(self.registry.get_by_namespace('context'))} tools
  - subagent: {len(self.registry.get_by_namespace('subagent'))} tools

Features:
  - Long-horizon execution with checkpointing
  - Subagent orchestration for parallel work
  - Explicit context management
  - Knowledge graph persistence"""


def create_agent() -> ArchonAgent:
    """Create and return the Archon agent."""
    return ArchonAgent()
