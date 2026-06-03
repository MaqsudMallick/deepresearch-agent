"""Integration tests for the Archon agent."""

import pytest

from archon.core.agent import create_agent
from archon.core.context import ContextManager, AgentState
from archon.core.planner import ResearchPlanner
from archon.tools.registry import get_registry


class TestAgentCreation:
    """Test agent initialization."""

    def test_create_agent(self):
        agent = create_agent()
        assert agent is not None
        assert agent.registry is not None
        assert len(agent.registry) > 50  # At least 50 tools

    def test_agent_tools_registered(self):
        agent = create_agent()
        namespaces = agent.registry.get_namespaces()

        assert "web" in namespaces
        assert "document" in namespaces
        assert "knowledge" in namespaces
        assert "synthesis" in namespaces
        assert "context" in namespaces
        assert "subagent" in namespaces

    def test_agent_describe(self):
        agent = create_agent()
        description = agent.describe()

        assert "Archon" in description
        assert "62" in description or "tools" in description.lower()


class TestContextManager:
    """Test context management."""

    def test_create_initial_state(self):
        cm = ContextManager()
        state = cm.create_initial_state("Test objective")

        assert state["objective"] == "Test objective"
        assert state["current_phase"] == "planning"
        assert state["should_continue"] is True
        assert state["tool_calls"] == 0

    def test_update_state(self):
        cm = ContextManager()
        state = cm.create_initial_state("Test")
        updated = cm.update_state(state, tool_calls=5, current_phase="gathering")

        assert updated["tool_calls"] == 5
        assert updated["current_phase"] == "gathering"
        assert updated["objective"] == "Test"  # Unchanged

    def test_add_finding(self):
        cm = ContextManager()
        state = cm.create_initial_state("Test")
        updated = cm.add_finding(state, "Important finding", source="test.com")

        findings = updated["findings"]
        assert len(findings) == 1
        assert findings[0].content == "Important finding"

    def test_should_checkpoint(self):
        cm = ContextManager()
        state = cm.create_initial_state("Test")

        # No checkpoint at 0
        assert cm.should_checkpoint(state) is False

        # Checkpoint at interval
        state = cm.update_state(state, tool_calls=5)  # Default interval is 5
        assert cm.should_checkpoint(state) is True


class TestPlanner:
    """Test research planner."""

    @pytest.mark.asyncio
    @pytest.mark.skip(reason="Requires API keys and external services")
    async def test_create_plan(self):
        planner = ResearchPlanner()
        plan = await planner.create_plan("Research climate change impacts")

        assert plan.objective == "Research climate change impacts"
        assert len(plan.tasks) > 0
        assert len(plan.phases) > 0

    def test_plan_completion(self):
        planner = ResearchPlanner()

        from archon.core.planner import ResearchPlan, Task

        plan = ResearchPlan(
            objective="Test",
            tasks=[
                Task(id="1", description="Task 1", status="completed"),
                Task(id="2", description="Task 2", status="pending"),
            ],
        )

        assert plan.completion_percentage == 50.0

    def test_plan_get_next_task(self):
        from archon.core.planner import ResearchPlan, Task

        plan = ResearchPlan(
            objective="Test",
            tasks=[
                Task(id="1", description="Task 1", status="completed"),
                Task(id="2", description="Task 2", status="pending"),
                Task(id="3", description="Task 3", status="pending", dependencies=["2"]),
            ],
        )

        next_task = plan.get_next_task()
        assert next_task is not None
        assert next_task.id == "2"  # Task 3 has dependency

    def test_plan_mark_complete(self):
        from archon.core.planner import ResearchPlan, Task

        plan = ResearchPlan(
            objective="Test",
            tasks=[Task(id="1", description="Task 1", status="pending")],
        )

        plan.mark_task_complete("1", result="Done!")
        assert plan.tasks[0].status == "completed"
        assert plan.tasks[0].result == "Done!"


class TestToolRegistry:
    """Test full tool registry."""

    def test_all_namespaces_populated(self):
        registry = get_registry()

        # Populate registry
        from archon.tools.web import get_web_tools
        from archon.tools.document import get_document_tools
        from archon.tools.knowledge import get_knowledge_tools
        from archon.tools.synthesis import get_synthesis_tools
        from archon.tools.context import get_context_tools
        from archon.tools.subagent import get_subagent_tools

        registry.register_many(get_web_tools())
        registry.register_many(get_document_tools())
        registry.register_many(get_knowledge_tools())
        registry.register_many(get_synthesis_tools())
        registry.register_many(get_context_tools())
        registry.register_many(get_subagent_tools())

        # Check counts
        assert len(registry.get_by_namespace("web")) == 12
        assert len(registry.get_by_namespace("document")) >= 10
        assert len(registry.get_by_namespace("knowledge")) == 12
        assert len(registry.get_by_namespace("synthesis")) >= 12
        assert len(registry.get_by_namespace("context")) == 6
        assert len(registry.get_by_namespace("subagent")) == 6

    def test_langchain_tool_conversion(self):
        registry = get_registry()

        from archon.tools.web import WebSearchTool

        registry.register(WebSearchTool)

        lc_tools = registry.get_langchain_tools(["web.search"])
        assert len(lc_tools) == 1
        assert lc_tools[0].name == "web_search"  # API name uses underscores


@pytest.mark.asyncio
class TestAgentRun:
    """Test agent execution (requires API keys)."""

    @pytest.mark.skip(reason="Requires API keys and external services")
    async def test_simple_research(self):
        agent = create_agent()
        result = await agent.run("What is Python?")

        assert result["tool_calls"] > 0
        assert result["iteration"] > 0

    @pytest.mark.skip(reason="Requires API keys and external services")
    async def test_long_horizon_execution(self):
        agent = create_agent()
        result = await agent.run("Compare Python and JavaScript for web development")

        # Should use multiple tool calls
        assert result["tool_calls"] >= 5
