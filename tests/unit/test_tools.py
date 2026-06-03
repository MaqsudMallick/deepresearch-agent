"""Tests for tool system."""

import pytest
from pydantic import BaseModel, Field

from archon.tools.base import Tool, ToolInput, ToolOutput, ToolResult
from archon.tools.registry import ToolRegistry


class SimpleInput(ToolInput):
    """Test input."""

    query: str = Field(description="A query")
    limit: int = Field(default=10)


class SimpleOutput(ToolOutput):
    """Test output."""

    result: str = Field(description="Result")
    count: int = Field(description="Count")


class SimpleTool(Tool[SimpleInput, SimpleOutput]):
    """A simple test tool."""

    namespace = "test"
    name = "simple"
    description = "A simple test tool"
    input_type = SimpleInput
    output_type = SimpleOutput

    async def _execute(self, input_data: SimpleInput) -> SimpleOutput:
        return SimpleOutput(
            result=f"Processed: {input_data.query}",
            count=input_data.limit,
        )


class FailingTool(Tool[SimpleInput, SimpleOutput]):
    """A tool that fails."""

    namespace = "test"
    name = "failing"
    description = "A tool that always fails"
    input_type = SimpleInput
    output_type = SimpleOutput

    async def _execute(self, input_data: SimpleInput) -> SimpleOutput:
        raise ValueError("Always fails")


class TestToolBase:
    """Test Tool base class."""

    def test_tool_properties(self):
        tool = SimpleTool()
        assert tool.namespace == "test"
        assert tool.name == "simple"
        assert tool.full_name == "test.simple"
        assert "simple test tool" in tool.description.lower()

    @pytest.mark.asyncio
    async def test_tool_execute_success(self):
        tool = SimpleTool()
        result = await tool.execute(SimpleInput(query="test", limit=5))

        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.data is not None
        assert result.data.result == "Processed: test"
        assert result.data.count == 5
        assert result.execution_time_ms > 0

    @pytest.mark.asyncio
    async def test_tool_execute_failure(self):
        tool = FailingTool()
        result = await tool.execute(SimpleInput(query="test"))

        assert result.success is False
        assert result.error is not None
        assert "Always fails" in result.error
        assert result.error_type == "ValueError"

    @pytest.mark.asyncio
    async def test_tool_callable(self):
        tool = SimpleTool()
        result = await tool(query="direct call", limit=3)

        assert result.success is True
        assert result.data.count == 3

    def test_tool_schema(self):
        tool = SimpleTool()
        schema = tool.to_schema()

        assert schema["name"] == "test_simple"  # API name uses underscores
        assert schema["namespace"] == "test"
        assert "input_schema" in schema
        assert "output_schema" in schema

    def test_tool_langchain_conversion(self):
        tool = SimpleTool()
        lc_tool = tool.to_langchain_tool()

        assert lc_tool.name == "test_simple"  # API name uses underscores
        assert lc_tool.description == tool.description


class TestToolRegistry:
    """Test ToolRegistry."""

    def test_register_tool_instance(self):
        registry = ToolRegistry()
        tool = SimpleTool()
        registry.register(tool)

        assert "test.simple" in registry
        assert registry.get("test.simple") is tool

    def test_register_tool_class(self):
        registry = ToolRegistry()
        registry.register(SimpleTool)

        assert "test.simple" in registry
        assert isinstance(registry.get("test.simple"), SimpleTool)

    def test_register_many(self):
        registry = ToolRegistry()
        registry.register_many([SimpleTool, FailingTool])

        assert len(registry) == 2
        assert "test.simple" in registry
        assert "test.failing" in registry

    def test_get_by_namespace(self):
        registry = ToolRegistry()
        registry.register_many([SimpleTool, FailingTool])

        test_tools = registry.get_by_namespace("test")
        assert len(test_tools) == 2

        empty_tools = registry.get_by_namespace("nonexistent")
        assert len(empty_tools) == 0

    def test_get_namespaces(self):
        registry = ToolRegistry()
        registry.register(SimpleTool)

        namespaces = registry.get_namespaces()
        assert "test" in namespaces

    def test_get_schemas_for_model(self):
        registry = ToolRegistry()
        registry.register_many([SimpleTool, FailingTool])

        schemas = registry.get_schemas_for_model()
        assert len(schemas) == 2
        assert all("name" in s for s in schemas)
        assert all("input_schema" in s for s in schemas)

    def test_get_langchain_tools(self):
        registry = ToolRegistry()
        registry.register_many([SimpleTool, FailingTool])

        lc_tools = registry.get_langchain_tools()
        assert len(lc_tools) == 2

        # Filter by name
        filtered = registry.get_langchain_tools(["test.simple"])
        assert len(filtered) == 1

    def test_describe_namespace(self):
        registry = ToolRegistry()
        registry.register(SimpleTool)

        description = registry.describe_namespace("test")
        assert "test" in description.lower()
        assert "simple" in description.lower()

    def test_describe_all(self):
        registry = ToolRegistry()
        registry.register_many([SimpleTool, FailingTool])

        description = registry.describe_all()
        assert "2 tools" in description
        assert "1 namespaces" in description


class TestToolResult:
    """Test ToolResult class."""

    def test_result_ok(self):
        output = SimpleOutput(result="test", count=5)
        result = ToolResult.ok(output, execution_time_ms=100.0)

        assert result.success is True
        assert result.data == output
        assert result.error is None
        assert result.execution_time_ms == 100.0

    def test_result_fail(self):
        result = ToolResult.fail(
            error="Something went wrong",
            error_type="TestError",
            execution_time_ms=50.0,
        )

        assert result.success is False
        assert result.data is None
        assert result.error == "Something went wrong"
        assert result.error_type == "TestError"

    def test_result_with_metadata(self):
        output = SimpleOutput(result="test", count=5)
        result = ToolResult.ok(
            output,
            execution_time_ms=100.0,
            source="test",
            attempt=2,
        )

        assert result.metadata["source"] == "test"
        assert result.metadata["attempt"] == 2
