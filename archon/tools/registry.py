"""Tool registry with model-driven selection."""

from collections import defaultdict
from functools import lru_cache
from typing import Any, Sequence

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from .base import Tool, ToolOutput
from ..infrastructure.observability import get_logger

logger = get_logger("registry")


class ToolRegistry:
    """
    Registry for all tools with namespace organization.

    Supports:
    - Registration by namespace
    - Model-driven tool selection (all schemas available to LLM)
    - Composability queries (find tools that can consume an output)
    - LangChain integration
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._by_namespace: dict[str, list[Tool]] = defaultdict(list)
        self._by_output_type: dict[type, list[Tool]] = defaultdict(list)
        self._langchain_tools: dict[str, BaseTool] = {}

    def register(self, tool: Tool | type[Tool]) -> None:
        """Register a tool or tool class."""
        if isinstance(tool, type):
            tool = tool()

        full_name = tool.full_name

        if full_name in self._tools:
            logger.warning("tool_already_registered", tool=full_name)
            return

        self._tools[full_name] = tool
        self._by_namespace[tool.namespace].append(tool)
        self._by_output_type[tool.output_type].append(tool)

        # Pre-create LangChain tool (uses api_name for OpenAI compatibility)
        self._langchain_tools[tool.api_name] = tool.to_langchain_tool()

        logger.debug(
            "tool_registered",
            tool=full_name,
            namespace=tool.namespace,
        )

    def register_many(self, tools: Sequence[Tool | type[Tool]]) -> None:
        """Register multiple tools."""
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        """Get a tool by full name."""
        return self._tools.get(name)

    def get_by_namespace(self, namespace: str) -> list[Tool]:
        """Get all tools in a namespace."""
        return self._by_namespace.get(namespace, [])

    def get_all(self) -> list[Tool]:
        """Get all registered tools."""
        return list(self._tools.values())

    def get_namespaces(self) -> list[str]:
        """Get all registered namespaces."""
        return list(self._by_namespace.keys())

    def get_schemas_for_model(self) -> list[dict[str, Any]]:
        """
        Get all tool schemas for LLM selection.

        This is the key method for model-driven tool selection.
        The LLM receives all schemas and chooses which tool to use.
        """
        return [tool.to_schema() for tool in self._tools.values()]

    def get_langchain_tools(self, tools: list[str] | None = None) -> list[BaseTool]:
        """
        Get LangChain tool instances.

        Args:
            tools: Optional list of tool names to include (can use dots or underscores).
                   If None, returns all tools.
        """
        if tools is None:
            return list(self._langchain_tools.values())

        result = []
        for name in tools:
            # Support both naming conventions: web.search or web_search
            api_name = name.replace(".", "_")
            if api_name in self._langchain_tools:
                result.append(self._langchain_tools[api_name])
        return result

    def get_langchain_tools_by_namespace(
        self,
        namespaces: list[str],
    ) -> list[BaseTool]:
        """Get LangChain tools from specified namespaces."""
        tools = []
        for namespace in namespaces:
            for tool in self._by_namespace.get(namespace, []):
                if tool.api_name in self._langchain_tools:
                    tools.append(self._langchain_tools[tool.api_name])
        return tools

    def get_composable_tools(self, output_type: type[BaseModel]) -> list[Tool]:
        """
        Find tools that can consume the given output type.

        This enables tool composition chains.
        """
        composable = []
        for tool in self._tools.values():
            if tool.can_accept_input(output_type):
                composable.append(tool)
        return composable

    def get_producers_of(self, output_type: type[ToolOutput]) -> list[Tool]:
        """Find tools that produce the given output type."""
        return self._by_output_type.get(output_type, [])

    def find_chain(
        self,
        input_type: type[BaseModel],
        target_output_type: type[BaseModel],
        max_depth: int = 3,
    ) -> list[list[Tool]] | None:
        """
        Find possible tool chains from input to output type.

        Returns list of possible chains (each chain is a list of tools).
        """
        chains: list[list[Tool]] = []

        def _search(current_type: type, chain: list[Tool], depth: int) -> None:
            if depth > max_depth:
                return

            if current_type == target_output_type:
                chains.append(chain.copy())
                return

            for tool in self.get_composable_tools(current_type):
                if tool not in chain:  # Avoid cycles
                    chain.append(tool)
                    _search(tool.output_type, chain, depth + 1)
                    chain.pop()

        # Find tools that can accept the input
        for tool in self._tools.values():
            if tool.can_accept_input(input_type):
                _search(tool.output_type, [tool], 1)

        return chains if chains else None

    def describe_namespace(self, namespace: str) -> str:
        """Get a human-readable description of a namespace's tools."""
        tools = self.get_by_namespace(namespace)
        if not tools:
            return f"No tools found in namespace '{namespace}'"

        lines = [f"Namespace '{namespace}' ({len(tools)} tools):"]
        for tool in tools:
            lines.append(f"  - {tool.name}: {tool.description}")

        return "\n".join(lines)

    def describe_all(self) -> str:
        """Get a human-readable description of all tools."""
        lines = [f"Tool Registry ({len(self._tools)} tools across {len(self._by_namespace)} namespaces):"]

        for namespace in sorted(self._by_namespace.keys()):
            tools = self._by_namespace[namespace]
            lines.append(f"\n{namespace}/ ({len(tools)} tools):")
            for tool in tools:
                lines.append(f"  {tool.name}: {tool.description}")

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


# Global registry instance
_global_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    """Get the global tool registry."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry


def register_tool(tool: Tool | type[Tool]) -> None:
    """Register a tool in the global registry."""
    get_registry().register(tool)


def register_tools(tools: Sequence[Tool | type[Tool]]) -> None:
    """Register multiple tools in the global registry."""
    get_registry().register_many(tools)
