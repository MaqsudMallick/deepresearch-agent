"""Base classes for tools with typed I/O contracts."""

from abc import ABC, abstractmethod
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Generic, TypeVar, get_type_hints
import inspect

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ..infrastructure.observability import get_logger, get_tracer, metrics, ObservabilityMiddleware
from ..infrastructure.errors import ToolError
from ..infrastructure.retry import with_retry, RetryConfig
from ..infrastructure.rate_limit import get_rate_limiter

logger = get_logger("tools")
tracer = get_tracer()


# Type variables for generic tool I/O
InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class ToolInput(BaseModel):
    """Base class for tool inputs."""

    class Config:
        extra = "forbid"


class ToolOutput(BaseModel):
    """Base class for tool outputs."""

    class Config:
        extra = "allow"


class ToolResult(BaseModel, Generic[OutputT]):
    """Wrapper for tool execution results."""

    success: bool = Field(description="Whether the tool executed successfully")
    data: OutputT | None = Field(default=None, description="Tool output data")
    error: str | None = Field(default=None, description="Error message if failed")
    error_type: str | None = Field(default=None, description="Error type if failed")
    execution_time_ms: float = Field(description="Execution time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, data: OutputT, execution_time_ms: float, **metadata: Any) -> "ToolResult[OutputT]":
        """Create a successful result."""
        return cls(
            success=True,
            data=data,
            execution_time_ms=execution_time_ms,
            metadata=metadata,
        )

    @classmethod
    def fail(
        cls,
        error: str,
        error_type: str,
        execution_time_ms: float,
        **metadata: Any,
    ) -> "ToolResult[OutputT]":
        """Create a failed result."""
        return cls(
            success=False,
            error=error,
            error_type=error_type,
            execution_time_ms=execution_time_ms,
            metadata=metadata,
        )


class Tool(ABC, Generic[InputT, OutputT]):
    """
    Base class for all Archon tools.

    Tools have:
    - Namespace (e.g., "web", "document")
    - Name (e.g., "search", "parse_pdf")
    - Typed input/output via Pydantic models
    - Automatic observability (logging, tracing, metrics)
    - Optional retry and rate limiting
    """

    # Override in subclasses
    namespace: str = "default"
    name: str = "tool"
    description: str = "A tool"
    input_type: type[InputT]
    output_type: type[OutputT]

    # Configuration
    retry_config: RetryConfig | None = None
    rate_limit_endpoint: str | None = None

    def __init__(self) -> None:
        self.logger = get_logger(f"tool.{self.full_name}")
        self._middleware = ObservabilityMiddleware()
        self._rate_limiter = get_rate_limiter()

    @property
    def full_name(self) -> str:
        """Full namespaced tool name (with dot separator)."""
        return f"{self.namespace}.{self.name}"

    @property
    def api_name(self) -> str:
        """API-compatible tool name (underscore separator for OpenAI)."""
        return f"{self.namespace}_{self.name}"

    @abstractmethod
    async def _execute(self, input_data: InputT) -> OutputT:
        """
        Execute the tool logic.

        Override this method in subclasses.
        """
        pass

    async def execute(self, input_data: InputT) -> ToolResult[OutputT]:
        """Execute the tool with observability and error handling."""
        import time

        start_time = time.monotonic()

        try:
            # Rate limiting
            if self.rate_limit_endpoint:
                await self._rate_limiter.acquire(self.rate_limit_endpoint)

            # Execute with tracing
            with tracer.start_as_current_span(f"tool.{self.full_name}") as span:
                span.set_attribute("tool.namespace", self.namespace)
                span.set_attribute("tool.name", self.name)

                output = await self._execute(input_data)
                execution_time = (time.monotonic() - start_time) * 1000

                metrics.record_tool_call(
                    self.name, self.namespace, "success", execution_time / 1000
                )

                self.logger.info(
                    "tool_success",
                    tool=self.full_name,
                    execution_time_ms=round(execution_time, 2),
                )

                return ToolResult.ok(output, execution_time)

        except ToolError as e:
            execution_time = (time.monotonic() - start_time) * 1000
            metrics.record_tool_error(self.name, self.namespace, type(e).__name__)

            self.logger.error(
                "tool_error",
                error_type=type(e).__name__,
                error=str(e),
            )

            return ToolResult.fail(
                error=str(e),
                error_type=type(e).__name__,
                execution_time_ms=execution_time,
            )

        except Exception as e:
            execution_time = (time.monotonic() - start_time) * 1000
            metrics.record_tool_error(self.name, self.namespace, type(e).__name__)

            self.logger.exception(
                "tool_unexpected_error",
                error_type=type(e).__name__,
            )

            return ToolResult.fail(
                error=str(e),
                error_type=type(e).__name__,
                execution_time_ms=execution_time,
            )

    async def __call__(self, **kwargs: Any) -> ToolResult[OutputT]:
        """Allow calling tool directly with keyword arguments."""
        input_data = self.input_type(**kwargs)
        return await self.execute(input_data)

    def to_langchain_tool(self) -> BaseTool:
        """Convert to a LangChain tool for use with agents."""

        async def _run(**kwargs: Any) -> dict[str, Any]:
            try:
                result = await self(**kwargs)
                if result.success:
                    return result.data.model_dump() if result.data else {}
                else:
                    return {"error": result.error, "error_type": result.error_type}
            except Exception as e:
                return {"error": str(e), "error_type": type(e).__name__}

        return StructuredTool.from_function(
            func=_run,
            name=self.api_name,
            description=self.description,
            args_schema=self.input_type,
            coroutine=_run,
        )

    def to_schema(self) -> dict[str, Any]:
        """Generate JSON schema for the tool."""
        return {
            "name": self.api_name,
            "namespace": self.namespace,
            "description": self.description,
            "input_schema": self.input_type.model_json_schema(),
            "output_schema": self.output_type.model_json_schema(),
        }

    def can_accept_input(self, output_type: type[BaseModel]) -> bool:
        """Check if this tool can consume the given output type."""
        # Check if any input field can accept the output type
        for field_name, field_info in self.input_type.model_fields.items():
            field_type = field_info.annotation
            if field_type and _is_compatible_type(field_type, output_type):
                return True
        return False


def _is_compatible_type(target: type, source: type) -> bool:
    """Check if source type is compatible with target type."""
    try:
        if target == source:
            return True
        if hasattr(target, "__origin__"):  # Generic type
            # Handle List, Optional, etc.
            origin = target.__origin__
            if origin is list:
                args = target.__args__
                if args and _is_compatible_type(args[0], source):
                    return True
        if isinstance(source, type) and isinstance(target, type):
            return issubclass(source, target)
    except (TypeError, AttributeError):
        pass
    return False


def tool(
    namespace: str,
    name: str,
    description: str,
    retry_config: RetryConfig | None = None,
    rate_limit_endpoint: str | None = None,
) -> Callable[[Callable[..., Any]], type[Tool]]:
    """
    Decorator to create a Tool class from an async function.

    Usage:
        @tool(namespace="web", name="search", description="Search the web")
        async def search(query: str, max_results: int = 10) -> SearchResults:
            ...
    """

    def decorator(func: Callable[..., Any]) -> type[Tool]:
        # Get type hints from the function
        hints = get_type_hints(func)
        sig = inspect.signature(func)

        # Build input model from function parameters
        input_fields: dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            param_type = hints.get(param_name, Any)
            if param.default is inspect.Parameter.empty:
                input_fields[param_name] = (param_type, ...)
            else:
                input_fields[param_name] = (param_type, param.default)

        # Create input model
        InputModel = type(
            f"{name.title().replace('_', '')}Input",
            (ToolInput,),
            {"__annotations__": {k: v[0] for k, v in input_fields.items()}},
        )
        for field_name, (field_type, default) in input_fields.items():
            if default is not ...:
                setattr(InputModel, field_name, default)

        # Get output type
        return_type = hints.get("return", ToolOutput)
        if not isinstance(return_type, type) or not issubclass(return_type, BaseModel):
            # Wrap primitive return types
            OutputModel = type(
                f"{name.title().replace('_', '')}Output",
                (ToolOutput,),
                {"__annotations__": {"result": return_type}, "result": None},
            )
        else:
            OutputModel = return_type

        # Create tool class
        class DecoratedTool(Tool[InputModel, OutputModel]):  # type: ignore
            pass

        DecoratedTool.namespace = namespace
        DecoratedTool.name = name
        DecoratedTool.description = description
        DecoratedTool.input_type = InputModel
        DecoratedTool.output_type = OutputModel
        DecoratedTool.retry_config = retry_config
        DecoratedTool.rate_limit_endpoint = rate_limit_endpoint

        # Store the original function
        DecoratedTool._func = staticmethod(func)

        async def _execute(self: DecoratedTool, input_data: InputModel) -> OutputModel:  # type: ignore
            kwargs = input_data.model_dump()
            result = await func(**kwargs)
            if isinstance(result, BaseModel):
                return result
            return OutputModel(result=result)

        DecoratedTool._execute = _execute

        return DecoratedTool

    return decorator
