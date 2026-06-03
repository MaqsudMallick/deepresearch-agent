"""Typed error hierarchy for Archon agent."""

from typing import Any


class ArchonError(Exception):
    """Base error for all Archon errors."""

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = context or {}

    def __str__(self) -> str:
        if self.context:
            ctx = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{self.message} ({ctx})"
        return self.message


class ToolError(ArchonError):
    """Error during tool execution."""

    def __init__(
        self,
        message: str,
        tool_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if tool_name:
            ctx["tool"] = tool_name
        super().__init__(message, ctx)
        self.tool_name = tool_name


class RetryableToolError(ToolError):
    """Tool error that can be retried."""

    pass


class RateLimitError(RetryableToolError):
    """Rate limit exceeded."""

    def __init__(
        self,
        endpoint: str,
        retry_after: float | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["endpoint"] = endpoint
        if retry_after:
            ctx["retry_after"] = retry_after
        super().__init__(f"Rate limit exceeded for {endpoint}", context=ctx)
        self.endpoint = endpoint
        self.retry_after = retry_after


class SourceNotFoundError(ToolError):
    """Requested source not available."""

    def __init__(
        self,
        source: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["source"] = source
        super().__init__(f"Source not found: {source}", context=ctx)
        self.source = source


class ParseError(ToolError):
    """Failed to parse document."""

    def __init__(
        self,
        document: str,
        reason: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["document"] = document
        if reason:
            ctx["reason"] = reason
        msg = f"Failed to parse document: {document}"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg, context=ctx)
        self.document = document
        self.reason = reason


class NetworkError(RetryableToolError):
    """Network-related error."""

    def __init__(
        self,
        url: str,
        status_code: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["url"] = url
        if status_code:
            ctx["status_code"] = status_code
        super().__init__(f"Network error for {url}", context=ctx)
        self.url = url
        self.status_code = status_code


class SubagentError(ArchonError):
    """Error in subagent execution."""

    def __init__(
        self,
        message: str,
        subagent_type: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if subagent_type:
            ctx["subagent_type"] = subagent_type
        super().__init__(message, ctx)
        self.subagent_type = subagent_type


class SubagentTimeoutError(SubagentError):
    """Subagent exceeded time limit."""

    def __init__(
        self,
        subagent_type: str,
        timeout: float,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["timeout"] = timeout
        super().__init__(
            f"Subagent {subagent_type} exceeded timeout of {timeout}s",
            subagent_type=subagent_type,
            context=ctx,
        )
        self.timeout = timeout


class ContextError(ArchonError):
    """Error in context management."""

    pass


class CheckpointNotFoundError(ContextError):
    """Requested checkpoint doesn't exist."""

    def __init__(
        self,
        checkpoint_id: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["checkpoint_id"] = checkpoint_id
        super().__init__(f"Checkpoint not found: {checkpoint_id}", ctx)
        self.checkpoint_id = checkpoint_id


class ValidationError(ArchonError):
    """Input validation failed."""

    def __init__(
        self,
        field: str,
        value: Any,
        reason: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        ctx["field"] = field
        ctx["value"] = str(value)[:100]
        ctx["reason"] = reason
        super().__init__(f"Validation failed for {field}: {reason}", ctx)
        self.field = field
        self.value = value
        self.reason = reason


class ConfigurationError(ArchonError):
    """Configuration error."""

    pass


class StorageError(ArchonError):
    """Storage operation failed."""

    pass


class KnowledgeBaseError(StorageError):
    """Knowledge base operation failed."""

    pass


class VectorStoreError(StorageError):
    """Vector store operation failed."""

    pass
