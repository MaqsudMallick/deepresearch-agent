"""Observability infrastructure: logging, tracing, and metrics."""

import sys
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import Counter, Histogram, Gauge

# Context variable for request-scoped data
request_context: ContextVar[dict[str, Any]] = ContextVar("request_context", default={})


class Metrics:
    """Prometheus metrics for Archon agent."""

    def __init__(self) -> None:
        # Tool metrics
        self.tool_calls_total = Counter(
            "archon_tool_calls_total",
            "Total number of tool calls",
            ["tool", "namespace", "status"],
        )
        self.tool_latency_seconds = Histogram(
            "archon_tool_latency_seconds",
            "Tool execution latency",
            ["tool", "namespace"],
            buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
        )
        self.tool_errors_total = Counter(
            "archon_tool_errors_total",
            "Total number of tool errors",
            ["tool", "namespace", "error_type"],
        )

        # Agent metrics
        self.agent_iterations_total = Counter(
            "archon_agent_iterations_total",
            "Total agent loop iterations",
            ["agent_type"],
        )
        self.agent_active = Gauge(
            "archon_agent_active",
            "Currently active agents",
            ["agent_type"],
        )
        self.agent_task_duration_seconds = Histogram(
            "archon_agent_task_duration_seconds",
            "Agent task completion time",
            ["agent_type"],
            buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
        )

        # Subagent metrics
        self.subagent_spawns_total = Counter(
            "archon_subagent_spawns_total",
            "Total subagent spawns",
            ["subagent_type"],
        )
        self.subagent_duration_seconds = Histogram(
            "archon_subagent_duration_seconds",
            "Subagent execution duration",
            ["subagent_type"],
            buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
        )
        self.subagent_concurrent = Gauge(
            "archon_subagent_concurrent",
            "Currently running subagents",
        )

        # Context/memory metrics
        self.context_tokens = Gauge(
            "archon_context_tokens",
            "Current context window token usage",
        )
        self.checkpoints_total = Counter(
            "archon_checkpoints_total",
            "Total checkpoints created",
        )
        self.context_compressions_total = Counter(
            "archon_context_compressions_total",
            "Total context compression operations",
        )

        # Knowledge base metrics
        self.knowledge_facts_total = Gauge(
            "archon_knowledge_facts_total",
            "Total facts in knowledge base",
        )
        self.knowledge_entities_total = Gauge(
            "archon_knowledge_entities_total",
            "Total entities in knowledge graph",
        )
        self.vector_searches_total = Counter(
            "archon_vector_searches_total",
            "Total vector similarity searches",
        )

        # Rate limiting metrics
        self.rate_limit_hits_total = Counter(
            "archon_rate_limit_hits_total",
            "Rate limit hits",
            ["endpoint"],
        )
        self.rate_limit_wait_seconds = Histogram(
            "archon_rate_limit_wait_seconds",
            "Time spent waiting for rate limits",
            ["endpoint"],
            buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
        )

        # Retry metrics
        self.retries_total = Counter(
            "archon_retries_total",
            "Total retry attempts",
            ["operation", "attempt"],
        )

    def record_tool_call(
        self,
        tool: str,
        namespace: str,
        status: str,
        duration: float,
    ) -> None:
        """Record a tool call with status and duration."""
        self.tool_calls_total.labels(
            tool=tool, namespace=namespace, status=status
        ).inc()
        self.tool_latency_seconds.labels(tool=tool, namespace=namespace).observe(
            duration
        )

    def record_tool_error(
        self,
        tool: str,
        namespace: str,
        error_type: str,
    ) -> None:
        """Record a tool error."""
        self.tool_errors_total.labels(
            tool=tool, namespace=namespace, error_type=error_type
        ).inc()


# Global metrics instance
metrics = Metrics()


def configure_logging(log_level: str = "INFO", json_output: bool = False) -> None:
    """Configure structured logging."""
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if json_output:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(structlog, log_level.upper(), structlog.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a structured logger instance."""
    logger = structlog.get_logger(name) if name else structlog.get_logger()
    return logger


def configure_tracing(
    service_name: str = "archon",
    otlp_endpoint: str | None = None,
) -> None:
    """Configure OpenTelemetry tracing."""
    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": "0.1.0",
        }
    )

    provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)


@lru_cache
def get_tracer(name: str = "archon") -> trace.Tracer:
    """Get an OpenTelemetry tracer."""
    return trace.get_tracer(name)


class ObservabilityMiddleware:
    """Middleware for automatic observability on tool calls."""

    def __init__(self) -> None:
        self.logger = get_logger("middleware")
        self.tracer = get_tracer()

    async def wrap_tool_call(
        self,
        tool_name: str,
        namespace: str,
        func: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Wrap a tool call with logging, tracing, and metrics."""
        import time

        with self.tracer.start_as_current_span(f"tool.{namespace}.{tool_name}") as span:
            span.set_attribute("tool.name", tool_name)
            span.set_attribute("tool.namespace", namespace)

            self.logger.debug(
                "tool_call_start",
                tool=tool_name,
                namespace=namespace,
            )

            start_time = time.monotonic()
            try:
                result = await func(*args, **kwargs)
                duration = time.monotonic() - start_time

                metrics.record_tool_call(tool_name, namespace, "success", duration)
                span.set_attribute("tool.status", "success")
                span.set_attribute("tool.duration_ms", duration * 1000)

                self.logger.debug(
                    "tool_call_success",
                    tool=tool_name,
                    namespace=namespace,
                    duration_ms=round(duration * 1000, 2),
                )

                return result

            except Exception as e:
                duration = time.monotonic() - start_time
                error_type = type(e).__name__

                metrics.record_tool_call(tool_name, namespace, "error", duration)
                metrics.record_tool_error(tool_name, namespace, error_type)

                span.set_attribute("tool.status", "error")
                span.set_attribute("tool.error_type", error_type)
                span.record_exception(e)

                self.logger.error(
                    "tool_call_error",
                    tool=tool_name,
                    namespace=namespace,
                    error_type=error_type,
                    error=str(e),
                    duration_ms=round(duration * 1000, 2),
                )

                raise
