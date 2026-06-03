"""Subagent orchestration tools."""

import asyncio
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.observability import get_logger, metrics
from ...infrastructure.errors import SubagentError, SubagentTimeoutError
from ...infrastructure.config import get_settings

logger = get_logger("subagent.orchestration")


class SubagentHandle(ToolOutput):
    """Handle for a spawned subagent."""

    id: str = Field(description="Subagent ID")
    subagent_type: str = Field(description="Type of subagent")
    task: str = Field(description="Task description")
    status: Literal["running", "completed", "failed", "timeout"] = Field(
        description="Current status"
    )
    spawned_at: datetime = Field(description="Spawn timestamp")


class Finding(BaseModel):
    """A finding from subagent research."""

    content: str = Field(description="Finding content")
    source: str | None = Field(default=None, description="Source URL or ID")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")


class SubagentResult(ToolOutput):
    """Result from a subagent."""

    id: str = Field(description="Subagent ID")
    subagent_type: str = Field(description="Subagent type")
    status: Literal["completed", "failed", "timeout"] = Field(description="Final status")
    findings: list[Finding] = Field(default_factory=list, description="Findings")
    summary: str = Field(description="Result summary")
    tool_calls: int = Field(description="Number of tool calls made")
    duration_seconds: float = Field(description="Execution duration")
    error: str | None = Field(default=None, description="Error message if failed")


class SubagentResults(ToolOutput):
    """Results from multiple subagents."""

    results: list[SubagentResult] = Field(description="Individual results")
    total_findings: int = Field(description="Total findings across all subagents")
    all_completed: bool = Field(description="Whether all subagents completed")


# Global subagent tracking
_pending_subagents: dict[str, asyncio.Task] = {}
_completed_results: dict[str, SubagentResult] = {}


class SpawnResearcherInput(ToolInput):
    """Input for spawning a researcher subagent."""

    topic: str = Field(description="Research topic")
    focus: str = Field(description="Specific focus area")
    max_sources: int = Field(default=5, description="Maximum sources to find")
    timeout_seconds: float = Field(default=300, description="Timeout in seconds")


class SpawnResearcherTool(Tool[SpawnResearcherInput, SubagentHandle]):
    """Spawn a research subagent."""

    namespace = "subagent"
    name = "spawn_researcher"
    description = (
        "Spawn an isolated research subagent to explore a specific topic. "
        "The subagent will search, fetch, and analyze sources, then return findings. "
        "Use when you need to explore a subtopic without cluttering main context."
    )
    input_type = SpawnResearcherInput
    output_type = SubagentHandle

    async def _execute(self, input_data: SpawnResearcherInput) -> SubagentHandle:
        subagent_id = str(uuid.uuid4())[:8]

        metrics.subagent_spawns_total.labels(subagent_type="researcher").inc()
        metrics.subagent_concurrent.inc()

        # Create and schedule subagent task
        task = asyncio.create_task(
            self._run_researcher(subagent_id, input_data)
        )
        _pending_subagents[subagent_id] = task

        logger.info(
            "subagent_spawned",
            subagent_id=subagent_id,
            type="researcher",
            topic=input_data.topic[:50],
        )

        return SubagentHandle(
            id=subagent_id,
            subagent_type="researcher",
            task=f"Research: {input_data.topic} - {input_data.focus}",
            status="running",
            spawned_at=datetime.utcnow(),
        )

    async def _run_researcher(
        self,
        subagent_id: str,
        input_data: SpawnResearcherInput,
    ) -> None:
        """Run the researcher subagent in isolated context."""
        import time
        start_time = time.monotonic()

        try:
            from ...subagents.researcher import ResearcherSubagent

            subagent = ResearcherSubagent(
                topic=input_data.topic,
                focus=input_data.focus,
                max_sources=input_data.max_sources,
            )

            result = await asyncio.wait_for(
                subagent.run(),
                timeout=input_data.timeout_seconds,
            )

            duration = time.monotonic() - start_time

            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="researcher",
                status="completed",
                findings=result.findings,
                summary=result.summary,
                tool_calls=result.tool_calls,
                duration_seconds=duration,
            )

            metrics.subagent_duration_seconds.labels(
                subagent_type="researcher"
            ).observe(duration)

        except asyncio.TimeoutError:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="researcher",
                status="timeout",
                findings=[],
                summary="Subagent timed out",
                tool_calls=0,
                duration_seconds=input_data.timeout_seconds,
                error=f"Timeout after {input_data.timeout_seconds}s",
            )

        except Exception as e:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="researcher",
                status="failed",
                findings=[],
                summary=f"Subagent failed: {str(e)}",
                tool_calls=0,
                duration_seconds=time.monotonic() - start_time,
                error=str(e),
            )

        finally:
            metrics.subagent_concurrent.dec()
            if subagent_id in _pending_subagents:
                del _pending_subagents[subagent_id]


class SpawnAnalystInput(ToolInput):
    """Input for spawning an analyst subagent."""

    content: str = Field(description="Content to analyze")
    analysis_type: str = Field(description="Type of analysis (e.g., 'claims', 'structure')")
    timeout_seconds: float = Field(default=180, description="Timeout")


class SpawnAnalystTool(Tool[SpawnAnalystInput, SubagentHandle]):
    """Spawn an analysis subagent."""

    namespace = "subagent"
    name = "spawn_analyst"
    description = (
        "Spawn an isolated analyst subagent to analyze content. "
        "Use for deep analysis without cluttering main context."
    )
    input_type = SpawnAnalystInput
    output_type = SubagentHandle

    async def _execute(self, input_data: SpawnAnalystInput) -> SubagentHandle:
        subagent_id = str(uuid.uuid4())[:8]

        metrics.subagent_spawns_total.labels(subagent_type="analyst").inc()
        metrics.subagent_concurrent.inc()

        task = asyncio.create_task(
            self._run_analyst(subagent_id, input_data)
        )
        _pending_subagents[subagent_id] = task

        return SubagentHandle(
            id=subagent_id,
            subagent_type="analyst",
            task=f"Analyze: {input_data.analysis_type}",
            status="running",
            spawned_at=datetime.utcnow(),
        )

    async def _run_analyst(
        self,
        subagent_id: str,
        input_data: SpawnAnalystInput,
    ) -> None:
        import time
        start_time = time.monotonic()

        try:
            from ...subagents.analyst import AnalystSubagent

            subagent = AnalystSubagent(
                content=input_data.content,
                analysis_type=input_data.analysis_type,
            )

            result = await asyncio.wait_for(
                subagent.run(),
                timeout=input_data.timeout_seconds,
            )

            duration = time.monotonic() - start_time

            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="analyst",
                status="completed",
                findings=result.findings,
                summary=result.summary,
                tool_calls=result.tool_calls,
                duration_seconds=duration,
            )

        except asyncio.TimeoutError:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="analyst",
                status="timeout",
                findings=[],
                summary="Analysis timed out",
                tool_calls=0,
                duration_seconds=input_data.timeout_seconds,
                error="Timeout",
            )

        except Exception as e:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="analyst",
                status="failed",
                findings=[],
                summary=f"Analysis failed: {str(e)}",
                tool_calls=0,
                duration_seconds=time.monotonic() - start_time,
                error=str(e),
            )

        finally:
            metrics.subagent_concurrent.dec()
            if subagent_id in _pending_subagents:
                del _pending_subagents[subagent_id]


class SpawnFactCheckerInput(ToolInput):
    """Input for spawning a fact-checker subagent."""

    claims: list[str] = Field(description="Claims to fact-check")
    timeout_seconds: float = Field(default=240, description="Timeout")


class SpawnFactCheckerTool(Tool[SpawnFactCheckerInput, SubagentHandle]):
    """Spawn a fact-checking subagent."""

    namespace = "subagent"
    name = "spawn_fact_checker"
    description = (
        "Spawn an isolated fact-checker subagent to verify claims. "
        "Use to validate claims before including in final output."
    )
    input_type = SpawnFactCheckerInput
    output_type = SubagentHandle

    async def _execute(self, input_data: SpawnFactCheckerInput) -> SubagentHandle:
        subagent_id = str(uuid.uuid4())[:8]

        metrics.subagent_spawns_total.labels(subagent_type="fact_checker").inc()
        metrics.subagent_concurrent.inc()

        task = asyncio.create_task(
            self._run_fact_checker(subagent_id, input_data)
        )
        _pending_subagents[subagent_id] = task

        return SubagentHandle(
            id=subagent_id,
            subagent_type="fact_checker",
            task=f"Verify {len(input_data.claims)} claims",
            status="running",
            spawned_at=datetime.utcnow(),
        )

    async def _run_fact_checker(
        self,
        subagent_id: str,
        input_data: SpawnFactCheckerInput,
    ) -> None:
        import time
        start_time = time.monotonic()

        try:
            from ...subagents.fact_checker import FactCheckerSubagent

            subagent = FactCheckerSubagent(claims=input_data.claims)

            result = await asyncio.wait_for(
                subagent.run(),
                timeout=input_data.timeout_seconds,
            )

            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="fact_checker",
                status="completed",
                findings=result.findings,
                summary=result.summary,
                tool_calls=result.tool_calls,
                duration_seconds=time.monotonic() - start_time,
            )

        except asyncio.TimeoutError:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="fact_checker",
                status="timeout",
                findings=[],
                summary="Fact-checking timed out",
                tool_calls=0,
                duration_seconds=input_data.timeout_seconds,
                error="Timeout",
            )

        except Exception as e:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="fact_checker",
                status="failed",
                findings=[],
                summary=f"Fact-checking failed: {str(e)}",
                tool_calls=0,
                duration_seconds=time.monotonic() - start_time,
                error=str(e),
            )

        finally:
            metrics.subagent_concurrent.dec()
            if subagent_id in _pending_subagents:
                del _pending_subagents[subagent_id]


class SpawnSynthesizerInput(ToolInput):
    """Input for spawning a synthesizer subagent."""

    sources: list[str] = Field(description="Source contents to synthesize")
    output_type: str = Field(default="summary", description="Output type")
    timeout_seconds: float = Field(default=180, description="Timeout")


class SpawnSynthesizerTool(Tool[SpawnSynthesizerInput, SubagentHandle]):
    """Spawn a synthesis subagent."""

    namespace = "subagent"
    name = "spawn_synthesizer"
    description = (
        "Spawn an isolated synthesizer subagent to combine sources. "
        "Use to synthesize multiple sources into coherent output."
    )
    input_type = SpawnSynthesizerInput
    output_type = SubagentHandle

    async def _execute(self, input_data: SpawnSynthesizerInput) -> SubagentHandle:
        subagent_id = str(uuid.uuid4())[:8]

        metrics.subagent_spawns_total.labels(subagent_type="synthesizer").inc()
        metrics.subagent_concurrent.inc()

        task = asyncio.create_task(
            self._run_synthesizer(subagent_id, input_data)
        )
        _pending_subagents[subagent_id] = task

        return SubagentHandle(
            id=subagent_id,
            subagent_type="synthesizer",
            task=f"Synthesize {len(input_data.sources)} sources",
            status="running",
            spawned_at=datetime.utcnow(),
        )

    async def _run_synthesizer(
        self,
        subagent_id: str,
        input_data: SpawnSynthesizerInput,
    ) -> None:
        import time
        start_time = time.monotonic()

        try:
            from ...subagents.synthesizer import SynthesizerSubagent

            subagent = SynthesizerSubagent(
                sources=input_data.sources,
                output_type=input_data.output_type,
            )

            result = await asyncio.wait_for(
                subagent.run(),
                timeout=input_data.timeout_seconds,
            )

            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="synthesizer",
                status="completed",
                findings=result.findings,
                summary=result.summary,
                tool_calls=result.tool_calls,
                duration_seconds=time.monotonic() - start_time,
            )

        except asyncio.TimeoutError:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="synthesizer",
                status="timeout",
                findings=[],
                summary="Synthesis timed out",
                tool_calls=0,
                duration_seconds=input_data.timeout_seconds,
                error="Timeout",
            )

        except Exception as e:
            _completed_results[subagent_id] = SubagentResult(
                id=subagent_id,
                subagent_type="synthesizer",
                status="failed",
                findings=[],
                summary=f"Synthesis failed: {str(e)}",
                tool_calls=0,
                duration_seconds=time.monotonic() - start_time,
                error=str(e),
            )

        finally:
            metrics.subagent_concurrent.dec()
            if subagent_id in _pending_subagents:
                del _pending_subagents[subagent_id]


class AwaitResultInput(ToolInput):
    """Input for awaiting a subagent result."""

    subagent_id: str = Field(description="Subagent ID to wait for")
    timeout_seconds: float = Field(default=300, description="Additional timeout")


class AwaitResultTool(Tool[AwaitResultInput, SubagentResult]):
    """Wait for a subagent result."""

    namespace = "subagent"
    name = "await_result"
    description = (
        "Wait for a specific subagent to complete and get its result. "
        "Use when you need the result of a previously spawned subagent."
    )
    input_type = AwaitResultInput
    output_type = SubagentResult

    async def _execute(self, input_data: AwaitResultInput) -> SubagentResult:
        # Check if already completed
        if input_data.subagent_id in _completed_results:
            return _completed_results[input_data.subagent_id]

        # Wait for pending task
        if input_data.subagent_id in _pending_subagents:
            task = _pending_subagents[input_data.subagent_id]
            try:
                await asyncio.wait_for(task, timeout=input_data.timeout_seconds)
            except asyncio.TimeoutError:
                pass

            # Check results again
            if input_data.subagent_id in _completed_results:
                return _completed_results[input_data.subagent_id]

        # Not found
        raise SubagentError(
            f"Subagent {input_data.subagent_id} not found",
            subagent_type="unknown",
        )


class CollectAllInput(ToolInput):
    """Input for collecting all subagent results."""

    subagent_ids: list[str] = Field(description="Subagent IDs to collect")
    timeout_seconds: float = Field(default=300, description="Total timeout")


class CollectAllTool(Tool[CollectAllInput, SubagentResults]):
    """Collect results from multiple subagents."""

    namespace = "subagent"
    name = "collect_all"
    description = (
        "Wait for and collect results from multiple subagents. "
        "Use after spawning multiple subagents in parallel."
    )
    input_type = CollectAllInput
    output_type = SubagentResults

    async def _execute(self, input_data: CollectAllInput) -> SubagentResults:
        results = []

        # Wait for all pending tasks
        pending_tasks = [
            _pending_subagents[sid]
            for sid in input_data.subagent_ids
            if sid in _pending_subagents
        ]

        if pending_tasks:
            await asyncio.wait(
                pending_tasks,
                timeout=input_data.timeout_seconds,
                return_when=asyncio.ALL_COMPLETED,
            )

        # Collect results
        for sid in input_data.subagent_ids:
            if sid in _completed_results:
                results.append(_completed_results[sid])
            else:
                results.append(
                    SubagentResult(
                        id=sid,
                        subagent_type="unknown",
                        status="failed",
                        findings=[],
                        summary="Result not found",
                        tool_calls=0,
                        duration_seconds=0,
                        error="Subagent result not found",
                    )
                )

        total_findings = sum(len(r.findings) for r in results)
        all_completed = all(r.status == "completed" for r in results)

        return SubagentResults(
            results=results,
            total_findings=total_findings,
            all_completed=all_completed,
        )
