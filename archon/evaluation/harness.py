"""Evaluation harness for running benchmarks."""

import time
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ..core.agent import ArchonAgent, create_agent
from ..infrastructure.observability import get_logger

logger = get_logger("evaluation.harness")


class Benchmark(BaseModel):
    """A benchmark task for evaluation."""

    id: str = Field(description="Benchmark ID")
    name: str = Field(description="Benchmark name")
    query: str = Field(description="Research query/objective")
    expected_topics: list[str] = Field(
        default_factory=list, description="Topics that should be covered"
    )
    ground_truth_facts: list[str] = Field(
        default_factory=list, description="Known facts for validation"
    )
    max_tool_calls: int = Field(default=50, description="Maximum expected tool calls")
    timeout_seconds: float = Field(default=300, description="Timeout")


class EvaluationResult(BaseModel):
    """Result of evaluating a single benchmark."""

    benchmark_id: str
    benchmark_name: str
    status: str  # completed, timeout, error
    duration_seconds: float
    tool_calls: int
    findings_count: int
    plan_coherence_score: float = Field(
        ge=0.0, le=1.0, description="How well plan was followed"
    )
    topic_coverage_score: float = Field(
        ge=0.0, le=1.0, description="Coverage of expected topics"
    )
    factual_accuracy_score: float | None = Field(
        default=None, description="Accuracy vs ground truth"
    )
    context_efficiency_score: float = Field(
        ge=0.0, le=1.0, description="Context usage efficiency"
    )
    error: str | None = None


class EvaluationReport(BaseModel):
    """Overall evaluation report."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    total_benchmarks: int
    completed: int
    failed: int
    average_duration: float
    average_tool_calls: float
    average_plan_coherence: float
    average_topic_coverage: float
    average_context_efficiency: float
    results: list[EvaluationResult]


class EvaluationHarness:
    """
    Harness for evaluating agent performance on benchmarks.

    Measures:
    - Task completion
    - Plan coherence over long execution
    - Topic coverage
    - Factual accuracy
    - Context efficiency
    """

    def __init__(self, agent: ArchonAgent | None = None) -> None:
        self.agent = agent or create_agent()
        self.logger = get_logger("eval_harness")
        self.results: list[EvaluationResult] = []

    async def run_benchmark(self, benchmark: Benchmark) -> EvaluationResult:
        """Run a single benchmark."""
        self.logger.info(
            "benchmark_starting",
            benchmark_id=benchmark.id,
            name=benchmark.name,
        )

        start_time = time.monotonic()
        status = "completed"
        error = None

        try:
            import asyncio

            final_state = await asyncio.wait_for(
                self.agent.run(benchmark.query),
                timeout=benchmark.timeout_seconds,
            )

            duration = time.monotonic() - start_time
            tool_calls = final_state.get("tool_calls", 0)
            findings = final_state.get("findings", [])

            # Calculate metrics
            plan_coherence = self._calculate_plan_coherence(final_state)
            topic_coverage = self._calculate_topic_coverage(
                findings, benchmark.expected_topics
            )
            context_efficiency = self._calculate_context_efficiency(
                final_state, tool_calls
            )

            factual_accuracy = None
            if benchmark.ground_truth_facts:
                factual_accuracy = self._calculate_factual_accuracy(
                    findings, benchmark.ground_truth_facts
                )

        except asyncio.TimeoutError:
            duration = benchmark.timeout_seconds
            status = "timeout"
            tool_calls = 0
            findings = []
            plan_coherence = 0.0
            topic_coverage = 0.0
            context_efficiency = 0.0
            factual_accuracy = None
            error = "Benchmark timed out"

        except Exception as e:
            duration = time.monotonic() - start_time
            status = "error"
            tool_calls = 0
            findings = []
            plan_coherence = 0.0
            topic_coverage = 0.0
            context_efficiency = 0.0
            factual_accuracy = None
            error = str(e)

        result = EvaluationResult(
            benchmark_id=benchmark.id,
            benchmark_name=benchmark.name,
            status=status,
            duration_seconds=duration,
            tool_calls=tool_calls,
            findings_count=len(findings),
            plan_coherence_score=plan_coherence,
            topic_coverage_score=topic_coverage,
            factual_accuracy_score=factual_accuracy,
            context_efficiency_score=context_efficiency,
            error=error,
        )

        self.logger.info(
            "benchmark_complete",
            benchmark_id=benchmark.id,
            status=status,
            duration=round(duration, 2),
            tool_calls=tool_calls,
        )

        return result

    async def run_all(self, benchmarks: list[Benchmark]) -> EvaluationReport:
        """Run all benchmarks and generate report."""
        self.results = []

        for benchmark in benchmarks:
            result = await self.run_benchmark(benchmark)
            self.results.append(result)

        return self._generate_report()

    def _calculate_plan_coherence(self, state: dict) -> float:
        """
        Calculate how well the agent followed its plan.

        Based on:
        - Task completion rate
        - Logical progression through phases
        - Minimal backtracking
        """
        tool_calls = state.get("tool_calls", 0)
        iterations = state.get("iteration", 1)

        if iterations == 0:
            return 0.0

        # Tool efficiency: more tools per iteration = more focused
        tool_efficiency = min(1.0, tool_calls / (iterations * 2))

        # Check for checkpoints (indicates planned progress)
        checkpoints = len(state.get("checkpoints", []))
        checkpoint_score = min(1.0, checkpoints / 3)  # 3 checkpoints is good

        return (tool_efficiency + checkpoint_score) / 2

    def _calculate_topic_coverage(
        self,
        findings: list,
        expected_topics: list[str],
    ) -> float:
        """Calculate coverage of expected topics."""
        if not expected_topics:
            return 1.0  # No topics to check

        if not findings:
            return 0.0

        # Combine all findings text
        findings_text = " ".join(
            f.content.lower() if hasattr(f, "content") else str(f).lower()
            for f in findings
        )

        covered = 0
        for topic in expected_topics:
            # Simple keyword matching
            if topic.lower() in findings_text:
                covered += 1

        return covered / len(expected_topics)

    def _calculate_factual_accuracy(
        self,
        findings: list,
        ground_truth: list[str],
    ) -> float:
        """Calculate accuracy against ground truth facts."""
        if not ground_truth:
            return 1.0

        if not findings:
            return 0.0

        findings_text = " ".join(
            f.content.lower() if hasattr(f, "content") else str(f).lower()
            for f in findings
        )

        matches = 0
        for fact in ground_truth:
            # Check if fact is represented in findings
            fact_words = fact.lower().split()
            if all(word in findings_text for word in fact_words[:3]):
                matches += 1

        return matches / len(ground_truth)

    def _calculate_context_efficiency(
        self,
        state: dict,
        tool_calls: int,
    ) -> float:
        """Calculate context usage efficiency."""
        # Check if compression was used appropriately
        messages = state.get("messages", [])
        message_count = len(messages)

        if message_count == 0:
            return 0.0

        # Fewer messages per tool call = more efficient (compressed well)
        messages_per_tool = message_count / max(tool_calls, 1)

        # Ideal is about 3 messages per tool call (input, output, continuation)
        if messages_per_tool <= 3:
            return 1.0
        elif messages_per_tool <= 5:
            return 0.8
        elif messages_per_tool <= 10:
            return 0.6
        else:
            return 0.4

    def _generate_report(self) -> EvaluationReport:
        """Generate evaluation report from results."""
        completed = [r for r in self.results if r.status == "completed"]
        failed = [r for r in self.results if r.status != "completed"]

        avg_duration = (
            sum(r.duration_seconds for r in completed) / len(completed)
            if completed
            else 0.0
        )
        avg_tool_calls = (
            sum(r.tool_calls for r in completed) / len(completed) if completed else 0.0
        )
        avg_coherence = (
            sum(r.plan_coherence_score for r in completed) / len(completed)
            if completed
            else 0.0
        )
        avg_coverage = (
            sum(r.topic_coverage_score for r in completed) / len(completed)
            if completed
            else 0.0
        )
        avg_efficiency = (
            sum(r.context_efficiency_score for r in completed) / len(completed)
            if completed
            else 0.0
        )

        return EvaluationReport(
            total_benchmarks=len(self.results),
            completed=len(completed),
            failed=len(failed),
            average_duration=avg_duration,
            average_tool_calls=avg_tool_calls,
            average_plan_coherence=avg_coherence,
            average_topic_coverage=avg_coverage,
            average_context_efficiency=avg_efficiency,
            results=self.results,
        )


# Pre-defined benchmarks
DEFAULT_BENCHMARKS = [
    Benchmark(
        id="simple_search",
        name="Simple Web Search",
        query="What are the main causes of climate change?",
        expected_topics=["greenhouse gases", "CO2", "fossil fuels", "deforestation"],
        max_tool_calls=15,
        timeout_seconds=120,
    ),
    Benchmark(
        id="multi_source",
        name="Multi-Source Research",
        query="Compare different approaches to renewable energy storage",
        expected_topics=["batteries", "hydrogen", "pumped hydro", "thermal storage"],
        max_tool_calls=30,
        timeout_seconds=240,
    ),
    Benchmark(
        id="academic_research",
        name="Academic Research",
        query="What are recent advances in transformer architectures for NLP?",
        expected_topics=["attention", "BERT", "GPT", "efficiency", "scaling"],
        max_tool_calls=40,
        timeout_seconds=300,
    ),
]
