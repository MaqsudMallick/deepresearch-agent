"""Research quality metrics."""

from pydantic import BaseModel, Field


class ResearchMetrics(BaseModel):
    """Metrics for evaluating research quality."""

    # Coverage metrics
    source_count: int = Field(description="Number of unique sources used")
    topic_breadth: float = Field(
        ge=0.0, le=1.0, description="Breadth of topic coverage"
    )
    topic_depth: float = Field(
        ge=0.0, le=1.0, description="Depth of analysis"
    )

    # Quality metrics
    source_diversity: float = Field(
        ge=0.0, le=1.0, description="Diversity of source types"
    )
    citation_density: float = Field(
        ge=0.0, description="Citations per 100 words"
    )
    claim_verification_rate: float = Field(
        ge=0.0, le=1.0, description="Rate of verified claims"
    )

    # Efficiency metrics
    tool_calls_per_finding: float = Field(
        ge=0.0, description="Efficiency of tool usage"
    )
    context_utilization: float = Field(
        ge=0.0, le=1.0, description="How well context was used"
    )

    # Coherence metrics
    plan_adherence: float = Field(
        ge=0.0, le=1.0, description="Adherence to research plan"
    )
    logical_flow: float = Field(
        ge=0.0, le=1.0, description="Logical flow of findings"
    )

    @property
    def overall_score(self) -> float:
        """Calculate overall quality score."""
        weights = {
            "topic_breadth": 0.15,
            "topic_depth": 0.15,
            "source_diversity": 0.1,
            "claim_verification_rate": 0.2,
            "context_utilization": 0.1,
            "plan_adherence": 0.15,
            "logical_flow": 0.15,
        }

        score = 0.0
        for metric, weight in weights.items():
            value = getattr(self, metric, 0.0)
            score += value * weight

        return score


def calculate_metrics(
    findings: list,
    sources: list,
    tool_calls: int,
    verified_claims: int,
    total_claims: int,
    plan_tasks_completed: int,
    plan_tasks_total: int,
) -> ResearchMetrics:
    """Calculate research metrics from agent results."""

    # Source diversity based on types
    source_types = set()
    for source in sources:
        if "arxiv" in str(source).lower():
            source_types.add("academic")
        elif "news" in str(source).lower():
            source_types.add("news")
        elif "gov" in str(source).lower():
            source_types.add("government")
        else:
            source_types.add("web")

    source_diversity = len(source_types) / 4  # Max 4 types

    # Tool efficiency
    tool_efficiency = (
        len(findings) / max(tool_calls, 1) if tool_calls > 0 else 0.0
    )

    # Verification rate
    verification_rate = (
        verified_claims / max(total_claims, 1) if total_claims > 0 else 1.0
    )

    # Plan adherence
    plan_adherence = (
        plan_tasks_completed / max(plan_tasks_total, 1)
        if plan_tasks_total > 0
        else 1.0
    )

    return ResearchMetrics(
        source_count=len(sources),
        topic_breadth=min(1.0, len(findings) / 10),  # 10 findings = full breadth
        topic_depth=min(1.0, sum(len(str(f)) for f in findings) / 5000),
        source_diversity=source_diversity,
        citation_density=len(sources) / max(len(findings), 1),
        claim_verification_rate=verification_rate,
        tool_calls_per_finding=tool_efficiency,
        context_utilization=0.8,  # Would need more data to calculate
        plan_adherence=plan_adherence,
        logical_flow=0.8,  # Would need semantic analysis
    )
