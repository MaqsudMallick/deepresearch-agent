"""Context and state management tools."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.observability import get_logger, metrics

logger = get_logger("context.state")


class Task(BaseModel):
    """A task in the research plan."""

    id: str = Field(description="Task ID")
    description: str = Field(description="Task description")
    status: Literal["pending", "in_progress", "completed", "blocked"] = Field(
        description="Task status"
    )
    dependencies: list[str] = Field(default_factory=list, description="Dependent task IDs")
    result: str | None = Field(default=None, description="Task result summary")


class ResearchPlan(ToolOutput):
    """The current research plan."""

    objective: str = Field(description="Research objective")
    tasks: list[Task] = Field(description="Tasks in the plan")
    current_phase: str = Field(description="Current phase")
    key_findings: list[str] = Field(default_factory=list, description="Key findings so far")
    open_questions: list[str] = Field(default_factory=list, description="Unresolved questions")
    created_at: datetime = Field(description="Plan creation time")
    updated_at: datetime = Field(description="Last update time")


class CheckpointID(ToolOutput):
    """Result of checkpoint creation."""

    id: str = Field(description="Checkpoint ID")
    label: str = Field(description="Checkpoint label")
    created_at: datetime = Field(description="Creation timestamp")
    tool_call_count: int = Field(description="Tool calls at checkpoint")


class ContextState(ToolOutput):
    """Restored context state."""

    checkpoint_id: str = Field(description="Checkpoint ID restored from")
    plan: ResearchPlan = Field(description="Research plan at checkpoint")
    tool_history_length: int = Field(description="Number of tool calls in history")
    restored_at: datetime = Field(description="Restoration timestamp")


class ContextSummary(ToolOutput):
    """Summary of current context."""

    summary: str = Field(description="Concise summary of work done")
    key_findings: list[str] = Field(description="Key findings")
    current_focus: str = Field(description="Current focus area")
    tool_calls_made: int = Field(description="Total tool calls")
    tokens_used_estimate: int = Field(description="Estimated tokens used")


class ProgressReport(ToolOutput):
    """Progress on the research plan."""

    completed_tasks: int = Field(description="Completed tasks")
    total_tasks: int = Field(description="Total tasks")
    completion_percentage: float = Field(description="Completion percentage")
    current_task: Task | None = Field(description="Current task")
    blockers: list[str] = Field(default_factory=list, description="Current blockers")
    estimated_remaining: str | None = Field(default=None, description="Estimated time remaining")


# Global state storage (would be in context manager in production)
_current_plan: ResearchPlan | None = None
_checkpoints: dict[str, dict[str, Any]] = {}
_tool_call_count: int = 0


class GetPlanInput(ToolInput):
    """Input for getting the plan."""

    pass


class GetPlanTool(Tool[GetPlanInput, ResearchPlan]):
    """Get the current research plan."""

    namespace = "context"
    name = "get_plan"
    description = (
        "Get the current research plan with tasks and progress. "
        "Use to check what needs to be done."
    )
    input_type = GetPlanInput
    output_type = ResearchPlan

    async def _execute(self, input_data: GetPlanInput) -> ResearchPlan:
        global _current_plan

        if _current_plan is None:
            # Return empty plan
            _current_plan = ResearchPlan(
                objective="",
                tasks=[],
                current_phase="initialization",
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )

        return _current_plan


class UpdatePlanInput(ToolInput):
    """Input for updating the plan."""

    objective: str | None = Field(default=None, description="New objective")
    add_task: Task | None = Field(default=None, description="Task to add")
    complete_task_id: str | None = Field(default=None, description="Task ID to mark complete")
    task_result: str | None = Field(default=None, description="Result for completed task")
    add_finding: str | None = Field(default=None, description="Finding to add")
    add_question: str | None = Field(default=None, description="Question to add")
    current_phase: str | None = Field(default=None, description="Update current phase")


class UpdatePlanTool(Tool[UpdatePlanInput, ResearchPlan]):
    """Update the research plan."""

    namespace = "context"
    name = "update_plan"
    description = (
        "Update the research plan: add tasks, mark complete, record findings. "
        "Use to track progress and maintain plan coherence."
    )
    input_type = UpdatePlanInput
    output_type = ResearchPlan

    async def _execute(self, input_data: UpdatePlanInput) -> ResearchPlan:
        global _current_plan

        if _current_plan is None:
            _current_plan = ResearchPlan(
                objective=input_data.objective or "",
                tasks=[],
                current_phase="planning",
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )

        if input_data.objective:
            _current_plan.objective = input_data.objective

        if input_data.add_task:
            _current_plan.tasks.append(input_data.add_task)

        if input_data.complete_task_id:
            for task in _current_plan.tasks:
                if task.id == input_data.complete_task_id:
                    task.status = "completed"
                    if input_data.task_result:
                        task.result = input_data.task_result
                    break

        if input_data.add_finding:
            _current_plan.key_findings.append(input_data.add_finding)

        if input_data.add_question:
            _current_plan.open_questions.append(input_data.add_question)

        if input_data.current_phase:
            _current_plan.current_phase = input_data.current_phase

        _current_plan.updated_at = datetime.utcnow()

        logger.info("plan_updated", objective=_current_plan.objective[:50])

        return _current_plan


class CheckpointInput(ToolInput):
    """Input for checkpoint creation."""

    label: str = Field(description="Descriptive label for checkpoint")


class CheckpointTool(Tool[CheckpointInput, CheckpointID]):
    """Create a context checkpoint."""

    namespace = "context"
    name = "checkpoint"
    description = (
        "Save a checkpoint of the current context for recovery. "
        "Use at key milestones or before risky operations."
    )
    input_type = CheckpointInput
    output_type = CheckpointID

    async def _execute(self, input_data: CheckpointInput) -> CheckpointID:
        global _current_plan, _checkpoints, _tool_call_count

        checkpoint_id = str(uuid.uuid4())[:8]

        _checkpoints[checkpoint_id] = {
            "label": input_data.label,
            "plan": _current_plan.model_dump() if _current_plan else None,
            "tool_call_count": _tool_call_count,
            "created_at": datetime.utcnow(),
        }

        metrics.checkpoints_total.inc()

        logger.info(
            "checkpoint_created",
            checkpoint_id=checkpoint_id,
            label=input_data.label,
        )

        return CheckpointID(
            id=checkpoint_id,
            label=input_data.label,
            created_at=datetime.utcnow(),
            tool_call_count=_tool_call_count,
        )


class RestoreInput(ToolInput):
    """Input for checkpoint restoration."""

    checkpoint_id: str = Field(description="Checkpoint ID to restore")


class RestoreTool(Tool[RestoreInput, ContextState]):
    """Restore from a checkpoint."""

    namespace = "context"
    name = "restore"
    description = (
        "Restore context from a previous checkpoint. "
        "Use to recover from errors or try alternative approaches."
    )
    input_type = RestoreInput
    output_type = ContextState

    async def _execute(self, input_data: RestoreInput) -> ContextState:
        global _current_plan, _checkpoints

        if input_data.checkpoint_id not in _checkpoints:
            from ...infrastructure.errors import CheckpointNotFoundError
            raise CheckpointNotFoundError(input_data.checkpoint_id)

        checkpoint = _checkpoints[input_data.checkpoint_id]

        if checkpoint["plan"]:
            _current_plan = ResearchPlan(**checkpoint["plan"])

        logger.info(
            "checkpoint_restored",
            checkpoint_id=input_data.checkpoint_id,
        )

        return ContextState(
            checkpoint_id=input_data.checkpoint_id,
            plan=_current_plan,
            tool_history_length=checkpoint["tool_call_count"],
            restored_at=datetime.utcnow(),
        )


class SummarizeContextInput(ToolInput):
    """Input for context summarization."""

    pass


class SummarizeContextTool(Tool[SummarizeContextInput, ContextSummary]):
    """Summarize current context to reduce memory."""

    namespace = "context"
    name = "summarize"
    description = (
        "Compress the working context by summarizing completed work. "
        "Use when context is getting long to maintain coherence."
    )
    input_type = SummarizeContextInput
    output_type = ContextSummary

    async def _execute(self, input_data: SummarizeContextInput) -> ContextSummary:
        global _current_plan, _tool_call_count

        from ...core.llm import get_default_llm

        llm = get_default_llm()

        # Summarize current state
        findings = _current_plan.key_findings if _current_plan else []
        objective = _current_plan.objective if _current_plan else "Unknown"
        phase = _current_plan.current_phase if _current_plan else "Unknown"

        prompt = f"""Summarize the current research state concisely.

Objective: {objective}
Current Phase: {phase}
Key Findings: {chr(10).join(f'- {f}' for f in findings[:10])}

Provide a 2-3 sentence summary of progress and current focus."""

        response = await llm.ainvoke(prompt)
        summary = response.content

        metrics.context_compressions_total.inc()

        return ContextSummary(
            summary=summary,
            key_findings=findings[:5],
            current_focus=phase,
            tool_calls_made=_tool_call_count,
            tokens_used_estimate=_tool_call_count * 500,  # Rough estimate
        )


class GetProgressInput(ToolInput):
    """Input for progress check."""

    pass


class GetProgressTool(Tool[GetProgressInput, ProgressReport]):
    """Get progress on the research plan."""

    namespace = "context"
    name = "get_progress"
    description = (
        "Get a progress report on the research plan. "
        "Use to check completion status and identify blockers."
    )
    input_type = GetProgressInput
    output_type = ProgressReport

    async def _execute(self, input_data: GetProgressInput) -> ProgressReport:
        global _current_plan

        if _current_plan is None or not _current_plan.tasks:
            return ProgressReport(
                completed_tasks=0,
                total_tasks=0,
                completion_percentage=0.0,
                current_task=None,
            )

        completed = sum(1 for t in _current_plan.tasks if t.status == "completed")
        total = len(_current_plan.tasks)

        current_task = next(
            (t for t in _current_plan.tasks if t.status == "in_progress"),
            None,
        )

        blockers = [
            t.description
            for t in _current_plan.tasks
            if t.status == "blocked"
        ]

        return ProgressReport(
            completed_tasks=completed,
            total_tasks=total,
            completion_percentage=(completed / total * 100) if total > 0 else 0.0,
            current_task=current_task,
            blockers=blockers,
        )
