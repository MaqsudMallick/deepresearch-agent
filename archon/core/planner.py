"""Research planner for task decomposition and plan coherence."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..core.llm import get_default_llm
from ..infrastructure.observability import get_logger

logger = get_logger("core.planner")


class Task(BaseModel):
    """A task in the research plan."""

    id: str
    description: str
    status: Literal["pending", "in_progress", "completed", "blocked"] = "pending"
    dependencies: list[str] = Field(default_factory=list)
    result: str | None = None


class ResearchPlan(BaseModel):
    """A research plan with phases and tasks."""

    objective: str
    phases: list[str] = Field(default_factory=list)
    tasks: list[Task] = Field(default_factory=list)
    current_phase_index: int = 0
    key_findings: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def current_phase(self) -> str:
        if self.phases and 0 <= self.current_phase_index < len(self.phases):
            return self.phases[self.current_phase_index]
        return "unknown"

    def get_next_task(self) -> Task | None:
        """Get next incomplete task."""
        for task in self.tasks:
            if task.status == "pending":
                # Check dependencies
                deps_met = all(
                    any(t.id == dep and t.status == "completed" for t in self.tasks)
                    for dep in task.dependencies
                )
                if deps_met:
                    return task
        return None

    def mark_task_complete(self, task_id: str, result: str | None = None) -> None:
        """Mark a task as complete."""
        for task in self.tasks:
            if task.id == task_id:
                task.status = "completed"
                task.result = result
                break
        self.updated_at = datetime.utcnow()

    def add_finding(self, finding: str) -> None:
        """Add a key finding."""
        if finding not in self.key_findings:
            self.key_findings.append(finding)
        self.updated_at = datetime.utcnow()

    def add_question(self, question: str) -> None:
        """Add an open question."""
        if question not in self.open_questions:
            self.open_questions.append(question)
        self.updated_at = datetime.utcnow()

    def advance_phase(self) -> bool:
        """Advance to next phase if possible."""
        if self.current_phase_index < len(self.phases) - 1:
            self.current_phase_index += 1
            self.updated_at = datetime.utcnow()
            return True
        return False

    @property
    def completion_percentage(self) -> float:
        """Calculate completion percentage."""
        if not self.tasks:
            return 0.0
        completed = sum(1 for t in self.tasks if t.status == "completed")
        return (completed / len(self.tasks)) * 100


class ResearchPlanner:
    """
    Plans and tracks research execution.

    Provides:
    - Task decomposition from objectives
    - Plan coherence maintenance
    - Progress tracking
    - Dynamic replanning
    """

    DEFAULT_PHASES = [
        "planning",
        "information_gathering",
        "analysis",
        "synthesis",
        "review",
    ]

    def __init__(self) -> None:
        self.logger = get_logger("planner")

    async def create_plan(self, objective: str) -> ResearchPlan:
        """Create a research plan from an objective."""
        llm = get_default_llm()

        prompt = f"""Create a research plan for the following objective:

Objective: {objective}

Break this down into 5-10 concrete tasks. For each task, provide:
- A unique ID (task_1, task_2, etc.)
- A clear description
- Any dependencies (task IDs this task depends on)

Format:
TASK_ID: [id]
DESCRIPTION: [description]
DEPENDENCIES: [comma-separated task IDs, or "none"]

Also suggest 3-5 key questions to investigate."""

        response = await llm.ainvoke(prompt)
        content = response.content

        # Parse tasks
        tasks = self._parse_tasks(content)

        plan = ResearchPlan(
            objective=objective,
            phases=self.DEFAULT_PHASES,
            tasks=tasks,
        )

        self.logger.info(
            "plan_created",
            objective=objective[:50],
            task_count=len(tasks),
        )

        return plan

    def _parse_tasks(self, content: str) -> list[Task]:
        """Parse tasks from LLM response."""
        import re

        tasks = []
        task_blocks = re.split(r"TASK_ID:", content)

        for block in task_blocks[1:]:  # Skip first empty block
            lines = block.strip().split("\n")

            task_id = lines[0].strip()

            description = ""
            dependencies = []

            for line in lines[1:]:
                if line.startswith("DESCRIPTION:"):
                    description = line.replace("DESCRIPTION:", "").strip()
                elif line.startswith("DEPENDENCIES:"):
                    deps_str = line.replace("DEPENDENCIES:", "").strip()
                    if deps_str.lower() != "none":
                        dependencies = [d.strip() for d in deps_str.split(",")]

            if task_id and description:
                tasks.append(
                    Task(
                        id=task_id,
                        description=description,
                        dependencies=dependencies,
                    )
                )

        # If parsing failed, create default tasks
        if not tasks:
            tasks = [
                Task(id="task_1", description="Search for relevant sources"),
                Task(id="task_2", description="Analyze gathered information", dependencies=["task_1"]),
                Task(id="task_3", description="Synthesize findings", dependencies=["task_2"]),
                Task(id="task_4", description="Create final output", dependencies=["task_3"]),
            ]

        return tasks

    async def replan(
        self,
        plan: ResearchPlan,
        new_information: str,
    ) -> ResearchPlan:
        """Update plan based on new information."""
        llm = get_default_llm()

        current_status = f"""Current Plan Status:
- Objective: {plan.objective}
- Phase: {plan.current_phase}
- Completion: {plan.completion_percentage:.0f}%
- Findings: {len(plan.key_findings)}
- Open Questions: {len(plan.open_questions)}

Completed Tasks:
{chr(10).join(f'- {t.description}' for t in plan.tasks if t.status == 'completed')}

Pending Tasks:
{chr(10).join(f'- {t.description}' for t in plan.tasks if t.status == 'pending')}"""

        prompt = f"""{current_status}

New Information:
{new_information}

Based on this new information, should we:
1. Add new tasks?
2. Remove or skip any pending tasks?
3. Adjust priorities?

Provide recommendations."""

        response = await llm.ainvoke(prompt)

        # For now, just log the recommendations
        # A full implementation would parse and apply changes
        self.logger.info(
            "replan_completed",
            recommendations=response.content[:200],
        )

        plan.updated_at = datetime.utcnow()
        return plan

    def get_plan_summary(self, plan: ResearchPlan) -> str:
        """Get a human-readable plan summary."""
        completed = [t for t in plan.tasks if t.status == "completed"]
        pending = [t for t in plan.tasks if t.status == "pending"]
        in_progress = [t for t in plan.tasks if t.status == "in_progress"]

        return f"""Research Plan: {plan.objective[:50]}...

Phase: {plan.current_phase} ({plan.current_phase_index + 1}/{len(plan.phases)})
Progress: {plan.completion_percentage:.0f}%

Tasks:
  Completed: {len(completed)}
  In Progress: {len(in_progress)}
  Pending: {len(pending)}

Key Findings: {len(plan.key_findings)}
Open Questions: {len(plan.open_questions)}"""
