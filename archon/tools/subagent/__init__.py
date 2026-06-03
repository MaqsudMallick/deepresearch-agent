"""Subagent orchestration tools."""

from .orchestration import (
    SpawnResearcherTool,
    SpawnAnalystTool,
    SpawnFactCheckerTool,
    SpawnSynthesizerTool,
    AwaitResultTool,
    CollectAllTool,
    SubagentHandle,
    SubagentResult,
    SubagentResults,
)

__all__ = [
    "SpawnResearcherTool",
    "SpawnAnalystTool",
    "SpawnFactCheckerTool",
    "SpawnSynthesizerTool",
    "AwaitResultTool",
    "CollectAllTool",
    "SubagentHandle",
    "SubagentResult",
    "SubagentResults",
]


def get_subagent_tools() -> list:
    """Get all subagent namespace tools."""
    return [
        SpawnResearcherTool,
        SpawnAnalystTool,
        SpawnFactCheckerTool,
        SpawnSynthesizerTool,
        AwaitResultTool,
        CollectAllTool,
    ]
