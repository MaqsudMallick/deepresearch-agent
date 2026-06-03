"""
Archon: Autonomous Deep Research Agent

A production-grade autonomous agent for conducting deep research with:
- 62 tools across 6 namespaces
- Subagent orchestration for parallel work
- Long-horizon execution with explicit context management
- Full production scaffolding (observability, retry, rate limiting)
"""

__version__ = "0.1.0"
__author__ = "Archon Team"

from .core.agent import ArchonAgent, create_agent
from .core.context import AgentState, ContextManager
from .core.planner import ResearchPlanner, ResearchPlan
from .tools.registry import ToolRegistry, get_registry

__all__ = [
    "ArchonAgent",
    "create_agent",
    "AgentState",
    "ContextManager",
    "ResearchPlanner",
    "ResearchPlan",
    "ToolRegistry",
    "get_registry",
]
