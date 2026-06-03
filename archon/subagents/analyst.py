"""Analyst subagent for document analysis."""

from .base import Subagent, SubagentConfig, Finding


class AnalystSubagent(Subagent):
    """
    Analyst subagent with access to document tools.

    Used for deep analysis of content.
    """

    name = "analyst"
    description = "Analysis agent for document examination"

    ALLOWED_TOOL_NAMESPACES = ["document"]

    SYSTEM_PROMPT = """You are a document analyst. Your job is to:
1. Analyze the provided content thoroughly
2. Extract key claims, definitions, and structure
3. Identify patterns and relationships
4. Provide structured analysis findings

Be systematic and thorough in your analysis."""

    def __init__(
        self,
        content: str,
        analysis_type: str,
        config: SubagentConfig | None = None,
    ) -> None:
        self.content = content
        self.analysis_type = analysis_type
        super().__init__(config)

    def _get_task_prompt(self) -> str:
        return f"""Analyze the following content.

Analysis Type: {self.analysis_type}

Content:
{self.content[:4000]}

Perform a thorough {self.analysis_type} analysis and report your findings."""

    def _extract_findings(self, state: dict) -> list[Finding]:
        findings = []
        messages = state.get("messages", [])

        for msg in messages:
            if hasattr(msg, "content") and msg.content and len(msg.content) > 100:
                findings.append(
                    Finding(
                        content=msg.content[:500],
                        source="analysis",
                        confidence=0.8,
                    )
                )

        return findings[:5]
