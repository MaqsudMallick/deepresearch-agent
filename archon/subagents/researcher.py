"""Researcher subagent for web research tasks."""

from .base import Subagent, SubagentConfig, Finding


class ResearcherSubagent(Subagent):
    """
    Research subagent with access to web and document tools.

    Used for exploring subtopics, finding sources, and gathering information.
    """

    name = "researcher"
    description = "Research agent for finding and analyzing sources"

    ALLOWED_TOOL_NAMESPACES = ["web", "document"]

    SYSTEM_PROMPT = """You are a focused research assistant. Your job is to:
1. Search for relevant sources on the given topic
2. Fetch and analyze promising sources
3. Extract key findings and insights
4. Return structured findings with source attribution

Guidelines:
- Be thorough but focused - stay on topic
- Prioritize credible sources
- Note confidence levels for findings
- Stop when you have sufficient coverage (3-5 good sources)

When done, summarize your key findings clearly."""

    def __init__(
        self,
        topic: str,
        focus: str,
        max_sources: int = 5,
        config: SubagentConfig | None = None,
    ) -> None:
        self.topic = topic
        self.focus = focus
        self.max_sources = max_sources
        super().__init__(config)

    def _get_task_prompt(self) -> str:
        return f"""Research the following topic:

Topic: {self.topic}
Focus: {self.focus}

Find up to {self.max_sources} relevant sources. For each source:
1. Search for relevant content
2. Fetch and read the page/document
3. Extract key information related to the focus area

When you have gathered enough information, summarize your findings."""

    def _extract_findings(self, state: dict) -> list[Finding]:
        """Extract findings from message history."""
        findings = []
        messages = state.get("messages", [])

        for msg in messages:
            if hasattr(msg, "content") and msg.content:
                content = msg.content
                # Look for structured findings in the content
                if "finding" in content.lower() or "source" in content.lower():
                    # Extract as finding if it contains research content
                    if len(content) > 50:
                        findings.append(
                            Finding(
                                content=content[:500],
                                source=self.topic,
                                confidence=0.7,
                            )
                        )

        return findings[:10]  # Limit findings
