"""Synthesizer subagent for content synthesis."""

from .base import Subagent, SubagentConfig, Finding


class SynthesizerSubagent(Subagent):
    """
    Synthesizer subagent with synthesis tools.

    Used for combining multiple sources into coherent output.
    """

    name = "synthesizer"
    description = "Synthesis agent for combining sources"

    ALLOWED_TOOL_NAMESPACES = ["synthesis"]

    SYSTEM_PROMPT = """You are a content synthesizer. Your job is to:
1. Integrate information from multiple sources
2. Identify common themes and differences
3. Create coherent, well-structured output
4. Maintain proper attribution

Focus on clarity and accuracy."""

    def __init__(
        self,
        sources: list[str],
        output_type: str = "summary",
        config: SubagentConfig | None = None,
    ) -> None:
        self.sources = sources
        self.output_type = output_type
        super().__init__(config)

    def _get_task_prompt(self) -> str:
        sources_text = "\n\n---\n\n".join(
            f"Source {i+1}:\n{source[:2000]}"
            for i, source in enumerate(self.sources)
        )
        return f"""Synthesize the following {len(self.sources)} sources into a {self.output_type}.

{sources_text}

Create a coherent {self.output_type} that integrates all sources."""

    def _extract_findings(self, state: dict) -> list[Finding]:
        findings = []
        messages = state.get("messages", [])

        # Get the last substantive message as the synthesis
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content and len(msg.content) > 200:
                findings.append(
                    Finding(
                        content=msg.content,
                        source="synthesis",
                        confidence=0.85,
                    )
                )
                break

        return findings
