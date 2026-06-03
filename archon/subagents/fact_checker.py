"""Fact-checker subagent for claim verification."""

from .base import Subagent, SubagentConfig, Finding


class FactCheckerSubagent(Subagent):
    """
    Fact-checker subagent with web and synthesis tools.

    Used for verifying claims against sources.
    """

    name = "fact_checker"
    description = "Fact-checking agent for claim verification"

    ALLOWED_TOOL_NAMESPACES = ["web", "synthesis"]

    SYSTEM_PROMPT = """You are a fact-checker. Your job is to:
1. Take each claim and search for corroborating or contradicting evidence
2. Assess source credibility
3. Determine a verdict for each claim (true, false, partially true, unverifiable)
4. Provide evidence citations

Be rigorous and objective. When uncertain, say so."""

    def __init__(
        self,
        claims: list[str],
        config: SubagentConfig | None = None,
    ) -> None:
        self.claims = claims
        super().__init__(config)

    def _get_task_prompt(self) -> str:
        claims_text = "\n".join(f"{i+1}. {claim}" for i, claim in enumerate(self.claims))
        return f"""Fact-check the following claims:

{claims_text}

For each claim:
1. Search for evidence
2. Assess the evidence
3. Provide a verdict with confidence level"""

    def _extract_findings(self, state: dict) -> list[Finding]:
        findings = []
        messages = state.get("messages", [])

        for msg in messages:
            if hasattr(msg, "content") and msg.content:
                content = msg.content.lower()
                if any(word in content for word in ["true", "false", "verified", "unverified"]):
                    findings.append(
                        Finding(
                            content=msg.content[:500],
                            source="fact_check",
                            confidence=0.7,
                        )
                    )

        return findings[:len(self.claims)]
