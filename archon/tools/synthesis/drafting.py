"""Content drafting tools."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...core.llm import get_default_llm


class Source(BaseModel):
    """A source used in drafting."""

    id: str = Field(description="Source identifier")
    content: str = Field(description="Source content excerpt")
    url: str | None = Field(default=None, description="Source URL")
    title: str | None = Field(default=None, description="Source title")


class DraftSection(ToolOutput):
    """A drafted section."""

    title: str = Field(description="Section title")
    content: str = Field(description="Drafted content")
    word_count: int = Field(description="Word count")
    citations_used: list[str] = Field(description="Citation IDs used")
    needs_review: list[str] = Field(
        default_factory=list, description="Areas needing review"
    )


class IntegratedContent(ToolOutput):
    """Content integrated from multiple sources."""

    content: str = Field(description="Integrated content")
    sources_used: list[str] = Field(description="Source IDs used")
    synthesis_notes: str | None = Field(
        default=None, description="Notes on synthesis approach"
    )
    confidence: float = Field(description="Integration confidence")


class Resolution(ToolOutput):
    """Resolution of contradicting information."""

    resolved_claim: str = Field(description="The resolved/synthesized claim")
    reasoning: str = Field(description="Reasoning for resolution")
    supporting_sources: list[str] = Field(description="Sources supporting resolution")
    dissenting_sources: list[str] = Field(description="Sources with different views")
    confidence: float = Field(description="Resolution confidence")
    recommendation: str = Field(description="Recommendation for handling")


class DraftSectionInput(ToolInput):
    """Input for section drafting."""

    section_title: str = Field(description="Section title")
    section_description: str = Field(description="What the section should cover")
    sources: list[Source] = Field(description="Sources to use")
    target_words: int = Field(default=500, description="Target word count")
    tone: Literal["academic", "professional", "casual"] = Field(
        default="professional", description="Writing tone"
    )
    include_citations: bool = Field(default=True, description="Include inline citations")


class DraftSectionTool(Tool[DraftSectionInput, DraftSection]):
    """Draft a section using sources."""

    namespace = "synthesis"
    name = "draft_section"
    description = (
        "Draft a section of the research document using provided sources. "
        "Use to write content for each section of your outline."
    )
    input_type = DraftSectionInput
    output_type = DraftSection

    async def _execute(self, input_data: DraftSectionInput) -> DraftSection:
        llm = get_default_llm()

        # Format sources
        sources_text = "\n\n".join(
            f"[Source {s.id}] {s.title or 'Untitled'}:\n{s.content[:1500]}"
            for s in input_data.sources[:5]
        )

        citation_instruction = ""
        if input_data.include_citations:
            citation_instruction = "Include inline citations in format [Source ID] where appropriate."

        prompt = f"""Write a section for a research document.

Section Title: {input_data.section_title}
Section Goal: {input_data.section_description}
Target Length: ~{input_data.target_words} words
Tone: {input_data.tone}
{citation_instruction}

Sources:
{sources_text}

Write the section content, synthesizing information from the sources.
Be factual and cite sources when making claims."""

        response = await llm.ainvoke(prompt)
        content = response.content

        # Extract citations used
        import re
        citations = re.findall(r"\[Source (\w+)\]", content)
        unique_citations = list(set(citations))

        # Identify areas needing review
        needs_review = []
        if "may" in content.lower() or "might" in content.lower():
            needs_review.append("Contains hedged language - verify claims")
        if len(input_data.sources) < 2:
            needs_review.append("Limited source coverage")

        return DraftSection(
            title=input_data.section_title,
            content=content,
            word_count=len(content.split()),
            citations_used=unique_citations,
            needs_review=needs_review,
        )


class IntegrateSourcesInput(ToolInput):
    """Input for source integration."""

    topic: str = Field(description="Topic to integrate sources around")
    sources: list[Source] = Field(description="Sources to integrate")
    focus: str | None = Field(default=None, description="Specific focus/angle")


class IntegrateSourcesTool(Tool[IntegrateSourcesInput, IntegratedContent]):
    """Integrate information from multiple sources."""

    namespace = "synthesis"
    name = "integrate_sources"
    description = (
        "Integrate and synthesize information from multiple sources into coherent content. "
        "Use when you have multiple sources on the same topic."
    )
    input_type = IntegrateSourcesInput
    output_type = IntegratedContent

    async def _execute(self, input_data: IntegrateSourcesInput) -> IntegratedContent:
        llm = get_default_llm()

        sources_text = "\n\n---\n\n".join(
            f"Source {s.id} ({s.title or 'Untitled'}):\n{s.content[:2000]}"
            for s in input_data.sources[:6]
        )

        focus_text = f"\nFocus on: {input_data.focus}" if input_data.focus else ""

        prompt = f"""Synthesize information from multiple sources on a topic.

Topic: {input_data.topic}{focus_text}

Sources:
{sources_text}

Create an integrated synthesis that:
1. Identifies common themes across sources
2. Notes areas of agreement and disagreement
3. Presents a coherent narrative
4. Credits sources appropriately

Synthesis:"""

        response = await llm.ainvoke(prompt)
        content = response.content

        return IntegratedContent(
            content=content,
            sources_used=[s.id for s in input_data.sources],
            synthesis_notes=f"Integrated {len(input_data.sources)} sources on {input_data.topic}",
            confidence=0.8 if len(input_data.sources) >= 3 else 0.6,
        )


class ResolveContradictionInput(ToolInput):
    """Input for contradiction resolution."""

    claim1: str = Field(description="First claim")
    source1: Source = Field(description="Source for first claim")
    claim2: str = Field(description="Second (contradicting) claim")
    source2: Source = Field(description="Source for second claim")
    additional_context: str | None = Field(
        default=None, description="Additional context"
    )


class ResolveContradictionTool(Tool[ResolveContradictionInput, Resolution]):
    """Resolve contradicting information."""

    namespace = "synthesis"
    name = "resolve_contradiction"
    description = (
        "Analyze and resolve contradicting claims from different sources. "
        "Use when sources disagree on facts or interpretations."
    )
    input_type = ResolveContradictionInput
    output_type = Resolution

    async def _execute(self, input_data: ResolveContradictionInput) -> Resolution:
        llm = get_default_llm()

        context_text = ""
        if input_data.additional_context:
            context_text = f"\nAdditional context: {input_data.additional_context}"

        prompt = f"""Analyze contradicting claims and suggest a resolution.

Claim 1: {input_data.claim1}
Source 1: {input_data.source1.title or 'Unknown'} - {input_data.source1.content[:500]}

Claim 2: {input_data.claim2}
Source 2: {input_data.source2.title or 'Unknown'} - {input_data.source2.content[:500]}
{context_text}

Analyze the contradiction and provide:
1. RESOLVED_CLAIM: A synthesized claim that best represents the truth
2. REASONING: Why this resolution is appropriate
3. CONFIDENCE: How confident in this resolution (0.0-1.0)
4. RECOMMENDATION: How to handle this in the final document"""

        response = await llm.ainvoke(prompt)
        analysis = response.content

        # Parse response (simplified)
        confidence = 0.6
        if "high confidence" in analysis.lower():
            confidence = 0.8
        elif "low confidence" in analysis.lower():
            confidence = 0.4

        return Resolution(
            resolved_claim=analysis[:500],
            reasoning="See full analysis in resolved_claim",
            supporting_sources=[input_data.source1.id],
            dissenting_sources=[input_data.source2.id],
            confidence=confidence,
            recommendation="Present both perspectives with analysis",
        )
