"""Citation and fact-checking tools."""

from typing import Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...core.llm import get_default_llm


class FormattedCitation(ToolOutput):
    """A formatted citation."""

    formatted: str = Field(description="Formatted citation string")
    style: str = Field(description="Citation style used")
    in_text: str = Field(description="In-text citation format")
    reference_list: str = Field(description="Reference list format")


class Evidence(BaseModel):
    """Evidence for/against a claim."""

    source: str = Field(description="Source identifier or URL")
    excerpt: str = Field(description="Relevant excerpt")
    supports: bool = Field(description="Whether this supports the claim")
    confidence: float = Field(description="Confidence in this evidence")


class FactCheckResult(ToolOutput):
    """Result of fact checking."""

    claim: str = Field(description="The claim checked")
    verdict: Literal["true", "false", "partially_true", "unverifiable"] = Field(
        description="Fact check verdict"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in verdict")
    supporting_evidence: list[Evidence] = Field(description="Evidence supporting claim")
    contradicting_evidence: list[Evidence] = Field(description="Evidence against claim")
    explanation: str = Field(description="Explanation of verdict")
    recommendation: str = Field(description="How to handle in document")


class FormatCitationInput(ToolInput):
    """Input for citation formatting."""

    title: str = Field(description="Source title")
    authors: list[str] = Field(default_factory=list, description="Author names")
    year: int | None = Field(default=None, description="Publication year")
    source_type: Literal["article", "book", "website", "paper"] = Field(
        default="article", description="Source type"
    )
    url: str | None = Field(default=None, description="URL if online")
    journal: str | None = Field(default=None, description="Journal name")
    volume: str | None = Field(default=None, description="Volume number")
    pages: str | None = Field(default=None, description="Page range")
    doi: str | None = Field(default=None, description="DOI")
    accessed_date: str | None = Field(default=None, description="Date accessed")
    style: Literal["apa", "mla", "chicago", "ieee"] = Field(
        default="apa", description="Citation style"
    )


class FormatCitationTool(Tool[FormatCitationInput, FormattedCitation]):
    """Format a citation in specified style."""

    namespace = "synthesis"
    name = "format_citation"
    description = (
        "Format a citation in APA, MLA, Chicago, or IEEE style. "
        "Use to create properly formatted references."
    )
    input_type = FormatCitationInput
    output_type = FormattedCitation

    async def _execute(self, input_data: FormatCitationInput) -> FormattedCitation:
        # Format based on style
        if input_data.style == "apa":
            return self._format_apa(input_data)
        elif input_data.style == "mla":
            return self._format_mla(input_data)
        elif input_data.style == "chicago":
            return self._format_chicago(input_data)
        elif input_data.style == "ieee":
            return self._format_ieee(input_data)
        else:
            return self._format_apa(input_data)

    def _format_apa(self, data: FormatCitationInput) -> FormattedCitation:
        """Format in APA 7th edition style."""
        # Authors
        if data.authors:
            if len(data.authors) == 1:
                author_str = data.authors[0]
            elif len(data.authors) == 2:
                author_str = f"{data.authors[0]} & {data.authors[1]}"
            else:
                author_str = f"{data.authors[0]} et al."
        else:
            author_str = data.title[:30]

        # Year
        year_str = f"({data.year})" if data.year else "(n.d.)"

        # In-text
        in_text = f"({author_str.split(',')[0] if ',' in author_str else author_str}, {data.year or 'n.d.'})"

        # Reference list entry
        ref_parts = []

        # Author(s)
        if data.authors:
            formatted_authors = []
            for author in data.authors[:7]:
                parts = author.split()
                if len(parts) >= 2:
                    formatted_authors.append(f"{parts[-1]}, {parts[0][0]}.")
                else:
                    formatted_authors.append(author)
            if len(data.authors) <= 2:
                ref_parts.append(" & ".join(formatted_authors))
            else:
                ref_parts.append(", ".join(formatted_authors[:-1]) + ", & " + formatted_authors[-1])

        # Year
        ref_parts.append(year_str)

        # Title
        if data.source_type == "book":
            ref_parts.append(f"*{data.title}*")
        else:
            ref_parts.append(data.title)

        # Source info
        if data.journal:
            ref_parts.append(f"*{data.journal}*")
            if data.volume:
                ref_parts[-1] += f", {data.volume}"
            if data.pages:
                ref_parts[-1] += f", {data.pages}"

        # DOI/URL
        if data.doi:
            ref_parts.append(f"https://doi.org/{data.doi}")
        elif data.url:
            ref_parts.append(data.url)

        reference = ". ".join(ref_parts)

        return FormattedCitation(
            formatted=reference,
            style="APA 7th",
            in_text=in_text,
            reference_list=reference,
        )

    def _format_mla(self, data: FormatCitationInput) -> FormattedCitation:
        """Format in MLA 9th edition style."""
        # Authors
        if data.authors:
            author_str = data.authors[0]
            if len(data.authors) > 1:
                author_str += ", et al"
        else:
            author_str = ""

        # In-text
        in_text = f"({author_str.split(',')[0] if author_str else data.title[:20]})"

        # Reference
        ref_parts = []
        if author_str:
            ref_parts.append(author_str + ".")
        ref_parts.append(f'"{data.title}."')

        if data.journal:
            ref_parts.append(f"*{data.journal}*,")
        if data.volume:
            ref_parts.append(f"vol. {data.volume},")
        if data.year:
            ref_parts.append(f"{data.year},")
        if data.pages:
            ref_parts.append(f"pp. {data.pages}.")
        if data.url:
            ref_parts.append(data.url)

        reference = " ".join(ref_parts)

        return FormattedCitation(
            formatted=reference,
            style="MLA 9th",
            in_text=in_text,
            reference_list=reference,
        )

    def _format_chicago(self, data: FormatCitationInput) -> FormattedCitation:
        """Format in Chicago style."""
        # Authors
        if data.authors:
            author_str = data.authors[0]
            if len(data.authors) > 3:
                author_str += " et al."
            elif len(data.authors) > 1:
                author_str += ", " + ", and ".join(data.authors[1:])
        else:
            author_str = ""

        # In-text (footnote style)
        in_text = f"{author_str}, {data.title}, {data.year or 'n.d.'}"

        # Bibliography
        ref_parts = []
        if author_str:
            ref_parts.append(author_str + ".")
        ref_parts.append(f"*{data.title}*.")
        if data.journal:
            ref_parts.append(f"*{data.journal}*")
            if data.volume:
                ref_parts[-1] += f" {data.volume}"
        if data.year:
            ref_parts.append(f"({data.year})")
        if data.pages:
            ref_parts.append(f": {data.pages}")
        if data.url:
            ref_parts.append(data.url)

        reference = " ".join(ref_parts)

        return FormattedCitation(
            formatted=reference,
            style="Chicago",
            in_text=in_text,
            reference_list=reference,
        )

    def _format_ieee(self, data: FormatCitationInput) -> FormattedCitation:
        """Format in IEEE style."""
        # Authors (First Last format)
        if data.authors:
            formatted = []
            for author in data.authors[:6]:
                parts = author.split()
                if len(parts) >= 2:
                    formatted.append(f"{parts[0][0]}. {parts[-1]}")
                else:
                    formatted.append(author)
            if len(data.authors) > 6:
                author_str = ", ".join(formatted) + ", et al."
            else:
                author_str = ", ".join(formatted[:-1]) + " and " + formatted[-1] if len(formatted) > 1 else formatted[0]
        else:
            author_str = ""

        # In-text (number)
        in_text = "[#]"

        # Reference
        ref_parts = []
        if author_str:
            ref_parts.append(author_str + ",")
        ref_parts.append(f'"{data.title},"')
        if data.journal:
            ref_parts.append(f"*{data.journal}*,")
        if data.volume:
            ref_parts.append(f"vol. {data.volume},")
        if data.pages:
            ref_parts.append(f"pp. {data.pages},")
        if data.year:
            ref_parts.append(f"{data.year}.")
        if data.doi:
            ref_parts.append(f"doi: {data.doi}")

        reference = " ".join(ref_parts)

        return FormattedCitation(
            formatted=reference,
            style="IEEE",
            in_text=in_text,
            reference_list=reference,
        )


class FactCheckInput(ToolInput):
    """Input for fact checking."""

    claim: str = Field(description="The claim to fact-check")
    known_sources: list[str] = Field(
        default_factory=list, description="Source excerpts for checking"
    )


class FactCheckTool(Tool[FactCheckInput, FactCheckResult]):
    """Fact-check a claim against sources."""

    namespace = "synthesis"
    name = "fact_check"
    description = (
        "Fact-check a claim against available evidence. "
        "Use to verify claims before including them in output."
    )
    input_type = FactCheckInput
    output_type = FactCheckResult

    async def _execute(self, input_data: FactCheckInput) -> FactCheckResult:
        llm = get_default_llm()

        sources_text = "\n\n".join(
            f"Source {i+1}: {s[:1000]}"
            for i, s in enumerate(input_data.known_sources[:5])
        )

        prompt = f"""Fact-check the following claim against the provided sources.

CLAIM: {input_data.claim}

SOURCES:
{sources_text if sources_text else "No sources provided"}

Analyze:
1. Does the claim align with the sources?
2. Are there any contradictions?
3. Is there sufficient evidence to verify?

Provide:
- VERDICT: true/false/partially_true/unverifiable
- CONFIDENCE: 0.0-1.0
- EXPLANATION: Why this verdict
- RECOMMENDATION: How to handle in document"""

        response = await llm.ainvoke(prompt)
        analysis = response.content.lower()

        # Parse verdict (simplified)
        if "unverifiable" in analysis or "cannot verify" in analysis:
            verdict = "unverifiable"
            confidence = 0.3
        elif "partially" in analysis:
            verdict = "partially_true"
            confidence = 0.6
        elif "false" in analysis or "incorrect" in analysis:
            verdict = "false"
            confidence = 0.7
        else:
            verdict = "true"
            confidence = 0.7

        # Build evidence lists
        supporting = []
        contradicting = []

        for i, source in enumerate(input_data.known_sources[:5]):
            evidence = Evidence(
                source=f"Source {i+1}",
                excerpt=source[:200],
                supports=verdict in ("true", "partially_true"),
                confidence=confidence,
            )
            if verdict in ("true", "partially_true"):
                supporting.append(evidence)
            elif verdict == "false":
                contradicting.append(evidence)

        return FactCheckResult(
            claim=input_data.claim,
            verdict=verdict,
            confidence=confidence,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation=response.content[:500],
            recommendation="Include with citation" if verdict == "true" else "Verify before including",
        )
