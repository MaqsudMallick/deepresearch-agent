"""Outline generation tools."""

from typing import Any

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...core.llm import get_default_llm


class OutlineSection(BaseModel):
    """A section in an outline."""

    title: str = Field(description="Section title")
    level: int = Field(ge=1, le=4, description="Heading level")
    description: str = Field(description="Brief description of section content")
    subsections: list["OutlineSection"] = Field(
        default_factory=list, description="Subsections"
    )
    estimated_words: int = Field(default=500, description="Estimated word count")
    key_sources: list[str] = Field(default_factory=list, description="Key source IDs")


class Outline(ToolOutput):
    """Research outline."""

    title: str = Field(description="Document title")
    objective: str = Field(description="Research objective")
    sections: list[OutlineSection] = Field(description="Outline sections")
    total_sections: int = Field(description="Total section count")
    estimated_total_words: int = Field(description="Estimated total word count")


class CreateOutlineInput(ToolInput):
    """Input for outline creation."""

    topic: str = Field(description="Research topic")
    objective: str = Field(description="Research objective/goal")
    depth: int = Field(default=2, ge=1, le=4, description="Outline depth (heading levels)")
    target_length: int = Field(
        default=2000, description="Target document length in words"
    )
    key_points: list[str] = Field(
        default_factory=list, description="Key points to cover"
    )
    existing_findings: list[str] = Field(
        default_factory=list, description="Existing research findings to incorporate"
    )


class CreateOutlineTool(Tool[CreateOutlineInput, Outline]):
    """Create a research outline."""

    namespace = "synthesis"
    name = "create_outline"
    description = (
        "Create a structured outline for a research document or report. "
        "Use to plan the structure of your research output."
    )
    input_type = CreateOutlineInput
    output_type = Outline

    async def _execute(self, input_data: CreateOutlineInput) -> Outline:
        llm = get_default_llm()

        key_points_text = ""
        if input_data.key_points:
            key_points_text = "\nKey points to cover:\n" + "\n".join(
                f"- {p}" for p in input_data.key_points
            )

        findings_text = ""
        if input_data.existing_findings:
            findings_text = "\nExisting findings to incorporate:\n" + "\n".join(
                f"- {f}" for f in input_data.existing_findings[:10]
            )

        prompt = f"""Create a detailed outline for a research document.

Topic: {input_data.topic}
Objective: {input_data.objective}
Target length: {input_data.target_length} words
Depth: {input_data.depth} levels of headings
{key_points_text}
{findings_text}

Generate a structured outline with:
1. Clear section titles
2. Brief description of each section's content
3. Logical flow from introduction to conclusion
4. Appropriate depth for the topic

Format each section as:
## [Section Title]
Description: [What this section covers]
Est. words: [Estimated word count]

Include subsections with ### for depth > 1."""

        response = await llm.ainvoke(prompt)
        outline_text = response.content

        # Parse the outline
        sections = self._parse_outline(outline_text, input_data.depth)

        total_words = sum(self._count_section_words(s) for s in sections)

        return Outline(
            title=input_data.topic,
            objective=input_data.objective,
            sections=sections,
            total_sections=self._count_sections(sections),
            estimated_total_words=total_words,
        )

    def _parse_outline(self, text: str, max_depth: int) -> list[OutlineSection]:
        """Parse outline text into structured sections."""
        import re

        sections = []
        current_section = None
        current_subsections = []

        for line in text.split("\n"):
            line = line.strip()

            # Check for section headers
            h2_match = re.match(r"^##\s+(.+)$", line)
            h3_match = re.match(r"^###\s+(.+)$", line)

            if h2_match:
                # Save previous section
                if current_section:
                    current_section.subsections = current_subsections
                    sections.append(current_section)

                current_section = OutlineSection(
                    title=h2_match.group(1),
                    level=1,
                    description="",
                    subsections=[],
                )
                current_subsections = []

            elif h3_match and max_depth > 1 and current_section:
                current_subsections.append(
                    OutlineSection(
                        title=h3_match.group(1),
                        level=2,
                        description="",
                    )
                )

            elif current_section and line.startswith("Description:"):
                desc = line.replace("Description:", "").strip()
                if current_subsections:
                    current_subsections[-1].description = desc
                else:
                    current_section.description = desc

            elif current_section and "Est. words:" in line:
                try:
                    words = int(re.search(r"\d+", line).group())
                    if current_subsections:
                        current_subsections[-1].estimated_words = words
                    else:
                        current_section.estimated_words = words
                except (AttributeError, ValueError):
                    pass

        # Save last section
        if current_section:
            current_section.subsections = current_subsections
            sections.append(current_section)

        # If parsing failed, create basic outline
        if not sections:
            sections = [
                OutlineSection(
                    title="Introduction",
                    level=1,
                    description="Overview and context",
                    estimated_words=200,
                ),
                OutlineSection(
                    title="Main Content",
                    level=1,
                    description="Core research findings",
                    estimated_words=1200,
                ),
                OutlineSection(
                    title="Conclusion",
                    level=1,
                    description="Summary and implications",
                    estimated_words=200,
                ),
            ]

        return sections

    def _count_section_words(self, section: OutlineSection) -> int:
        """Count estimated words in a section and subsections."""
        total = section.estimated_words
        for sub in section.subsections:
            total += self._count_section_words(sub)
        return total

    def _count_sections(self, sections: list[OutlineSection]) -> int:
        """Count total sections including subsections."""
        count = len(sections)
        for section in sections:
            count += self._count_sections(section.subsections)
        return count
