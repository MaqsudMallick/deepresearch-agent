"""Report generation and export tools."""

from datetime import datetime
from typing import Any, Literal
import json

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...core.llm import get_default_llm


class Summary(ToolOutput):
    """Executive summary."""

    summary: str = Field(description="Summary text")
    key_findings: list[str] = Field(description="Key findings")
    implications: list[str] = Field(default_factory=list, description="Implications")
    word_count: int = Field(description="Word count")


class ComparisonRow(BaseModel):
    """A row in a comparison table."""

    aspect: str = Field(description="Comparison aspect")
    values: dict[str, str] = Field(description="Values for each item being compared")


class ComparisonTable(ToolOutput):
    """Comparison table."""

    title: str = Field(description="Comparison title")
    items: list[str] = Field(description="Items being compared")
    rows: list[ComparisonRow] = Field(description="Comparison rows")
    conclusion: str | None = Field(default=None, description="Overall conclusion")


class Gap(BaseModel):
    """A research gap."""

    area: str = Field(description="Area of gap")
    description: str = Field(description="Description of what's missing")
    importance: Literal["high", "medium", "low"] = Field(description="Importance level")
    suggested_action: str | None = Field(default=None, description="Suggested action")


class GapAnalysis(ToolOutput):
    """Analysis of research gaps."""

    gaps: list[Gap] = Field(description="Identified gaps")
    overall_coverage: float = Field(
        ge=0.0, le=1.0, description="Overall topic coverage"
    )
    recommendations: list[str] = Field(description="Recommendations")


class Question(BaseModel):
    """A follow-up question."""

    question: str = Field(description="The question")
    rationale: str = Field(description="Why this question is relevant")
    priority: Literal["high", "medium", "low"] = Field(description="Priority")


class QuestionList(ToolOutput):
    """List of follow-up questions."""

    questions: list[Question] = Field(description="Follow-up questions")
    context: str = Field(description="Context for these questions")


class FormattedReport(ToolOutput):
    """A formatted research report."""

    title: str = Field(description="Report title")
    content: str = Field(description="Full report content")
    sections: list[str] = Field(description="Section titles")
    word_count: int = Field(description="Total word count")
    format: str = Field(description="Output format")


class CreateSummaryInput(ToolInput):
    """Input for summary creation."""

    content: str = Field(description="Content to summarize")
    max_length: int = Field(default=300, description="Maximum summary length in words")
    include_implications: bool = Field(default=True, description="Include implications")


class CreateSummaryTool(Tool[CreateSummaryInput, Summary]):
    """Create an executive summary."""

    namespace = "synthesis"
    name = "create_summary"
    description = (
        "Create an executive summary of research findings. "
        "Use for the beginning of a report or standalone summary."
    )
    input_type = CreateSummaryInput
    output_type = Summary

    async def _execute(self, input_data: CreateSummaryInput) -> Summary:
        llm = get_default_llm()

        implications_text = (
            "Include 2-3 implications or recommendations."
            if input_data.include_implications
            else ""
        )

        prompt = f"""Create an executive summary of the following research content.

Content:
{input_data.content[:6000]}

Requirements:
- Maximum {input_data.max_length} words
- Start with the main finding/conclusion
- Include 3-5 key findings as bullet points
{implications_text}

Format:
SUMMARY: [Your summary paragraph]
KEY FINDINGS:
- [Finding 1]
- [Finding 2]
...
IMPLICATIONS:
- [Implication 1]
..."""

        response = await llm.ainvoke(prompt)
        text = response.content

        # Parse response
        import re

        summary_match = re.search(
            r"SUMMARY:\s*(.+?)(?=KEY FINDINGS:|$)", text, re.DOTALL
        )
        summary = summary_match.group(1).strip() if summary_match else text[:500]

        findings = re.findall(r"^-\s*(.+)$", text, re.MULTILINE)
        key_findings = findings[:5] if findings else []

        implications = []
        if input_data.include_implications:
            impl_section = re.search(r"IMPLICATIONS:(.+?)$", text, re.DOTALL)
            if impl_section:
                implications = re.findall(r"^-\s*(.+)$", impl_section.group(1), re.MULTILINE)

        return Summary(
            summary=summary,
            key_findings=key_findings,
            implications=implications[:3],
            word_count=len(summary.split()),
        )


class CreateComparisonInput(ToolInput):
    """Input for comparison creation."""

    items: list[str] = Field(description="Items to compare")
    item_descriptions: dict[str, str] = Field(description="Descriptions for each item")
    aspects: list[str] | None = Field(
        default=None, description="Specific aspects to compare"
    )


class CreateComparisonTool(Tool[CreateComparisonInput, ComparisonTable]):
    """Create a comparison table."""

    namespace = "synthesis"
    name = "create_comparison"
    description = (
        "Create a structured comparison of multiple items/sources/approaches. "
        "Use to present side-by-side analysis."
    )
    input_type = CreateComparisonInput
    output_type = ComparisonTable

    async def _execute(self, input_data: CreateComparisonInput) -> ComparisonTable:
        llm = get_default_llm()

        items_text = "\n".join(
            f"- {item}: {input_data.item_descriptions.get(item, 'No description')}"
            for item in input_data.items
        )

        aspects_text = ""
        if input_data.aspects:
            aspects_text = f"\nCompare on these aspects: {', '.join(input_data.aspects)}"

        prompt = f"""Create a comparison table for these items:

{items_text}
{aspects_text}

For each comparison aspect, provide values for all items.
Format each row as:
ASPECT: [aspect name]
{chr(10).join(f'{item}: [value]' for item in input_data.items)}

Include 4-6 comparison aspects and a brief conclusion."""

        response = await llm.ainvoke(prompt)
        text = response.content

        # Parse response
        rows = []
        current_aspect = None
        current_values = {}

        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("ASPECT:"):
                if current_aspect and current_values:
                    rows.append(
                        ComparisonRow(aspect=current_aspect, values=current_values)
                    )
                current_aspect = line.replace("ASPECT:", "").strip()
                current_values = {}
            else:
                for item in input_data.items:
                    if line.startswith(f"{item}:"):
                        current_values[item] = line.replace(f"{item}:", "").strip()

        # Add last row
        if current_aspect and current_values:
            rows.append(ComparisonRow(aspect=current_aspect, values=current_values))

        return ComparisonTable(
            title=f"Comparison of {', '.join(input_data.items[:3])}",
            items=input_data.items,
            rows=rows,
            conclusion="See analysis for detailed conclusions",
        )


class IdentifyGapsInput(ToolInput):
    """Input for gap identification."""

    research_topic: str = Field(description="The research topic")
    covered_areas: list[str] = Field(description="Areas already covered")
    available_sources: int = Field(default=0, description="Number of sources used")


class IdentifyGapsTool(Tool[IdentifyGapsInput, GapAnalysis]):
    """Identify gaps in research coverage."""

    namespace = "synthesis"
    name = "identify_gaps"
    description = (
        "Identify gaps and missing areas in the research. "
        "Use to determine what additional research might be needed."
    )
    input_type = IdentifyGapsInput
    output_type = GapAnalysis

    async def _execute(self, input_data: IdentifyGapsInput) -> GapAnalysis:
        llm = get_default_llm()

        covered_text = "\n".join(f"- {area}" for area in input_data.covered_areas)

        prompt = f"""Analyze research coverage on a topic and identify gaps.

Topic: {input_data.research_topic}
Sources used: {input_data.available_sources}

Areas covered:
{covered_text}

Identify:
1. What important aspects are NOT covered?
2. What perspectives might be missing?
3. What would strengthen the research?

Format each gap as:
GAP: [area]
DESCRIPTION: [what's missing]
IMPORTANCE: high/medium/low
ACTION: [suggested action]"""

        response = await llm.ainvoke(prompt)
        text = response.content

        # Parse gaps
        gaps = []
        import re

        gap_blocks = re.split(r"(?=GAP:)", text)
        for block in gap_blocks:
            if not block.strip():
                continue

            area_match = re.search(r"GAP:\s*(.+?)(?=\n|$)", block)
            desc_match = re.search(r"DESCRIPTION:\s*(.+?)(?=\n|$)", block)
            imp_match = re.search(r"IMPORTANCE:\s*(.+?)(?=\n|$)", block)
            action_match = re.search(r"ACTION:\s*(.+?)(?=\n|$)", block)

            if area_match:
                importance = "medium"
                if imp_match:
                    imp_text = imp_match.group(1).lower()
                    if "high" in imp_text:
                        importance = "high"
                    elif "low" in imp_text:
                        importance = "low"

                gaps.append(
                    Gap(
                        area=area_match.group(1).strip(),
                        description=desc_match.group(1).strip() if desc_match else "",
                        importance=importance,
                        suggested_action=action_match.group(1).strip()
                        if action_match
                        else None,
                    )
                )

        # Calculate coverage
        coverage = min(1.0, len(input_data.covered_areas) / max(len(gaps) + len(input_data.covered_areas), 1))

        return GapAnalysis(
            gaps=gaps[:10],
            overall_coverage=coverage,
            recommendations=[g.suggested_action for g in gaps if g.suggested_action][:5],
        )


class SuggestQuestionsInput(ToolInput):
    """Input for question suggestion."""

    topic: str = Field(description="Research topic")
    findings: list[str] = Field(description="Current findings")
    num_questions: int = Field(default=5, description="Number of questions")


class SuggestQuestionsTool(Tool[SuggestQuestionsInput, QuestionList]):
    """Suggest follow-up questions."""

    namespace = "synthesis"
    name = "suggest_questions"
    description = (
        "Suggest follow-up questions for further research. "
        "Use to extend research or identify new directions."
    )
    input_type = SuggestQuestionsInput
    output_type = QuestionList

    async def _execute(self, input_data: SuggestQuestionsInput) -> QuestionList:
        llm = get_default_llm()

        findings_text = "\n".join(f"- {f}" for f in input_data.findings[:10])

        prompt = f"""Generate follow-up research questions.

Topic: {input_data.topic}

Current findings:
{findings_text}

Generate {input_data.num_questions} follow-up questions that:
1. Build on current findings
2. Address gaps or uncertainties
3. Explore new angles

Format each as:
Q: [question]
RATIONALE: [why relevant]
PRIORITY: high/medium/low"""

        response = await llm.ainvoke(prompt)
        text = response.content

        import re
        questions = []

        q_blocks = re.split(r"(?=Q:)", text)
        for block in q_blocks:
            if not block.strip():
                continue

            q_match = re.search(r"Q:\s*(.+?)(?=\n|$)", block)
            rat_match = re.search(r"RATIONALE:\s*(.+?)(?=\n|$)", block)
            pri_match = re.search(r"PRIORITY:\s*(.+?)(?=\n|$)", block)

            if q_match:
                priority = "medium"
                if pri_match:
                    pri_text = pri_match.group(1).lower()
                    if "high" in pri_text:
                        priority = "high"
                    elif "low" in pri_text:
                        priority = "low"

                questions.append(
                    Question(
                        question=q_match.group(1).strip(),
                        rationale=rat_match.group(1).strip() if rat_match else "",
                        priority=priority,
                    )
                )

        return QuestionList(
            questions=questions[: input_data.num_questions],
            context=input_data.topic,
        )


class FormatReportInput(ToolInput):
    """Input for report formatting."""

    title: str = Field(description="Report title")
    sections: dict[str, str] = Field(description="Section title -> content mapping")
    include_toc: bool = Field(default=True, description="Include table of contents")
    include_date: bool = Field(default=True, description="Include generation date")


class FormatReportTool(Tool[FormatReportInput, FormattedReport]):
    """Format a complete research report."""

    namespace = "synthesis"
    name = "format_report"
    description = (
        "Format sections into a complete research report. "
        "Use to compile final output."
    )
    input_type = FormatReportInput
    output_type = FormattedReport

    async def _execute(self, input_data: FormatReportInput) -> FormattedReport:
        parts = []

        # Title
        parts.append(f"# {input_data.title}")
        parts.append("")

        # Date
        if input_data.include_date:
            parts.append(f"*Generated: {datetime.utcnow().strftime('%Y-%m-%d')}*")
            parts.append("")

        # Table of contents
        if input_data.include_toc:
            parts.append("## Table of Contents")
            parts.append("")
            for i, section_title in enumerate(input_data.sections.keys(), 1):
                parts.append(f"{i}. [{section_title}](#{section_title.lower().replace(' ', '-')})")
            parts.append("")

        # Sections
        for section_title, content in input_data.sections.items():
            parts.append(f"## {section_title}")
            parts.append("")
            parts.append(content)
            parts.append("")

        full_content = "\n".join(parts)

        return FormattedReport(
            title=input_data.title,
            content=full_content,
            sections=list(input_data.sections.keys()),
            word_count=len(full_content.split()),
            format="markdown",
        )


class ExportInput(ToolInput):
    """Input for export."""

    content: str = Field(description="Content to export")
    title: str = Field(default="Research Report", description="Document title")


class ExportMarkdownTool(Tool[ExportInput, FormattedReport]):
    """Export as Markdown."""

    namespace = "synthesis"
    name = "export_markdown"
    description = "Export research content as Markdown format."
    input_type = ExportInput
    output_type = FormattedReport

    async def _execute(self, input_data: ExportInput) -> FormattedReport:
        return FormattedReport(
            title=input_data.title,
            content=input_data.content,
            sections=[],
            word_count=len(input_data.content.split()),
            format="markdown",
        )


class ExportHTMLTool(Tool[ExportInput, FormattedReport]):
    """Export as HTML."""

    namespace = "synthesis"
    name = "export_html"
    description = "Export research content as HTML format."
    input_type = ExportInput
    output_type = FormattedReport

    async def _execute(self, input_data: ExportInput) -> FormattedReport:
        import markdown

        html_content = markdown.markdown(
            input_data.content,
            extensions=["tables", "fenced_code", "toc"],
        )

        full_html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{input_data.title}</title>
    <style>
        body {{ font-family: system-ui, sans-serif; max-width: 800px; margin: 0 auto; padding: 2rem; }}
        h1, h2, h3 {{ color: #333; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>"""

        return FormattedReport(
            title=input_data.title,
            content=full_html,
            sections=[],
            word_count=len(input_data.content.split()),
            format="html",
        )


class ExportJSONTool(Tool[ExportInput, FormattedReport]):
    """Export as JSON."""

    namespace = "synthesis"
    name = "export_json"
    description = "Export research content as structured JSON."
    input_type = ExportInput
    output_type = FormattedReport

    async def _execute(self, input_data: ExportInput) -> FormattedReport:
        data = {
            "title": input_data.title,
            "generated_at": datetime.utcnow().isoformat(),
            "content": input_data.content,
            "word_count": len(input_data.content.split()),
        }

        return FormattedReport(
            title=input_data.title,
            content=json.dumps(data, indent=2),
            sections=[],
            word_count=len(input_data.content.split()),
            format="json",
        )
