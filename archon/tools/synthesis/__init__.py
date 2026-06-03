"""Synthesis and output generation tools."""

from .outline import (
    CreateOutlineTool,
    Outline,
    OutlineSection,
)
from .drafting import (
    DraftSectionTool,
    IntegrateSourcesTool,
    ResolveContradictionTool,
    DraftSection,
    IntegratedContent,
    Resolution,
)
from .citation import (
    FormatCitationTool,
    FactCheckTool,
    FormattedCitation,
    FactCheckResult,
)
from .report import (
    CreateSummaryTool,
    CreateComparisonTool,
    IdentifyGapsTool,
    SuggestQuestionsTool,
    FormatReportTool,
    ExportMarkdownTool,
    ExportHTMLTool,
    ExportJSONTool,
    Summary,
    ComparisonTable,
    GapAnalysis,
    QuestionList,
    FormattedReport,
)

__all__ = [
    # Outline tools
    "CreateOutlineTool",
    "Outline",
    "OutlineSection",
    # Drafting tools
    "DraftSectionTool",
    "IntegrateSourcesTool",
    "ResolveContradictionTool",
    "DraftSection",
    "IntegratedContent",
    "Resolution",
    # Citation tools
    "FormatCitationTool",
    "FactCheckTool",
    "FormattedCitation",
    "FactCheckResult",
    # Report tools
    "CreateSummaryTool",
    "CreateComparisonTool",
    "IdentifyGapsTool",
    "SuggestQuestionsTool",
    "FormatReportTool",
    "ExportMarkdownTool",
    "ExportHTMLTool",
    "ExportJSONTool",
    "Summary",
    "ComparisonTable",
    "GapAnalysis",
    "QuestionList",
    "FormattedReport",
]


def get_synthesis_tools() -> list:
    """Get all synthesis namespace tools."""
    return [
        CreateOutlineTool,
        DraftSectionTool,
        IntegrateSourcesTool,
        ResolveContradictionTool,
        FormatCitationTool,
        FactCheckTool,
        CreateSummaryTool,
        CreateComparisonTool,
        IdentifyGapsTool,
        SuggestQuestionsTool,
        FormatReportTool,
        ExportMarkdownTool,
        ExportHTMLTool,
        ExportJSONTool,
    ]
