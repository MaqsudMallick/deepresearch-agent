"""Web namespace tools for searching and fetching content."""

from .search import (
    WebSearchTool,
    NewsSearchTool,
    AcademicSearchTool,
    SearchResult,
    SearchResults,
)
from .fetch import (
    FetchPageTool,
    FetchPDFTool,
    ExtractLinksTool,
    ExtractTablesTool,
    WebPage,
    PDFDocument,
    LinkList,
    TableList,
)
from .utils import (
    CheckRobotsTool,
    GetArchiveTool,
    AssessCredibilityTool,
    FetchRSSTool,
    ResolveURLTool,
    RobotsResult,
    CredibilityScore,
    FeedItems,
    ResolvedURL,
)

__all__ = [
    # Search tools
    "WebSearchTool",
    "NewsSearchTool",
    "AcademicSearchTool",
    "SearchResult",
    "SearchResults",
    # Fetch tools
    "FetchPageTool",
    "FetchPDFTool",
    "ExtractLinksTool",
    "ExtractTablesTool",
    "WebPage",
    "PDFDocument",
    "LinkList",
    "TableList",
    # Utility tools
    "CheckRobotsTool",
    "GetArchiveTool",
    "AssessCredibilityTool",
    "FetchRSSTool",
    "ResolveURLTool",
    "RobotsResult",
    "CredibilityScore",
    "FeedItems",
    "ResolvedURL",
]


def get_web_tools() -> list:
    """Get all web namespace tools."""
    return [
        WebSearchTool,
        NewsSearchTool,
        AcademicSearchTool,
        FetchPageTool,
        FetchPDFTool,
        ExtractLinksTool,
        ExtractTablesTool,
        CheckRobotsTool,
        GetArchiveTool,
        AssessCredibilityTool,
        FetchRSSTool,
        ResolveURLTool,
    ]
