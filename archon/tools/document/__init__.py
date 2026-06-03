"""Document processing tools."""

from .parse import (
    ParsePDFTool,
    ParseHTMLTool,
    ParseMarkdownTool,
    ParsedDocument,
    DocumentSection,
)
from .extract import (
    ExtractCitationsTool,
    ExtractFiguresTool,
    ExtractMetadataTool,
    ChunkDocumentTool,
    CitationList,
    Citation,
    FigureList,
    Figure,
    DocumentMetadata,
    ChunkList,
    DocumentChunk,
)
from .analyze import (
    SummarizeChunkTool,
    CompareDocumentsTool,
    FindClaimsTool,
    FindDefinitionsTool,
    Summary,
    DocumentDiff,
    ClaimList,
    Claim,
    DefinitionList,
    Definition,
)

__all__ = [
    # Parse tools
    "ParsePDFTool",
    "ParseHTMLTool",
    "ParseMarkdownTool",
    "ParsedDocument",
    "DocumentSection",
    # Extract tools
    "ExtractCitationsTool",
    "ExtractFiguresTool",
    "ExtractMetadataTool",
    "ChunkDocumentTool",
    "CitationList",
    "Citation",
    "FigureList",
    "Figure",
    "DocumentMetadata",
    "ChunkList",
    "DocumentChunk",
    # Analyze tools
    "SummarizeChunkTool",
    "CompareDocumentsTool",
    "FindClaimsTool",
    "FindDefinitionsTool",
    "Summary",
    "DocumentDiff",
    "ClaimList",
    "Claim",
    "DefinitionList",
    "Definition",
]


def get_document_tools() -> list:
    """Get all document namespace tools."""
    return [
        ParsePDFTool,
        ParseHTMLTool,
        ParseMarkdownTool,
        ExtractCitationsTool,
        ExtractFiguresTool,
        ExtractMetadataTool,
        ChunkDocumentTool,
        SummarizeChunkTool,
        CompareDocumentsTool,
        FindClaimsTool,
        FindDefinitionsTool,
    ]
