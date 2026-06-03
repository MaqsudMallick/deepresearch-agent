"""Document extraction tools."""

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput


class Citation(BaseModel):
    """A citation/reference."""

    raw_text: str = Field(description="Original citation text")
    authors: list[str] = Field(default_factory=list, description="Author names")
    title: str | None = Field(default=None, description="Work title")
    year: int | None = Field(default=None, description="Publication year")
    source: str | None = Field(default=None, description="Journal/publisher/URL")
    doi: str | None = Field(default=None, description="DOI if found")
    citation_type: str = Field(default="unknown", description="Type (article, book, etc.)")


class CitationList(ToolOutput):
    """List of extracted citations."""

    citations: list[Citation] = Field(description="Extracted citations")
    total_count: int = Field(description="Total citations found")


class Figure(BaseModel):
    """A figure/image reference."""

    number: str = Field(description="Figure number/label")
    caption: str = Field(description="Figure caption")
    reference_text: str | None = Field(default=None, description="In-text reference")


class FigureList(ToolOutput):
    """List of extracted figures."""

    figures: list[Figure] = Field(description="Extracted figures")


class DocumentMetadata(ToolOutput):
    """Document metadata."""

    title: str | None = Field(default=None, description="Document title")
    authors: list[str] = Field(default_factory=list, description="Authors")
    abstract: str | None = Field(default=None, description="Abstract")
    keywords: list[str] = Field(default_factory=list, description="Keywords")
    publication_date: datetime | None = Field(default=None, description="Publication date")
    doi: str | None = Field(default=None, description="DOI")
    source: str | None = Field(default=None, description="Source/journal")
    language: str = Field(default="en", description="Document language")


class DocumentChunk(BaseModel):
    """A document chunk for processing."""

    index: int = Field(description="Chunk index")
    content: str = Field(description="Chunk content")
    start_char: int = Field(description="Start character position")
    end_char: int = Field(description="End character position")
    token_estimate: int = Field(description="Estimated token count")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")


class ChunkList(ToolOutput):
    """List of document chunks."""

    chunks: list[DocumentChunk] = Field(description="Document chunks")
    total_chunks: int = Field(description="Total number of chunks")
    source_length: int = Field(description="Original document length")


class ExtractCitationsInput(ToolInput):
    """Input for citation extraction."""

    content: str = Field(description="Document content")
    citation_style: Literal["auto", "apa", "mla", "chicago", "ieee"] = Field(
        default="auto", description="Expected citation style"
    )


class ExtractCitationsTool(Tool[ExtractCitationsInput, CitationList]):
    """Extract citations from document."""

    namespace = "document"
    name = "extract_citations"
    description = (
        "Extract citations and references from a document. "
        "Use to find sources cited in academic or research content."
    )
    input_type = ExtractCitationsInput
    output_type = CitationList

    # Common citation patterns
    YEAR_PATTERN = r"\b(19|20)\d{2}\b"
    DOI_PATTERN = r"10\.\d{4,}/[^\s]+"
    AUTHOR_PATTERN = r"([A-Z][a-z]+(?:,?\s+[A-Z]\.?)+)"

    async def _execute(self, input_data: ExtractCitationsInput) -> CitationList:
        citations = []

        # Look for references section
        ref_section = self._find_references_section(input_data.content)
        if ref_section:
            citations.extend(self._parse_reference_list(ref_section))

        # Look for inline citations
        inline_citations = self._find_inline_citations(input_data.content)
        citations.extend(inline_citations)

        # Deduplicate by similarity
        unique_citations = self._deduplicate(citations)

        return CitationList(
            citations=unique_citations,
            total_count=len(unique_citations),
        )

    def _find_references_section(self, content: str) -> str | None:
        """Find the references/bibliography section."""
        patterns = [
            r"(?i)\n\s*references?\s*\n",
            r"(?i)\n\s*bibliography\s*\n",
            r"(?i)\n\s*works?\s+cited\s*\n",
            r"(?i)\n\s*literature\s+cited\s*\n",
        ]

        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                return content[match.end() :]

        return None

    def _parse_reference_list(self, ref_section: str) -> list[Citation]:
        """Parse a reference list into citations."""
        citations = []

        # Split by common delimiters (numbered list, blank lines, etc.)
        entries = re.split(r"\n\s*\n|\n\s*\[\d+\]|\n\s*\d+\.\s+", ref_section)

        for entry in entries:
            entry = entry.strip()
            if len(entry) < 20:  # Too short to be a citation
                continue

            citation = self._parse_single_citation(entry)
            if citation:
                citations.append(citation)

        return citations

    def _parse_single_citation(self, text: str) -> Citation | None:
        """Parse a single citation entry."""
        if len(text) < 10:
            return None

        # Extract year
        year = None
        year_match = re.search(self.YEAR_PATTERN, text)
        if year_match:
            year = int(year_match.group())

        # Extract DOI
        doi = None
        doi_match = re.search(self.DOI_PATTERN, text)
        if doi_match:
            doi = doi_match.group()

        # Try to extract authors (names before year usually)
        authors = []
        if year_match:
            pre_year = text[: year_match.start()]
            # Look for comma-separated names
            author_matches = re.findall(self.AUTHOR_PATTERN, pre_year)
            authors = author_matches[:5]  # Limit to first 5 authors

        # Try to extract title (often in quotes or after year)
        title = None
        title_match = re.search(r'"([^"]+)"', text)
        if title_match:
            title = title_match.group(1)

        return Citation(
            raw_text=text[:500],  # Limit length
            authors=authors,
            title=title,
            year=year,
            doi=doi,
        )

    def _find_inline_citations(self, content: str) -> list[Citation]:
        """Find inline citations like (Author, 2020) or [1]."""
        citations = []

        # Pattern for (Author, Year) style
        author_year = re.findall(r"\(([A-Z][a-z]+(?:\s+(?:et al\.?|&|and)\s+[A-Z][a-z]+)?),?\s*((?:19|20)\d{2})\)", content)
        for author, year in author_year:
            citations.append(
                Citation(
                    raw_text=f"({author}, {year})",
                    authors=[author],
                    year=int(year),
                )
            )

        return citations

    def _deduplicate(self, citations: list[Citation]) -> list[Citation]:
        """Remove duplicate citations."""
        seen = set()
        unique = []

        for cit in citations:
            key = (
                tuple(cit.authors[:2]) if cit.authors else (),
                cit.year,
                cit.title[:50] if cit.title else "",
            )
            if key not in seen:
                seen.add(key)
                unique.append(cit)

        return unique


class ExtractFiguresInput(ToolInput):
    """Input for figure extraction."""

    content: str = Field(description="Document content")


class ExtractFiguresTool(Tool[ExtractFiguresInput, FigureList]):
    """Extract figure references from document."""

    namespace = "document"
    name = "extract_figures"
    description = (
        "Extract figure references and captions from a document. "
        "Use to find visual elements in research papers."
    )
    input_type = ExtractFiguresInput
    output_type = FigureList

    async def _execute(self, input_data: ExtractFiguresInput) -> FigureList:
        figures = []

        # Pattern for figure captions
        caption_patterns = [
            r"(?i)figure\s+(\d+(?:\.\d+)?)[.:]?\s*(.+?)(?=\n\n|\n[A-Z]|$)",
            r"(?i)fig\.\s*(\d+(?:\.\d+)?)[.:]?\s*(.+?)(?=\n\n|\n[A-Z]|$)",
        ]

        for pattern in caption_patterns:
            for match in re.finditer(pattern, input_data.content, re.DOTALL):
                fig_num = match.group(1)
                caption = match.group(2).strip()[:500]

                figures.append(
                    Figure(
                        number=fig_num,
                        caption=caption,
                    )
                )

        # Find in-text references
        ref_pattern = r"(?i)(?:figure|fig\.?)\s*(\d+(?:\.\d+)?)"
        for match in re.finditer(ref_pattern, input_data.content):
            fig_num = match.group(1)
            # Check if we already have this figure
            if not any(f.number == fig_num for f in figures):
                figures.append(
                    Figure(
                        number=fig_num,
                        caption="",
                        reference_text=match.group(0),
                    )
                )

        return FigureList(figures=figures)


class ExtractMetadataInput(ToolInput):
    """Input for metadata extraction."""

    content: str = Field(description="Document content")
    title_hint: str | None = Field(default=None, description="Known title if available")


class ExtractMetadataTool(Tool[ExtractMetadataInput, DocumentMetadata]):
    """Extract document metadata."""

    namespace = "document"
    name = "extract_metadata"
    description = (
        "Extract metadata (title, authors, abstract) from a document. "
        "Use to get bibliographic information about a paper or article."
    )
    input_type = ExtractMetadataInput
    output_type = DocumentMetadata

    async def _execute(self, input_data: ExtractMetadataInput) -> DocumentMetadata:
        content = input_data.content

        # Extract title (usually first significant line or heading)
        title = input_data.title_hint
        if not title:
            lines = content.strip().split("\n")
            for line in lines[:10]:
                line = line.strip()
                if len(line) > 10 and len(line) < 200:
                    title = line
                    break

        # Extract abstract
        abstract = None
        abstract_match = re.search(
            r"(?i)abstract[:\s]*\n?\s*(.+?)(?=\n\s*\n|\n\s*(?:introduction|keywords|1\.))",
            content,
            re.DOTALL,
        )
        if abstract_match:
            abstract = abstract_match.group(1).strip()[:2000]

        # Extract keywords
        keywords = []
        kw_match = re.search(
            r"(?i)keywords?[:\s]*(.+?)(?=\n\s*\n|\n\s*[A-Z])",
            content,
        )
        if kw_match:
            kw_text = kw_match.group(1)
            keywords = [k.strip() for k in re.split(r"[,;]", kw_text) if k.strip()]

        # Extract DOI
        doi = None
        doi_match = re.search(r"10\.\d{4,}/[^\s]+", content)
        if doi_match:
            doi = doi_match.group()

        # Try to extract authors (challenging without structure)
        authors = []

        return DocumentMetadata(
            title=title,
            authors=authors,
            abstract=abstract,
            keywords=keywords[:10],
            doi=doi,
        )


class ChunkDocumentInput(ToolInput):
    """Input for document chunking."""

    content: str = Field(description="Document content to chunk")
    chunk_size: int = Field(default=1000, description="Target chunk size in tokens")
    overlap: int = Field(default=100, description="Overlap between chunks in tokens")
    respect_sections: bool = Field(
        default=True, description="Try to respect section boundaries"
    )


class ChunkDocumentTool(Tool[ChunkDocumentInput, ChunkList]):
    """Chunk a document for processing."""

    namespace = "document"
    name = "chunk"
    description = (
        "Split a document into smaller chunks for processing. "
        "Use when a document is too large for single-pass analysis."
    )
    input_type = ChunkDocumentInput
    output_type = ChunkList

    # Rough tokens per character (varies by language)
    CHARS_PER_TOKEN = 4

    async def _execute(self, input_data: ChunkDocumentInput) -> ChunkList:
        content = input_data.content
        chunk_chars = input_data.chunk_size * self.CHARS_PER_TOKEN
        overlap_chars = input_data.overlap * self.CHARS_PER_TOKEN

        chunks = []

        if input_data.respect_sections:
            # Split by sections first
            section_pattern = r"\n\s*(?:#{1,6}\s+.+|\d+\.\s+.+|[A-Z][A-Z\s]+)\n"
            sections = re.split(section_pattern, content)

            current_chunk = ""
            current_start = 0
            char_pos = 0

            for section in sections:
                if len(current_chunk) + len(section) <= chunk_chars:
                    current_chunk += section
                else:
                    if current_chunk:
                        chunks.append(
                            DocumentChunk(
                                index=len(chunks),
                                content=current_chunk.strip(),
                                start_char=current_start,
                                end_char=char_pos,
                                token_estimate=len(current_chunk) // self.CHARS_PER_TOKEN,
                            )
                        )
                    current_start = max(0, char_pos - overlap_chars)
                    current_chunk = content[current_start:char_pos] + section

                char_pos += len(section)

            # Last chunk
            if current_chunk:
                chunks.append(
                    DocumentChunk(
                        index=len(chunks),
                        content=current_chunk.strip(),
                        start_char=current_start,
                        end_char=len(content),
                        token_estimate=len(current_chunk) // self.CHARS_PER_TOKEN,
                    )
                )
        else:
            # Simple fixed-size chunking
            pos = 0
            while pos < len(content):
                end = min(pos + chunk_chars, len(content))

                # Try to end at sentence boundary
                if end < len(content):
                    last_period = content.rfind(".", pos, end)
                    if last_period > pos + chunk_chars // 2:
                        end = last_period + 1

                chunk_content = content[pos:end]
                chunks.append(
                    DocumentChunk(
                        index=len(chunks),
                        content=chunk_content.strip(),
                        start_char=pos,
                        end_char=end,
                        token_estimate=len(chunk_content) // self.CHARS_PER_TOKEN,
                    )
                )

                pos = end - overlap_chars

        return ChunkList(
            chunks=chunks,
            total_chunks=len(chunks),
            source_length=len(content),
        )
