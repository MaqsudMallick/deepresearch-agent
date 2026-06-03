"""Document parsing tools."""

import io
import re
from typing import Any

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.errors import ParseError


class DocumentSection(BaseModel):
    """A section within a document."""

    title: str = Field(description="Section title/heading")
    level: int = Field(description="Heading level (1-6)")
    content: str = Field(description="Section content")
    start_index: int = Field(description="Start position in full content")


class ParsedDocument(ToolOutput):
    """A parsed document with structure."""

    title: str = Field(description="Document title")
    content: str = Field(description="Full text content")
    sections: list[DocumentSection] = Field(
        default_factory=list, description="Document sections"
    )
    word_count: int = Field(description="Total word count")
    source_type: str = Field(description="Source format (pdf, html, markdown)")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ParsePDFInput(ToolInput):
    """Input for PDF parsing."""

    content: str = Field(description="PDF content (base64 encoded) or file path")
    extract_structure: bool = Field(
        default=True, description="Try to extract document structure"
    )


class ParsePDFTool(Tool[ParsePDFInput, ParsedDocument]):
    """Parse a PDF document."""

    namespace = "document"
    name = "parse_pdf"
    description = (
        "Parse a PDF document and extract its text and structure. "
        "Use after fetching a PDF to get its content."
    )
    input_type = ParsePDFInput
    output_type = ParsedDocument

    async def _execute(self, input_data: ParsePDFInput) -> ParsedDocument:
        from pypdf import PdfReader
        import base64

        try:
            # Handle base64 encoded content
            if input_data.content.startswith("JVBERi"):  # PDF magic bytes in base64
                pdf_bytes = base64.b64decode(input_data.content)
                pdf_file = io.BytesIO(pdf_bytes)
            elif input_data.content.startswith("%PDF"):
                # Raw PDF content
                pdf_file = io.BytesIO(input_data.content.encode("latin-1"))
            else:
                # Assume it's already text content from a fetched PDF
                return ParsedDocument(
                    title="Parsed Document",
                    content=input_data.content,
                    sections=[],
                    word_count=len(input_data.content.split()),
                    source_type="pdf",
                )

            reader = PdfReader(pdf_file)

            # Extract metadata
            metadata = {}
            if reader.metadata:
                for key in ["/Title", "/Author", "/Subject", "/Creator", "/CreationDate"]:
                    if key in reader.metadata:
                        metadata[key.strip("/")] = str(reader.metadata[key])

            # Extract text from all pages
            content_parts = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    content_parts.append(text)

            content = "\n\n".join(content_parts)

            # Try to extract sections based on font size or patterns
            sections = []
            if input_data.extract_structure:
                sections = self._extract_sections(content)

            title = metadata.get("Title", "")
            if not title and sections:
                title = sections[0].title

            return ParsedDocument(
                title=title,
                content=content,
                sections=sections,
                word_count=len(content.split()),
                source_type="pdf",
                metadata=metadata,
            )

        except Exception as e:
            raise ParseError("PDF", str(e))

    def _extract_sections(self, content: str) -> list[DocumentSection]:
        """Extract sections from text content using heuristics."""
        sections = []

        # Look for common heading patterns
        # Pattern: All caps line, numbered sections, etc.
        lines = content.split("\n")

        current_section = None
        current_content = []
        current_start = 0
        char_pos = 0

        for line in lines:
            stripped = line.strip()
            is_heading = False
            level = 1

            # Check for numbered headings (1., 1.1, etc.)
            if re.match(r"^\d+(\.\d+)*\.?\s+\w", stripped):
                is_heading = True
                level = stripped.count(".") + 1

            # Check for all-caps headings
            elif (
                stripped.isupper()
                and len(stripped) > 3
                and len(stripped) < 100
                and not stripped.endswith(".")
            ):
                is_heading = True

            # Check for markdown-style headings
            elif stripped.startswith("#"):
                is_heading = True
                level = len(stripped) - len(stripped.lstrip("#"))

            if is_heading:
                # Save previous section
                if current_section:
                    current_section.content = "\n".join(current_content).strip()
                    if current_section.content:
                        sections.append(current_section)

                current_section = DocumentSection(
                    title=stripped.lstrip("#").strip(),
                    level=min(level, 6),
                    content="",
                    start_index=char_pos,
                )
                current_content = []
            else:
                current_content.append(line)

            char_pos += len(line) + 1

        # Save last section
        if current_section:
            current_section.content = "\n".join(current_content).strip()
            if current_section.content:
                sections.append(current_section)

        return sections


class ParseHTMLInput(ToolInput):
    """Input for HTML parsing."""

    html: str = Field(description="HTML content to parse")
    preserve_links: bool = Field(default=False, description="Keep link URLs in output")


class ParseHTMLTool(Tool[ParseHTMLInput, ParsedDocument]):
    """Parse HTML to structured document."""

    namespace = "document"
    name = "parse_html"
    description = (
        "Parse HTML content and extract clean text with structure. "
        "Use to process fetched web pages."
    )
    input_type = ParseHTMLInput
    output_type = ParsedDocument

    async def _execute(self, input_data: ParseHTMLInput) -> ParsedDocument:
        soup = BeautifulSoup(input_data.html, "lxml")

        # Remove unwanted elements
        for element in soup(["script", "style", "nav", "footer", "aside", "iframe"]):
            element.decompose()

        # Extract title
        title = ""
        if soup.title:
            title = soup.title.string or ""
        elif soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)

        # Extract sections from headings
        sections = []
        for level in range(1, 7):
            for heading in soup.find_all(f"h{level}"):
                heading_text = heading.get_text(strip=True)

                # Get content until next heading
                content_parts = []
                for sibling in heading.find_next_siblings():
                    if sibling.name and sibling.name.startswith("h"):
                        break
                    text = sibling.get_text(strip=True)
                    if text:
                        content_parts.append(text)

                sections.append(
                    DocumentSection(
                        title=heading_text,
                        level=level,
                        content="\n".join(content_parts),
                        start_index=0,
                    )
                )

        # Get full text content
        if input_data.preserve_links:
            # Replace links with markdown-style
            for a in soup.find_all("a", href=True):
                a.replace_with(f"[{a.get_text()}]({a['href']})")

        content = soup.get_text(separator="\n", strip=True)

        # Extract metadata
        metadata = {}
        for meta in soup.find_all("meta"):
            name = meta.get("name") or meta.get("property", "")
            content_val = meta.get("content", "")
            if name and content_val:
                metadata[name] = content_val

        return ParsedDocument(
            title=title.strip(),
            content=content,
            sections=sections,
            word_count=len(content.split()),
            source_type="html",
            metadata=metadata,
        )


class ParseMarkdownInput(ToolInput):
    """Input for Markdown parsing."""

    markdown: str = Field(description="Markdown content to parse")


class ParseMarkdownTool(Tool[ParseMarkdownInput, ParsedDocument]):
    """Parse Markdown to structured document."""

    namespace = "document"
    name = "parse_markdown"
    description = (
        "Parse Markdown content and extract structure. "
        "Use to process markdown files or documentation."
    )
    input_type = ParseMarkdownInput
    output_type = ParsedDocument

    async def _execute(self, input_data: ParseMarkdownInput) -> ParsedDocument:
        import markdown
        from markdown.extensions.toc import TocExtension

        # Convert to HTML first for consistent parsing
        md = markdown.Markdown(extensions=["toc", "tables", "fenced_code"])
        html = md.convert(input_data.markdown)

        # Parse HTML
        soup = BeautifulSoup(html, "lxml")

        # Extract title from first h1 or first line
        title = ""
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)
        else:
            first_line = input_data.markdown.strip().split("\n")[0]
            if first_line.startswith("#"):
                title = first_line.lstrip("#").strip()

        # Extract sections from headings
        sections = []
        lines = input_data.markdown.split("\n")
        current_section = None
        current_content = []
        char_pos = 0

        for line in lines:
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

            if heading_match:
                # Save previous section
                if current_section:
                    current_section.content = "\n".join(current_content).strip()
                    sections.append(current_section)

                level = len(heading_match.group(1))
                heading_text = heading_match.group(2)

                current_section = DocumentSection(
                    title=heading_text,
                    level=level,
                    content="",
                    start_index=char_pos,
                )
                current_content = []
            else:
                current_content.append(line)

            char_pos += len(line) + 1

        # Save last section
        if current_section:
            current_section.content = "\n".join(current_content).strip()
            sections.append(current_section)

        # Get plain text content
        content = soup.get_text(separator="\n", strip=True)

        return ParsedDocument(
            title=title,
            content=content,
            sections=sections,
            word_count=len(content.split()),
            source_type="markdown",
        )
