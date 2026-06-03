"""Web fetching and content extraction tools."""

from datetime import datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.errors import SourceNotFoundError, ParseError, NetworkError
from ...infrastructure.retry import RetryConfig


class WebPage(ToolOutput):
    """Fetched and parsed web page."""

    url: str = Field(description="Page URL")
    title: str = Field(description="Page title")
    content: str = Field(description="Main text content")
    html: str | None = Field(default=None, description="Raw HTML (if requested)")
    meta_description: str | None = Field(default=None, description="Meta description")
    author: str | None = Field(default=None, description="Author if found")
    published_date: datetime | None = Field(default=None, description="Publication date")
    word_count: int = Field(description="Word count of content")


class PDFDocument(ToolOutput):
    """Fetched PDF document."""

    url: str = Field(description="PDF URL")
    filename: str = Field(description="Filename")
    content: str = Field(description="Extracted text content")
    page_count: int = Field(description="Number of pages")
    metadata: dict[str, Any] = Field(default_factory=dict, description="PDF metadata")


class Link(BaseModel):
    """A link extracted from a page."""

    url: str = Field(description="Link URL")
    text: str = Field(description="Link text")
    is_internal: bool = Field(description="Whether link is internal")


class LinkList(ToolOutput):
    """List of extracted links."""

    source_url: str = Field(description="Source page URL")
    links: list[Link] = Field(description="Extracted links")
    total_count: int = Field(description="Total link count")


class Table(BaseModel):
    """An extracted table."""

    headers: list[str] = Field(description="Column headers")
    rows: list[list[str]] = Field(description="Table rows")
    caption: str | None = Field(default=None, description="Table caption")


class TableList(ToolOutput):
    """List of extracted tables."""

    source_url: str = Field(description="Source page URL")
    tables: list[Table] = Field(description="Extracted tables")


class FetchPageInput(ToolInput):
    """Input for fetching a web page."""

    url: str = Field(description="URL to fetch")
    include_html: bool = Field(default=False, description="Include raw HTML in response")
    timeout: float = Field(default=30.0, description="Request timeout in seconds")


class FetchPageTool(Tool[FetchPageInput, WebPage]):
    """Fetch and parse a web page."""

    namespace = "web"
    name = "fetch_page"
    description = (
        "Fetch a web page and extract its main content. "
        "Returns cleaned text, title, and metadata. "
        "Use when you need to read the content of a specific URL."
    )
    input_type = FetchPageInput
    output_type = WebPage
    retry_config = RetryConfig(max_attempts=3)
    rate_limit_endpoint = "web_fetch"

    async def _execute(self, input_data: FetchPageInput) -> WebPage:
        async with httpx.AsyncClient(
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; Archon/1.0; +https://github.com/archon)"
            },
        ) as client:
            try:
                response = await client.get(
                    input_data.url,
                    timeout=input_data.timeout,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    raise SourceNotFoundError(input_data.url)
                raise NetworkError(input_data.url, e.response.status_code)
            except httpx.RequestError as e:
                raise NetworkError(input_data.url)

            html = response.text
            soup = BeautifulSoup(html, "lxml")

            # Remove script and style elements
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.decompose()

            # Extract title
            title = ""
            if soup.title:
                title = soup.title.string or ""
            elif soup.find("h1"):
                title = soup.find("h1").get_text(strip=True)

            # Extract meta description
            meta_desc = None
            meta_tag = soup.find("meta", attrs={"name": "description"})
            if meta_tag:
                meta_desc = meta_tag.get("content")

            # Extract author
            author = None
            author_meta = soup.find("meta", attrs={"name": "author"})
            if author_meta:
                author = author_meta.get("content")

            # Extract main content
            # Try common content containers
            main_content = None
            for selector in ["article", "main", '[role="main"]', ".content", "#content"]:
                main_content = soup.select_one(selector)
                if main_content:
                    break

            if main_content is None:
                main_content = soup.body or soup

            # Get text
            content = main_content.get_text(separator="\n", strip=True)
            word_count = len(content.split())

            return WebPage(
                url=str(response.url),
                title=title.strip(),
                content=content,
                html=html if input_data.include_html else None,
                meta_description=meta_desc,
                author=author,
                word_count=word_count,
            )


class FetchPDFInput(ToolInput):
    """Input for fetching a PDF."""

    url: str = Field(description="PDF URL to fetch")
    max_pages: int | None = Field(default=None, description="Maximum pages to extract")


class FetchPDFTool(Tool[FetchPDFInput, PDFDocument]):
    """Fetch and parse a PDF document."""

    namespace = "web"
    name = "fetch_pdf"
    description = (
        "Fetch a PDF from a URL and extract its text content. "
        "Use when you need to read a PDF document."
    )
    input_type = FetchPDFInput
    output_type = PDFDocument
    retry_config = RetryConfig(max_attempts=3)
    rate_limit_endpoint = "web_fetch"

    async def _execute(self, input_data: FetchPDFInput) -> PDFDocument:
        import io
        from pypdf import PdfReader

        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                response = await client.get(input_data.url, timeout=60.0)
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    raise SourceNotFoundError(input_data.url)
                raise NetworkError(input_data.url, e.response.status_code)

            # Parse PDF
            try:
                pdf_file = io.BytesIO(response.content)
                reader = PdfReader(pdf_file)

                # Extract metadata
                metadata = {}
                if reader.metadata:
                    for key in ["/Title", "/Author", "/Subject", "/Creator"]:
                        if key in reader.metadata:
                            metadata[key.strip("/")] = reader.metadata[key]

                # Extract text
                pages_to_read = len(reader.pages)
                if input_data.max_pages:
                    pages_to_read = min(pages_to_read, input_data.max_pages)

                content_parts = []
                for i in range(pages_to_read):
                    page = reader.pages[i]
                    text = page.extract_text()
                    if text:
                        content_parts.append(f"--- Page {i + 1} ---\n{text}")

                content = "\n\n".join(content_parts)

                # Get filename from URL
                filename = input_data.url.split("/")[-1].split("?")[0]
                if not filename.endswith(".pdf"):
                    filename = "document.pdf"

                return PDFDocument(
                    url=input_data.url,
                    filename=filename,
                    content=content,
                    page_count=len(reader.pages),
                    metadata=metadata,
                )

            except Exception as e:
                raise ParseError(input_data.url, str(e))


class ExtractLinksInput(ToolInput):
    """Input for link extraction."""

    url: str = Field(description="Page URL to extract links from")
    internal_only: bool = Field(default=False, description="Only return internal links")


class ExtractLinksTool(Tool[ExtractLinksInput, LinkList]):
    """Extract all links from a web page."""

    namespace = "web"
    name = "extract_links"
    description = (
        "Extract all links from a web page. "
        "Use when you need to find related pages or navigate a site."
    )
    input_type = ExtractLinksInput
    output_type = LinkList
    rate_limit_endpoint = "web_fetch"

    async def _execute(self, input_data: ExtractLinksInput) -> LinkList:
        from urllib.parse import urljoin, urlparse

        async with httpx.AsyncClient(follow_redirects=True) as client:
            response = await client.get(input_data.url, timeout=30.0)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "lxml")
            base_domain = urlparse(input_data.url).netloc

            links = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                full_url = urljoin(input_data.url, href)
                parsed = urlparse(full_url)

                # Skip non-http links
                if parsed.scheme not in ("http", "https"):
                    continue

                is_internal = parsed.netloc == base_domain

                if input_data.internal_only and not is_internal:
                    continue

                links.append(
                    Link(
                        url=full_url,
                        text=a.get_text(strip=True)[:200],
                        is_internal=is_internal,
                    )
                )

            # Deduplicate by URL
            seen = set()
            unique_links = []
            for link in links:
                if link.url not in seen:
                    seen.add(link.url)
                    unique_links.append(link)

            return LinkList(
                source_url=input_data.url,
                links=unique_links,
                total_count=len(unique_links),
            )


class ExtractTablesInput(ToolInput):
    """Input for table extraction."""

    url: str = Field(description="Page URL to extract tables from")


class ExtractTablesTool(Tool[ExtractTablesInput, TableList]):
    """Extract tables from a web page."""

    namespace = "web"
    name = "extract_tables"
    description = (
        "Extract all tables from a web page as structured data. "
        "Use when you need tabular data from a page."
    )
    input_type = ExtractTablesInput
    output_type = TableList
    rate_limit_endpoint = "web_fetch"

    async def _execute(self, input_data: ExtractTablesInput) -> TableList:
        async with httpx.AsyncClient(follow_redirects=True) as client:
            response = await client.get(input_data.url, timeout=30.0)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "lxml")

            tables = []
            for table in soup.find_all("table"):
                # Get caption
                caption = None
                caption_elem = table.find("caption")
                if caption_elem:
                    caption = caption_elem.get_text(strip=True)

                # Get headers
                headers = []
                header_row = table.find("thead")
                if header_row:
                    for th in header_row.find_all(["th", "td"]):
                        headers.append(th.get_text(strip=True))
                else:
                    # Try first row
                    first_row = table.find("tr")
                    if first_row:
                        for cell in first_row.find_all(["th", "td"]):
                            headers.append(cell.get_text(strip=True))

                # Get rows
                rows = []
                tbody = table.find("tbody") or table
                for tr in tbody.find_all("tr"):
                    # Skip header row if we already got headers from first row
                    if not header_row and tr == table.find("tr"):
                        continue

                    row = []
                    for td in tr.find_all(["td", "th"]):
                        row.append(td.get_text(strip=True))

                    if row:
                        rows.append(row)

                if headers or rows:
                    tables.append(
                        Table(
                            headers=headers,
                            rows=rows,
                            caption=caption,
                        )
                    )

            return TableList(
                source_url=input_data.url,
                tables=tables,
            )
