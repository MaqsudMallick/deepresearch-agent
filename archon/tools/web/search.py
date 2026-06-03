"""Web search tools."""

from datetime import datetime
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.config import get_settings
from ...infrastructure.errors import ToolError, RateLimitError
from ...infrastructure.retry import RetryConfig


class SearchResult(BaseModel):
    """A single search result."""

    title: str = Field(description="Page title")
    url: str = Field(description="Page URL")
    snippet: str = Field(description="Result snippet/description")
    source: str | None = Field(default=None, description="Source domain")
    published_date: datetime | None = Field(default=None, description="Publication date")


class SearchResults(ToolOutput):
    """Search results output."""

    query: str = Field(description="Original search query")
    results: list[SearchResult] = Field(description="List of search results")
    total_results: int | None = Field(default=None, description="Total results available")
    search_engine: str = Field(description="Search engine used")


class WebSearchInput(ToolInput):
    """Input for web search."""

    query: str = Field(description="Search query")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum results to return")
    region: str | None = Field(default=None, description="Region code (e.g., 'us', 'uk')")


class WebSearchTool(Tool[WebSearchInput, SearchResults]):
    """Search the web using a search API."""

    namespace = "web"
    name = "search"
    description = (
        "Search the web for information. Returns titles, URLs, and snippets. "
        "Use when you need to find web pages about a topic."
    )
    input_type = WebSearchInput
    output_type = SearchResults
    retry_config = RetryConfig(max_attempts=3)
    rate_limit_endpoint = "brave_search"

    async def _execute(self, input_data: WebSearchInput) -> SearchResults:
        settings = get_settings()

        # Try Brave Search API first, fall back to mock
        if settings.brave_api_key:
            return await self._search_brave(input_data, settings.brave_api_key)
        elif settings.serpapi_api_key:
            return await self._search_serpapi(input_data, settings.serpapi_api_key)
        else:
            return await self._search_mock(input_data)

    async def _search_brave(
        self, input_data: WebSearchInput, api_key: str
    ) -> SearchResults:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={
                    "q": input_data.query,
                    "count": input_data.max_results,
                    "country": input_data.region or "us",
                },
                headers={"X-Subscription-Token": api_key},
                timeout=30.0,
            )

            if response.status_code == 429:
                raise RateLimitError("brave_search", retry_after=60.0)

            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("web", {}).get("results", []):
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("description", ""),
                        source=item.get("profile", {}).get("name"),
                    )
                )

            return SearchResults(
                query=input_data.query,
                results=results,
                total_results=data.get("web", {}).get("total_count"),
                search_engine="brave",
            )

    async def _search_serpapi(
        self, input_data: WebSearchInput, api_key: str
    ) -> SearchResults:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://serpapi.com/search",
                params={
                    "q": input_data.query,
                    "num": input_data.max_results,
                    "api_key": api_key,
                    "engine": "google",
                },
                timeout=30.0,
            )

            if response.status_code == 429:
                raise RateLimitError("serpapi", retry_after=60.0)

            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("organic_results", []):
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("link", ""),
                        snippet=item.get("snippet", ""),
                        source=item.get("source"),
                    )
                )

            return SearchResults(
                query=input_data.query,
                results=results,
                total_results=None,
                search_engine="google",
            )

    async def _search_mock(self, input_data: WebSearchInput) -> SearchResults:
        """Return empty results when no API keys configured."""
        return SearchResults(
            query=input_data.query,
            results=[
                SearchResult(
                    title="No web search API configured",
                    url="",
                    snippet="Web search requires BRAVE_API_KEY or SERPAPI_API_KEY. Use web.search_academic for arXiv papers instead.",
                    source="system",
                )
            ],
            total_results=0,
            search_engine="none",
        )


class NewsSearchInput(ToolInput):
    """Input for news search."""

    query: str = Field(description="Search query")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum results")
    freshness: Literal["day", "week", "month"] = Field(
        default="week", description="How recent the news should be"
    )


class NewsSearchTool(Tool[NewsSearchInput, SearchResults]):
    """Search for recent news articles."""

    namespace = "web"
    name = "search_news"
    description = (
        "Search for recent news articles on a topic. "
        "Use when you need current events or recent developments."
    )
    input_type = NewsSearchInput
    output_type = SearchResults
    retry_config = RetryConfig(max_attempts=3)
    rate_limit_endpoint = "brave_search"

    async def _execute(self, input_data: NewsSearchInput) -> SearchResults:
        settings = get_settings()

        if settings.brave_api_key:
            return await self._search_brave_news(input_data, settings.brave_api_key)
        else:
            return await self._search_mock(input_data)

    async def _search_brave_news(
        self, input_data: NewsSearchInput, api_key: str
    ) -> SearchResults:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/news/search",
                params={
                    "q": input_data.query,
                    "count": input_data.max_results,
                    "freshness": input_data.freshness,
                },
                headers={"X-Subscription-Token": api_key},
                timeout=30.0,
            )

            if response.status_code == 429:
                raise RateLimitError("brave_search", retry_after=60.0)

            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                pub_date = None
                if "age" in item:
                    # Parse relative age to datetime
                    pass
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("description", ""),
                        source=item.get("source"),
                        published_date=pub_date,
                    )
                )

            return SearchResults(
                query=input_data.query,
                results=results,
                search_engine="brave_news",
            )

    async def _search_mock(self, input_data: NewsSearchInput) -> SearchResults:
        return SearchResults(
            query=input_data.query,
            results=[
                SearchResult(
                    title="No news search API configured",
                    url="",
                    snippet="News search requires BRAVE_API_KEY. Use web.search_academic for arXiv papers instead.",
                    source="system",
                )
            ],
            search_engine="none",
        )


class AcademicSearchInput(ToolInput):
    """Input for academic search."""

    query: str = Field(description="Search query")
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum results")
    year_from: int | None = Field(default=None, description="Filter by year (from)")
    year_to: int | None = Field(default=None, description="Filter by year (to)")


class AcademicSearchTool(Tool[AcademicSearchInput, SearchResults]):
    """Search academic papers and preprints."""

    namespace = "web"
    name = "search_academic"
    description = (
        "Search academic papers on arXiv and other sources. "
        "Use when you need peer-reviewed or scientific information."
    )
    input_type = AcademicSearchInput
    output_type = SearchResults
    retry_config = RetryConfig(max_attempts=3)
    rate_limit_endpoint = "arxiv"

    async def _execute(self, input_data: AcademicSearchInput) -> SearchResults:
        # Search arXiv API
        return await self._search_arxiv(input_data)

    async def _search_arxiv(self, input_data: AcademicSearchInput) -> SearchResults:
        import xml.etree.ElementTree as ET

        async with httpx.AsyncClient() as client:
            # Build query
            query = input_data.query.replace(" ", "+")

            response = await client.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": f"all:{query}",
                    "start": 0,
                    "max_results": input_data.max_results,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
                timeout=30.0,
            )

            response.raise_for_status()

            # Parse Atom feed
            root = ET.fromstring(response.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            results = []
            for entry in root.findall("atom:entry", ns):
                title_elem = entry.find("atom:title", ns)
                summary_elem = entry.find("atom:summary", ns)
                published_elem = entry.find("atom:published", ns)

                # Get PDF link
                url = ""
                for link in entry.findall("atom:link", ns):
                    if link.get("title") == "pdf":
                        url = link.get("href", "")
                        break
                    elif link.get("type") == "text/html":
                        url = link.get("href", "")

                pub_date = None
                if published_elem is not None and published_elem.text:
                    try:
                        pub_date = datetime.fromisoformat(
                            published_elem.text.replace("Z", "+00:00")
                        )
                    except ValueError:
                        pass

                results.append(
                    SearchResult(
                        title=title_elem.text.strip() if title_elem is not None else "",
                        url=url,
                        snippet=(
                            summary_elem.text.strip()[:500]
                            if summary_elem is not None
                            else ""
                        ),
                        source="arXiv",
                        published_date=pub_date,
                    )
                )

            return SearchResults(
                query=input_data.query,
                results=results,
                search_engine="arxiv",
            )
