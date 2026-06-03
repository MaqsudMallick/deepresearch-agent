"""Web utility tools."""

from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import httpx
import feedparser
from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...infrastructure.retry import RetryConfig


class RobotsResult(ToolOutput):
    """Result of robots.txt check."""

    url: str = Field(description="URL checked")
    allowed: bool = Field(description="Whether fetching is allowed")
    crawl_delay: float | None = Field(default=None, description="Suggested crawl delay")
    rules: list[str] = Field(default_factory=list, description="Relevant rules found")


class CredibilityScore(ToolOutput):
    """Credibility assessment of a source."""

    url: str = Field(description="URL assessed")
    domain: str = Field(description="Domain name")
    score: float = Field(ge=0.0, le=1.0, description="Credibility score (0-1)")
    factors: dict[str, Any] = Field(description="Factors affecting score")
    category: str = Field(description="Source category (news, academic, blog, etc.)")
    notes: list[str] = Field(default_factory=list, description="Additional notes")


class FeedItem(BaseModel):
    """A single RSS/Atom feed item."""

    title: str = Field(description="Item title")
    url: str = Field(description="Item URL")
    summary: str | None = Field(default=None, description="Item summary")
    published: datetime | None = Field(default=None, description="Publication date")
    author: str | None = Field(default=None, description="Author name")


class FeedItems(ToolOutput):
    """RSS/Atom feed items."""

    feed_url: str = Field(description="Feed URL")
    feed_title: str = Field(description="Feed title")
    items: list[FeedItem] = Field(description="Feed items")


class ResolvedURL(ToolOutput):
    """Result of URL resolution."""

    original_url: str = Field(description="Original URL")
    final_url: str = Field(description="Final URL after redirects")
    redirects: list[str] = Field(description="Redirect chain")
    status_code: int = Field(description="Final HTTP status code")


class CheckRobotsInput(ToolInput):
    """Input for robots.txt check."""

    url: str = Field(description="URL to check")
    user_agent: str = Field(default="*", description="User agent to check for")


class CheckRobotsTool(Tool[CheckRobotsInput, RobotsResult]):
    """Check robots.txt for a URL."""

    namespace = "web"
    name = "check_robots"
    description = (
        "Check if a URL can be fetched according to robots.txt. "
        "Use before fetching to respect site policies."
    )
    input_type = CheckRobotsInput
    output_type = RobotsResult

    async def _execute(self, input_data: CheckRobotsInput) -> RobotsResult:
        from urllib.robotparser import RobotFileParser

        parsed = urlparse(input_data.url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(robots_url, timeout=10.0)
                if response.status_code == 404:
                    # No robots.txt means everything allowed
                    return RobotsResult(
                        url=input_data.url,
                        allowed=True,
                        rules=["No robots.txt found - all allowed"],
                    )

                robots_content = response.text
            except Exception:
                return RobotsResult(
                    url=input_data.url,
                    allowed=True,
                    rules=["Could not fetch robots.txt - assuming allowed"],
                )

        # Parse robots.txt
        rp = RobotFileParser()
        rp.parse(robots_content.splitlines())

        allowed = rp.can_fetch(input_data.user_agent, input_data.url)
        crawl_delay = rp.crawl_delay(input_data.user_agent)

        # Extract relevant rules
        rules = []
        for line in robots_content.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rules.append(line)

        return RobotsResult(
            url=input_data.url,
            allowed=allowed,
            crawl_delay=crawl_delay,
            rules=rules[:20],  # Limit rules returned
        )


class GetArchiveInput(ToolInput):
    """Input for archive.org lookup."""

    url: str = Field(description="URL to find in archive")
    timestamp: str | None = Field(
        default=None, description="Preferred timestamp (YYYYMMDD)"
    )


class GetArchiveTool(Tool[GetArchiveInput, ToolOutput]):
    """Get archived version of a page from archive.org."""

    namespace = "web"
    name = "get_archive"
    description = (
        "Get an archived version of a web page from archive.org. "
        "Use when a page is unavailable or you need historical content."
    )
    input_type = GetArchiveInput
    output_type = ToolOutput

    async def _execute(self, input_data: GetArchiveInput) -> ToolOutput:
        from ..web.fetch import FetchPageTool, FetchPageInput, WebPage

        async with httpx.AsyncClient() as client:
            # Check Wayback Machine availability
            response = await client.get(
                "https://archive.org/wayback/available",
                params={"url": input_data.url},
                timeout=15.0,
            )
            response.raise_for_status()
            data = response.json()

            if not data.get("archived_snapshots"):
                return ToolOutput(
                    url=input_data.url,
                    available=False,
                    message="No archived version found",
                )

            closest = data["archived_snapshots"].get("closest", {})
            archive_url = closest.get("url")

            if not archive_url:
                return ToolOutput(
                    url=input_data.url,
                    available=False,
                    message="No archived version found",
                )

            # Fetch the archived page
            fetch_tool = FetchPageTool()
            result = await fetch_tool.execute(FetchPageInput(url=archive_url))

            if result.success and result.data:
                return ToolOutput(
                    url=input_data.url,
                    archive_url=archive_url,
                    timestamp=closest.get("timestamp"),
                    content=result.data.content,
                    title=result.data.title,
                )

            return ToolOutput(
                url=input_data.url,
                available=True,
                archive_url=archive_url,
                error="Could not fetch archived content",
            )


class AssessCredibilityInput(ToolInput):
    """Input for credibility assessment."""

    url: str = Field(description="URL to assess")


class AssessCredibilityTool(Tool[AssessCredibilityInput, CredibilityScore]):
    """Assess the credibility of a source."""

    namespace = "web"
    name = "assess_credibility"
    description = (
        "Assess the credibility of a web source. "
        "Returns a score and factors. Use to evaluate source reliability."
    )
    input_type = AssessCredibilityInput
    output_type = CredibilityScore

    # Known credible domains by category
    ACADEMIC_DOMAINS = {
        "arxiv.org", "scholar.google.com", "pubmed.ncbi.nlm.nih.gov",
        "nature.com", "science.org", "ieee.org", "acm.org",
    }
    NEWS_CREDIBLE = {
        "reuters.com", "apnews.com", "bbc.com", "nytimes.com",
        "washingtonpost.com", "theguardian.com",
    }
    GOVERNMENT_DOMAINS = {".gov", ".edu", ".mil"}

    async def _execute(self, input_data: AssessCredibilityInput) -> CredibilityScore:
        parsed = urlparse(input_data.url)
        domain = parsed.netloc.lower().replace("www.", "")

        factors = {}
        score = 0.5  # Start neutral
        notes = []
        category = "unknown"

        # Check for HTTPS
        if parsed.scheme == "https":
            factors["https"] = True
            score += 0.05
        else:
            factors["https"] = False
            notes.append("Not using HTTPS")

        # Check domain type
        if any(domain.endswith(gov) for gov in self.GOVERNMENT_DOMAINS):
            category = "government/academic"
            score += 0.3
            factors["domain_type"] = "government/academic"
            notes.append("Official government or academic domain")

        elif domain in self.ACADEMIC_DOMAINS:
            category = "academic"
            score += 0.25
            factors["domain_type"] = "academic"
            notes.append("Recognized academic source")

        elif domain in self.NEWS_CREDIBLE:
            category = "news"
            score += 0.2
            factors["domain_type"] = "established_news"
            notes.append("Established news organization")

        elif "wiki" in domain:
            category = "wiki"
            score += 0.1
            factors["domain_type"] = "wiki"
            notes.append("Wiki source - verify with primary sources")

        elif "blog" in domain or "medium.com" in domain:
            category = "blog"
            factors["domain_type"] = "blog"
            notes.append("Blog/opinion platform - verify claims")

        else:
            category = "other"
            factors["domain_type"] = "unknown"
            notes.append("Unknown source type - verify independently")

        # Clamp score
        score = max(0.0, min(1.0, score))

        return CredibilityScore(
            url=input_data.url,
            domain=domain,
            score=score,
            factors=factors,
            category=category,
            notes=notes,
        )


class FetchRSSInput(ToolInput):
    """Input for RSS feed fetching."""

    url: str = Field(description="RSS/Atom feed URL")
    max_items: int = Field(default=20, description="Maximum items to return")


class FetchRSSTool(Tool[FetchRSSInput, FeedItems]):
    """Fetch and parse an RSS/Atom feed."""

    namespace = "web"
    name = "fetch_rss"
    description = (
        "Fetch and parse an RSS or Atom feed. "
        "Use to get recent updates from a source."
    )
    input_type = FetchRSSInput
    output_type = FeedItems
    rate_limit_endpoint = "web_fetch"

    async def _execute(self, input_data: FetchRSSInput) -> FeedItems:
        async with httpx.AsyncClient() as client:
            response = await client.get(input_data.url, timeout=30.0)
            response.raise_for_status()

            feed = feedparser.parse(response.text)

            items = []
            for entry in feed.entries[: input_data.max_items]:
                pub_date = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    try:
                        pub_date = datetime(*entry.published_parsed[:6])
                    except (TypeError, ValueError):
                        pass

                items.append(
                    FeedItem(
                        title=entry.get("title", ""),
                        url=entry.get("link", ""),
                        summary=entry.get("summary", "")[:500] if entry.get("summary") else None,
                        published=pub_date,
                        author=entry.get("author"),
                    )
                )

            return FeedItems(
                feed_url=input_data.url,
                feed_title=feed.feed.get("title", ""),
                items=items,
            )


class ResolveURLInput(ToolInput):
    """Input for URL resolution."""

    url: str = Field(description="URL to resolve")


class ResolveURLTool(Tool[ResolveURLInput, ResolvedURL]):
    """Resolve URL redirects to get final destination."""

    namespace = "web"
    name = "resolve_url"
    description = (
        "Follow URL redirects to get the final destination. "
        "Use to resolve shortened URLs or find canonical URLs."
    )
    input_type = ResolveURLInput
    output_type = ResolvedURL

    async def _execute(self, input_data: ResolveURLInput) -> ResolvedURL:
        redirects = [input_data.url]

        async with httpx.AsyncClient(follow_redirects=False) as client:
            current_url = input_data.url
            max_redirects = 10

            for _ in range(max_redirects):
                response = await client.head(current_url, timeout=10.0)

                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if location:
                        # Handle relative redirects
                        if not location.startswith("http"):
                            parsed = urlparse(current_url)
                            location = f"{parsed.scheme}://{parsed.netloc}{location}"
                        current_url = location
                        redirects.append(current_url)
                    else:
                        break
                else:
                    break

            return ResolvedURL(
                original_url=input_data.url,
                final_url=current_url,
                redirects=redirects,
                status_code=response.status_code,
            )
