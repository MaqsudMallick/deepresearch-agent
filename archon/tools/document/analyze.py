"""Document analysis tools."""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...core.llm import get_default_llm
from ...infrastructure.observability import get_logger

logger = get_logger("document.analyze")


class Summary(ToolOutput):
    """Document or chunk summary."""

    summary: str = Field(description="Summary text")
    key_points: list[str] = Field(default_factory=list, description="Key points")
    word_count: int = Field(description="Summary word count")
    compression_ratio: float = Field(description="Compression ratio (summary/original)")


class DiffItem(BaseModel):
    """A difference between documents."""

    category: str = Field(description="Difference category")
    description: str = Field(description="Description of difference")
    doc1_excerpt: str | None = Field(default=None, description="Excerpt from doc 1")
    doc2_excerpt: str | None = Field(default=None, description="Excerpt from doc 2")


class DocumentDiff(ToolOutput):
    """Comparison of two documents."""

    similarity_score: float = Field(ge=0.0, le=1.0, description="Overall similarity (0-1)")
    differences: list[DiffItem] = Field(description="List of differences")
    common_themes: list[str] = Field(description="Common themes/topics")
    unique_to_doc1: list[str] = Field(description="Points unique to document 1")
    unique_to_doc2: list[str] = Field(description="Points unique to document 2")


class Claim(BaseModel):
    """A factual claim extracted from text."""

    claim: str = Field(description="The claim statement")
    confidence: float = Field(ge=0.0, le=1.0, description="Extraction confidence")
    source_text: str = Field(description="Original source text")
    claim_type: str = Field(description="Type (factual, opinion, prediction, etc.)")
    entities: list[str] = Field(default_factory=list, description="Named entities in claim")


class ClaimList(ToolOutput):
    """List of extracted claims."""

    claims: list[Claim] = Field(description="Extracted claims")
    total_count: int = Field(description="Total claims found")


class Definition(BaseModel):
    """A term definition."""

    term: str = Field(description="Defined term")
    definition: str = Field(description="Definition text")
    context: str | None = Field(default=None, description="Surrounding context")


class DefinitionList(ToolOutput):
    """List of extracted definitions."""

    definitions: list[Definition] = Field(description="Extracted definitions")


class SummarizeChunkInput(ToolInput):
    """Input for chunk summarization."""

    content: str = Field(description="Content to summarize")
    max_length: int = Field(default=200, description="Maximum summary length in words")
    style: Literal["brief", "detailed", "bullets"] = Field(
        default="brief", description="Summary style"
    )


class SummarizeChunkTool(Tool[SummarizeChunkInput, Summary]):
    """Summarize a document chunk using LLM."""

    namespace = "document"
    name = "summarize_chunk"
    description = (
        "Summarize a document chunk or section. "
        "Use to condense long content into key points."
    )
    input_type = SummarizeChunkInput
    output_type = Summary

    async def _execute(self, input_data: SummarizeChunkInput) -> Summary:
        llm = get_default_llm()

        style_prompts = {
            "brief": f"Summarize in {input_data.max_length} words or less:",
            "detailed": f"Provide a detailed summary in {input_data.max_length} words:",
            "bullets": f"Summarize as bullet points ({input_data.max_length} words max):",
        }

        prompt = f"""{style_prompts[input_data.style]}

{input_data.content[:8000]}

Summary:"""

        response = await llm.ainvoke(prompt)
        summary_text = response.content

        # Extract key points if detailed/bullets
        key_points = []
        if input_data.style == "bullets":
            key_points = [
                line.strip().lstrip("-•*")
                for line in summary_text.split("\n")
                if line.strip().startswith(("-", "•", "*"))
            ]

        original_words = len(input_data.content.split())
        summary_words = len(summary_text.split())

        return Summary(
            summary=summary_text,
            key_points=key_points,
            word_count=summary_words,
            compression_ratio=summary_words / max(original_words, 1),
        )


class CompareDocumentsInput(ToolInput):
    """Input for document comparison."""

    document1: str = Field(description="First document content")
    document2: str = Field(description="Second document content")
    focus: str | None = Field(default=None, description="Specific aspect to compare")


class CompareDocumentsTool(Tool[CompareDocumentsInput, DocumentDiff]):
    """Compare two documents for differences and similarities."""

    namespace = "document"
    name = "compare"
    description = (
        "Compare two documents to find similarities and differences. "
        "Use to analyze multiple sources on the same topic."
    )
    input_type = CompareDocumentsInput
    output_type = DocumentDiff

    async def _execute(self, input_data: CompareDocumentsInput) -> DocumentDiff:
        llm = get_default_llm()

        focus_text = f" Focus on: {input_data.focus}" if input_data.focus else ""

        prompt = f"""Compare these two documents and identify:
1. A similarity score (0.0 to 1.0)
2. Key differences
3. Common themes
4. Points unique to each document
{focus_text}

Document 1:
{input_data.document1[:4000]}

Document 2:
{input_data.document2[:4000]}

Provide your analysis in a structured format."""

        response = await llm.ainvoke(prompt)
        analysis = response.content

        # Parse the LLM response (simplified - would use structured output in production)
        # For now, return a basic comparison
        doc1_words = set(input_data.document1.lower().split())
        doc2_words = set(input_data.document2.lower().split())
        common = doc1_words & doc2_words
        similarity = len(common) / max(len(doc1_words | doc2_words), 1)

        return DocumentDiff(
            similarity_score=similarity,
            differences=[
                DiffItem(
                    category="content",
                    description="See LLM analysis for detailed differences",
                )
            ],
            common_themes=["See LLM analysis"],
            unique_to_doc1=[],
            unique_to_doc2=[],
        )


class FindClaimsInput(ToolInput):
    """Input for claim extraction."""

    content: str = Field(description="Document content")
    claim_types: list[str] = Field(
        default=["factual", "statistical", "causal"],
        description="Types of claims to extract",
    )


class FindClaimsTool(Tool[FindClaimsInput, ClaimList]):
    """Extract factual claims from text."""

    namespace = "document"
    name = "find_claims"
    description = (
        "Extract factual claims and assertions from text. "
        "Use to identify statements that can be fact-checked."
    )
    input_type = FindClaimsInput
    output_type = ClaimList

    # Patterns for different claim types
    CLAIM_PATTERNS = {
        "statistical": r"(\d+(?:\.\d+)?%|\d+(?:,\d{3})*(?:\.\d+)?)\s+(?:of|percent|increase|decrease)",
        "causal": r"(?:because|causes?|leads?\s+to|results?\s+in|due\s+to)",
        "comparative": r"(?:more|less|greater|fewer|higher|lower)\s+than",
        "temporal": r"(?:since|before|after|during|in\s+\d{4})",
    }

    async def _execute(self, input_data: FindClaimsInput) -> ClaimList:
        claims = []

        # Split into sentences
        sentences = re.split(r"[.!?]+", input_data.content)

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue

            claim_type = "factual"
            confidence = 0.5

            # Check for specific claim patterns
            for ctype, pattern in self.CLAIM_PATTERNS.items():
                if ctype in input_data.claim_types:
                    if re.search(pattern, sentence, re.IGNORECASE):
                        claim_type = ctype
                        confidence = 0.7
                        break

            # Check for assertion indicators
            if re.search(r"(?:is|are|was|were|has|have)\s+(?:a|an|the)", sentence):
                confidence += 0.1

            # Check for hedging (reduces confidence)
            if re.search(r"(?:may|might|could|possibly|perhaps|likely)", sentence, re.IGNORECASE):
                confidence -= 0.2

            # Extract named entities (simplified)
            entities = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", sentence)

            if confidence >= 0.4:
                claims.append(
                    Claim(
                        claim=sentence,
                        confidence=min(max(confidence, 0.0), 1.0),
                        source_text=sentence,
                        claim_type=claim_type,
                        entities=entities[:5],
                    )
                )

        # Sort by confidence
        claims.sort(key=lambda c: c.confidence, reverse=True)

        return ClaimList(
            claims=claims[:50],  # Limit results
            total_count=len(claims),
        )


class FindDefinitionsInput(ToolInput):
    """Input for definition extraction."""

    content: str = Field(description="Document content")
    terms: list[str] | None = Field(
        default=None, description="Specific terms to find definitions for"
    )


class FindDefinitionsTool(Tool[FindDefinitionsInput, DefinitionList]):
    """Extract term definitions from text."""

    namespace = "document"
    name = "find_definitions"
    description = (
        "Extract definitions of terms from text. "
        "Use to build a glossary or understand technical terms."
    )
    input_type = FindDefinitionsInput
    output_type = DefinitionList

    # Patterns for definitions
    DEFINITION_PATTERNS = [
        r"([A-Z][a-zA-Z\s]+)\s+is\s+defined\s+as\s+([^.]+)",
        r"([A-Z][a-zA-Z\s]+)\s+refers\s+to\s+([^.]+)",
        r"([A-Z][a-zA-Z\s]+)\s+means\s+([^.]+)",
        r"([A-Z][a-zA-Z\s]+),?\s+(?:which|that)\s+is\s+([^.]+)",
        r'"([^"]+)"\s+(?:is|means|refers to)\s+([^.]+)',
        r"([A-Z][a-zA-Z\s]+)\s*[:\-–]\s+([^.]+(?:\.(?!\s+[A-Z]))?)",
    ]

    async def _execute(self, input_data: FindDefinitionsInput) -> DefinitionList:
        definitions = []

        for pattern in self.DEFINITION_PATTERNS:
            for match in re.finditer(pattern, input_data.content):
                term = match.group(1).strip()
                definition = match.group(2).strip()

                # Filter if specific terms requested
                if input_data.terms:
                    if not any(t.lower() in term.lower() for t in input_data.terms):
                        continue

                # Get surrounding context
                start = max(0, match.start() - 100)
                end = min(len(input_data.content), match.end() + 100)
                context = input_data.content[start:end]

                definitions.append(
                    Definition(
                        term=term,
                        definition=definition[:500],
                        context=context,
                    )
                )

        # Deduplicate by term
        seen_terms = set()
        unique_defs = []
        for d in definitions:
            if d.term.lower() not in seen_terms:
                seen_terms.add(d.term.lower())
                unique_defs.append(d)

        return DefinitionList(definitions=unique_defs)
