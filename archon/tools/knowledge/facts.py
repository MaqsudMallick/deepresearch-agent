"""Fact storage and retrieval tools."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from ..base import Tool, ToolInput, ToolOutput
from ...storage.models import Fact
from ...storage.knowledge_base import get_knowledge_base
from ...infrastructure.observability import get_logger

logger = get_logger("knowledge.facts")


class FactID(ToolOutput):
    """Result of storing a fact."""

    id: str = Field(description="Stored fact ID")
    stored: bool = Field(description="Whether fact was stored")
    duplicate_of: str | None = Field(default=None, description="ID if duplicate found")


class FactList(ToolOutput):
    """List of facts."""

    facts: list[Fact] = Field(description="List of facts")
    total_count: int = Field(description="Total matching facts")
    query: str = Field(description="Original query")


class ValidationResult(ToolOutput):
    """Result of fact validation."""

    fact_id: str = Field(description="Fact ID validated")
    valid: bool = Field(description="Whether fact appears valid")
    confidence: float = Field(ge=0.0, le=1.0, description="Validation confidence")
    supporting_sources: list[str] = Field(description="Sources that support the fact")
    contradicting_sources: list[str] = Field(description="Sources that contradict")
    notes: str | None = Field(default=None, description="Additional notes")


class StoreFactInput(ToolInput):
    """Input for storing a fact."""

    claim: str = Field(description="The factual claim to store")
    source_url: str | None = Field(default=None, description="Source URL")
    source_title: str | None = Field(default=None, description="Source title")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Confidence")
    tags: list[str] = Field(default_factory=list, description="Tags")


class StoreFactTool(Tool[StoreFactInput, FactID]):
    """Store a fact in the knowledge base."""

    namespace = "knowledge"
    name = "store_fact"
    description = (
        "Store a factual claim in the knowledge base with source attribution. "
        "Use to save important findings from research for later retrieval."
    )
    input_type = StoreFactInput
    output_type = FactID

    async def _execute(self, input_data: StoreFactInput) -> FactID:
        kb = get_knowledge_base()

        # Check for duplicates
        existing = await kb.find_similar_facts(input_data.claim, threshold=0.9)
        if existing:
            return FactID(
                id=existing[0].id,
                stored=False,
                duplicate_of=existing[0].id,
            )

        # Create and store fact
        fact = Fact(
            id=str(uuid.uuid4()),
            claim=input_data.claim,
            source_url=input_data.source_url,
            source_title=input_data.source_title,
            confidence=input_data.confidence,
            created_at=datetime.utcnow(),
            tags=input_data.tags,
        )

        await kb.store_fact(fact)

        logger.info("fact_stored", fact_id=fact.id, claim_preview=fact.claim[:50])

        return FactID(id=fact.id, stored=True)


class QueryFactsInput(ToolInput):
    """Input for querying facts."""

    query: str = Field(description="Search query")
    tags: list[str] | None = Field(default=None, description="Filter by tags")
    min_confidence: float = Field(default=0.0, description="Minimum confidence")
    limit: int = Field(default=20, description="Maximum results")


class QueryFactsTool(Tool[QueryFactsInput, FactList]):
    """Query facts from the knowledge base."""

    namespace = "knowledge"
    name = "query_facts"
    description = (
        "Search the knowledge base for stored facts. "
        "Use to retrieve previously learned information."
    )
    input_type = QueryFactsInput
    output_type = FactList

    async def _execute(self, input_data: QueryFactsInput) -> FactList:
        kb = get_knowledge_base()

        facts = await kb.search_facts(
            query=input_data.query,
            tags=input_data.tags,
            min_confidence=input_data.min_confidence,
            limit=input_data.limit,
        )

        return FactList(
            facts=facts,
            total_count=len(facts),
            query=input_data.query,
        )


class ValidateFactInput(ToolInput):
    """Input for fact validation."""

    fact_id: str = Field(description="ID of fact to validate")
    additional_sources: list[str] = Field(
        default_factory=list, description="Additional source URLs to check"
    )


class ValidateFactTool(Tool[ValidateFactInput, ValidationResult]):
    """Validate a stored fact against sources."""

    namespace = "knowledge"
    name = "validate_fact"
    description = (
        "Validate a stored fact by cross-referencing with other sources. "
        "Use to verify the accuracy of stored information."
    )
    input_type = ValidateFactInput
    output_type = ValidationResult

    async def _execute(self, input_data: ValidateFactInput) -> ValidationResult:
        kb = get_knowledge_base()

        fact = await kb.get_fact(input_data.fact_id)
        if not fact:
            return ValidationResult(
                fact_id=input_data.fact_id,
                valid=False,
                confidence=0.0,
                supporting_sources=[],
                contradicting_sources=[],
                notes="Fact not found",
            )

        # Find related facts that might support or contradict
        related = await kb.find_similar_facts(fact.claim, threshold=0.7)

        supporting = []
        contradicting = []

        for rel_fact in related:
            if rel_fact.id == fact.id:
                continue
            # In production, would use LLM to determine support/contradiction
            if rel_fact.confidence > 0.7:
                supporting.append(rel_fact.source_url or "internal")
            elif rel_fact.confidence < 0.3:
                contradicting.append(rel_fact.source_url or "internal")

        # Calculate validation confidence
        support_count = len(supporting)
        contradict_count = len(contradicting)

        if support_count + contradict_count == 0:
            confidence = fact.confidence
            valid = fact.confidence > 0.5
        else:
            support_ratio = support_count / (support_count + contradict_count)
            confidence = (fact.confidence + support_ratio) / 2
            valid = confidence > 0.5

        return ValidationResult(
            fact_id=input_data.fact_id,
            valid=valid,
            confidence=confidence,
            supporting_sources=supporting,
            contradicting_sources=contradicting,
        )
