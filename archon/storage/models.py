"""Shared Pydantic models for storage and tools."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Fact(BaseModel):
    """A stored fact."""

    id: str = Field(description="Unique fact ID")
    claim: str = Field(description="The factual claim")
    source_url: str | None = Field(default=None, description="Source URL")
    source_title: str | None = Field(default=None, description="Source title")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    created_at: datetime = Field(description="When fact was stored")
    tags: list[str] = Field(default_factory=list, description="Tags for categorization")
    metadata: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    """An entity in the knowledge graph."""

    id: str = Field(description="Unique entity ID")
    name: str = Field(description="Entity name")
    entity_type: str = Field(description="Entity type (person, organization, concept, etc.)")
    description: str | None = Field(default=None, description="Entity description")
    properties: dict[str, Any] = Field(default_factory=dict, description="Entity properties")
    aliases: list[str] = Field(default_factory=list, description="Alternative names")
    created_at: datetime = Field(description="Creation timestamp")
    source_urls: list[str] = Field(default_factory=list, description="Source URLs")


class Relation(BaseModel):
    """A relation between entities."""

    id: str = Field(description="Relation ID")
    source_id: str = Field(description="Source entity ID")
    target_id: str = Field(description="Target entity ID")
    relation_type: str = Field(description="Relation type (e.g., 'works_for', 'located_in')")
    properties: dict[str, Any] = Field(default_factory=dict, description="Relation properties")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    source_url: str | None = Field(default=None, description="Source URL")
