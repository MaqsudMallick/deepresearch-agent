"""Entity and relation management tools."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from ..base import Tool, ToolInput, ToolOutput
from ...storage.models import Entity, Relation
from ...storage.knowledge_base import get_knowledge_base
from ...infrastructure.observability import get_logger

logger = get_logger("knowledge.entities")


class EntityID(ToolOutput):
    """Result of entity creation."""

    id: str = Field(description="Entity ID")
    created: bool = Field(description="Whether entity was newly created")
    existing_id: str | None = Field(default=None, description="Existing entity ID if merged")


class EntityList(ToolOutput):
    """List of entities."""

    entities: list[Entity] = Field(description="List of entities")
    total_count: int = Field(description="Total count")


class RelationID(ToolOutput):
    """Result of relation creation."""

    id: str = Field(description="Relation ID")
    created: bool = Field(description="Whether relation was created")


class CreateEntityInput(ToolInput):
    """Input for entity creation."""

    name: str = Field(description="Entity name")
    entity_type: str = Field(description="Entity type")
    description: str | None = Field(default=None, description="Description")
    properties: dict[str, Any] = Field(default_factory=dict, description="Properties")
    aliases: list[str] = Field(default_factory=list, description="Aliases")
    source_url: str | None = Field(default=None, description="Source URL")


class CreateEntityTool(Tool[CreateEntityInput, EntityID]):
    """Create an entity in the knowledge graph."""

    namespace = "knowledge"
    name = "create_entity"
    description = (
        "Create an entity (person, organization, concept, etc.) in the knowledge graph. "
        "Use to track important subjects discovered during research."
    )
    input_type = CreateEntityInput
    output_type = EntityID

    async def _execute(self, input_data: CreateEntityInput) -> EntityID:
        kb = get_knowledge_base()

        # Check for existing entity
        existing = await kb.find_entity_by_name(input_data.name, input_data.entity_type)
        if existing:
            return EntityID(
                id=existing.id,
                created=False,
                existing_id=existing.id,
            )

        entity = Entity(
            id=str(uuid.uuid4()),
            name=input_data.name,
            entity_type=input_data.entity_type,
            description=input_data.description,
            properties=input_data.properties,
            aliases=input_data.aliases,
            created_at=datetime.utcnow(),
            source_urls=[input_data.source_url] if input_data.source_url else [],
        )

        await kb.store_entity(entity)

        logger.info(
            "entity_created",
            entity_id=entity.id,
            name=entity.name,
            type=entity.entity_type,
        )

        return EntityID(id=entity.id, created=True)


class CreateRelationInput(ToolInput):
    """Input for relation creation."""

    source_id: str = Field(description="Source entity ID")
    target_id: str = Field(description="Target entity ID")
    relation_type: str = Field(description="Relation type")
    properties: dict[str, Any] = Field(default_factory=dict, description="Properties")
    confidence: float = Field(default=0.8, description="Confidence")
    source_url: str | None = Field(default=None, description="Source URL")


class CreateRelationTool(Tool[CreateRelationInput, RelationID]):
    """Create a relation between entities."""

    namespace = "knowledge"
    name = "create_relation"
    description = (
        "Create a relation between two entities in the knowledge graph. "
        "Use to capture relationships discovered during research."
    )
    input_type = CreateRelationInput
    output_type = RelationID

    async def _execute(self, input_data: CreateRelationInput) -> RelationID:
        kb = get_knowledge_base()

        # Check entities exist
        source = await kb.get_entity(input_data.source_id)
        target = await kb.get_entity(input_data.target_id)

        if not source or not target:
            return RelationID(id="", created=False)

        # Check for existing relation
        existing = await kb.find_relation(
            input_data.source_id,
            input_data.target_id,
            input_data.relation_type,
        )
        if existing:
            return RelationID(id=existing.id, created=False)

        relation = Relation(
            id=str(uuid.uuid4()),
            source_id=input_data.source_id,
            target_id=input_data.target_id,
            relation_type=input_data.relation_type,
            properties=input_data.properties,
            confidence=input_data.confidence,
            source_url=input_data.source_url,
        )

        await kb.store_relation(relation)

        logger.info(
            "relation_created",
            relation_id=relation.id,
            type=relation.relation_type,
        )

        return RelationID(id=relation.id, created=True)


class SearchEntitiesInput(ToolInput):
    """Input for entity search."""

    query: str = Field(description="Search query")
    entity_type: str | None = Field(default=None, description="Filter by type")
    limit: int = Field(default=20, description="Maximum results")


class SearchEntitiesTool(Tool[SearchEntitiesInput, EntityList]):
    """Search for entities in the knowledge graph."""

    namespace = "knowledge"
    name = "search_entities"
    description = (
        "Search for entities by name or properties. "
        "Use to find previously recorded entities."
    )
    input_type = SearchEntitiesInput
    output_type = EntityList

    async def _execute(self, input_data: SearchEntitiesInput) -> EntityList:
        kb = get_knowledge_base()

        entities = await kb.search_entities(
            query=input_data.query,
            entity_type=input_data.entity_type,
            limit=input_data.limit,
        )

        return EntityList(
            entities=entities,
            total_count=len(entities),
        )


class GetEntityInput(ToolInput):
    """Input for getting entity details."""

    entity_id: str = Field(description="Entity ID")
    include_relations: bool = Field(default=True, description="Include relations")


class GetEntityOutput(ToolOutput):
    """Entity with relations."""

    entity: Entity | None = Field(description="Entity details")
    relations: list[Relation] = Field(default_factory=list, description="Entity relations")


class GetEntityTool(Tool[GetEntityInput, GetEntityOutput]):
    """Get entity details from the knowledge graph."""

    namespace = "knowledge"
    name = "get_entity"
    description = (
        "Get detailed information about an entity including its relations. "
        "Use to explore the knowledge graph."
    )
    input_type = GetEntityInput
    output_type = GetEntityOutput

    async def _execute(self, input_data: GetEntityInput) -> GetEntityOutput:
        kb = get_knowledge_base()

        entity = await kb.get_entity(input_data.entity_id)

        relations = []
        if entity and input_data.include_relations:
            relations = await kb.get_entity_relations(input_data.entity_id)

        return GetEntityOutput(
            entity=entity,
            relations=relations,
        )


class MergeEntitiesInput(ToolInput):
    """Input for merging entities."""

    primary_id: str = Field(description="Primary entity ID (kept)")
    secondary_id: str = Field(description="Secondary entity ID (merged into primary)")


class MergeEntitiesTool(Tool[MergeEntitiesInput, EntityID]):
    """Merge two entities into one."""

    namespace = "knowledge"
    name = "merge_entities"
    description = (
        "Merge two entities that represent the same thing. "
        "Use to consolidate duplicate entries in the knowledge graph."
    )
    input_type = MergeEntitiesInput
    output_type = EntityID

    async def _execute(self, input_data: MergeEntitiesInput) -> EntityID:
        kb = get_knowledge_base()

        primary = await kb.get_entity(input_data.primary_id)
        secondary = await kb.get_entity(input_data.secondary_id)

        if not primary or not secondary:
            return EntityID(id=input_data.primary_id, created=False)

        # Merge aliases
        merged_aliases = list(set(primary.aliases + secondary.aliases + [secondary.name]))

        # Merge properties
        merged_props = {**secondary.properties, **primary.properties}

        # Merge source URLs
        merged_sources = list(set(primary.source_urls + secondary.source_urls))

        # Update primary entity
        primary.aliases = merged_aliases
        primary.properties = merged_props
        primary.source_urls = merged_sources

        await kb.update_entity(primary)

        # Transfer relations from secondary to primary
        await kb.transfer_relations(input_data.secondary_id, input_data.primary_id)

        # Delete secondary
        await kb.delete_entity(input_data.secondary_id)

        logger.info(
            "entities_merged",
            primary_id=input_data.primary_id,
            secondary_id=input_data.secondary_id,
        )

        return EntityID(id=input_data.primary_id, created=False)


class GetRelatedInput(ToolInput):
    """Input for getting related entities."""

    entity_id: str = Field(description="Entity ID")
    relation_types: list[str] | None = Field(default=None, description="Filter by relation types")
    direction: Literal["outgoing", "incoming", "both"] = Field(
        default="both", description="Relation direction"
    )
    limit: int = Field(default=20, description="Maximum results")


class GetRelatedTool(Tool[GetRelatedInput, EntityList]):
    """Get entities related to a given entity."""

    namespace = "knowledge"
    name = "get_related"
    description = (
        "Get entities connected to a given entity through relations. "
        "Use to explore connections in the knowledge graph."
    )
    input_type = GetRelatedInput
    output_type = EntityList

    async def _execute(self, input_data: GetRelatedInput) -> EntityList:
        kb = get_knowledge_base()

        entities = await kb.get_related_entities(
            entity_id=input_data.entity_id,
            relation_types=input_data.relation_types,
            direction=input_data.direction,
            limit=input_data.limit,
        )

        return EntityList(
            entities=entities,
            total_count=len(entities),
        )
