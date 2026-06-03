"""Knowledge graph utilities."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ..base import Tool, ToolInput, ToolOutput
from ...storage.knowledge_base import get_knowledge_base
from ...infrastructure.observability import get_logger

logger = get_logger("knowledge.graph")


class TimelineEvent(BaseModel):
    """An event on a timeline."""

    date: datetime = Field(description="Event date")
    title: str = Field(description="Event title")
    description: str | None = Field(default=None, description="Event description")
    entity_ids: list[str] = Field(default_factory=list, description="Related entity IDs")
    source_url: str | None = Field(default=None, description="Source URL")


class Timeline(ToolOutput):
    """A chronological timeline of events."""

    events: list[TimelineEvent] = Field(description="Timeline events")
    start_date: datetime | None = Field(default=None, description="Timeline start")
    end_date: datetime | None = Field(default=None, description="Timeline end")
    topic: str = Field(description="Timeline topic/query")


class TopicCluster(BaseModel):
    """A cluster of related topics."""

    cluster_id: int = Field(description="Cluster ID")
    label: str = Field(description="Cluster label")
    entities: list[str] = Field(description="Entity IDs in cluster")
    keywords: list[str] = Field(description="Top keywords")
    coherence_score: float = Field(description="Cluster coherence")


class TopicClusters(ToolOutput):
    """Topic clustering results."""

    clusters: list[TopicCluster] = Field(description="Topic clusters")
    total_entities: int = Field(description="Total entities clustered")


class GraphExport(ToolOutput):
    """Exported knowledge graph."""

    nodes: list[dict[str, Any]] = Field(description="Graph nodes")
    edges: list[dict[str, Any]] = Field(description="Graph edges")
    node_count: int = Field(description="Number of nodes")
    edge_count: int = Field(description="Number of edges")
    format: str = Field(description="Export format")


class GetTimelineInput(ToolInput):
    """Input for timeline generation."""

    topic: str = Field(description="Topic to generate timeline for")
    start_date: datetime | None = Field(default=None, description="Start date filter")
    end_date: datetime | None = Field(default=None, description="End date filter")
    max_events: int = Field(default=50, description="Maximum events")


class GetTimelineTool(Tool[GetTimelineInput, Timeline]):
    """Generate a timeline of events."""

    namespace = "knowledge"
    name = "get_timeline"
    description = (
        "Generate a chronological timeline of events related to a topic. "
        "Use to understand the sequence of events or developments."
    )
    input_type = GetTimelineInput
    output_type = Timeline

    async def _execute(self, input_data: GetTimelineInput) -> Timeline:
        kb = get_knowledge_base()

        # Search for facts and entities with temporal information
        facts = await kb.search_facts(
            query=input_data.topic,
            limit=input_data.max_events * 2,  # Get more to filter
        )

        events = []
        for fact in facts:
            # Check if fact has date information
            if fact.created_at:
                # Filter by date range if specified
                if input_data.start_date and fact.created_at < input_data.start_date:
                    continue
                if input_data.end_date and fact.created_at > input_data.end_date:
                    continue

                events.append(
                    TimelineEvent(
                        date=fact.created_at,
                        title=fact.claim[:100],
                        description=fact.claim,
                        source_url=fact.source_url,
                    )
                )

        # Sort by date
        events.sort(key=lambda e: e.date)

        # Limit results
        events = events[: input_data.max_events]

        return Timeline(
            events=events,
            start_date=events[0].date if events else None,
            end_date=events[-1].date if events else None,
            topic=input_data.topic,
        )


class ClusterTopicsInput(ToolInput):
    """Input for topic clustering."""

    num_clusters: int = Field(default=5, ge=2, le=20, description="Number of clusters")
    entity_type: str | None = Field(default=None, description="Filter by entity type")


class ClusterTopicsTool(Tool[ClusterTopicsInput, TopicClusters]):
    """Cluster entities into related topics."""

    namespace = "knowledge"
    name = "cluster_topics"
    description = (
        "Cluster entities and facts into related topic groups. "
        "Use to discover themes and organize research findings."
    )
    input_type = ClusterTopicsInput
    output_type = TopicClusters

    async def _execute(self, input_data: ClusterTopicsInput) -> TopicClusters:
        kb = get_knowledge_base()

        # Get all entities
        entities = await kb.get_all_entities(entity_type=input_data.entity_type)

        if not entities:
            return TopicClusters(clusters=[], total_entities=0)

        # Use vector similarity for clustering
        clusters_data = await kb.cluster_by_similarity(
            entity_ids=[e.id for e in entities],
            num_clusters=input_data.num_clusters,
        )

        clusters = []
        for i, cluster_data in enumerate(clusters_data):
            # Get top keywords from cluster entities
            cluster_entities = [e for e in entities if e.id in cluster_data["entity_ids"]]
            keywords = self._extract_keywords(cluster_entities)

            clusters.append(
                TopicCluster(
                    cluster_id=i,
                    label=keywords[0] if keywords else f"Cluster {i}",
                    entities=cluster_data["entity_ids"],
                    keywords=keywords[:5],
                    coherence_score=cluster_data.get("coherence", 0.5),
                )
            )

        return TopicClusters(
            clusters=clusters,
            total_entities=len(entities),
        )

    def _extract_keywords(self, entities: list) -> list[str]:
        """Extract common keywords from entities."""
        from collections import Counter

        words = []
        for entity in entities:
            # Add entity name words
            words.extend(entity.name.lower().split())
            # Add description words
            if entity.description:
                words.extend(entity.description.lower().split()[:10])

        # Filter common words and get most frequent
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "in", "to", "for", "and", "or"}
        filtered = [w for w in words if w not in stopwords and len(w) > 2]

        return [word for word, _ in Counter(filtered).most_common(10)]


class ExportGraphInput(ToolInput):
    """Input for graph export."""

    entity_ids: list[str] | None = Field(
        default=None, description="Specific entities to export (None for all)"
    )
    include_facts: bool = Field(default=False, description="Include related facts")
    max_depth: int = Field(default=2, description="Max relation depth to traverse")
    format: str = Field(default="json", description="Export format")


class ExportGraphTool(Tool[ExportGraphInput, GraphExport]):
    """Export knowledge graph data."""

    namespace = "knowledge"
    name = "export_graph"
    description = (
        "Export part or all of the knowledge graph as structured data. "
        "Use to visualize or analyze the knowledge graph."
    )
    input_type = ExportGraphInput
    output_type = GraphExport

    async def _execute(self, input_data: ExportGraphInput) -> GraphExport:
        kb = get_knowledge_base()

        # Get entities
        if input_data.entity_ids:
            entities = []
            for eid in input_data.entity_ids:
                entity = await kb.get_entity(eid)
                if entity:
                    entities.append(entity)
        else:
            entities = await kb.get_all_entities()

        # Expand to include related entities up to max_depth
        entity_ids = set(e.id for e in entities)
        for _ in range(input_data.max_depth):
            new_ids = set()
            for eid in entity_ids:
                related = await kb.get_related_entities(eid, limit=50)
                for r in related:
                    new_ids.add(r.id)
            entity_ids.update(new_ids)

        # Get all entities in the expanded set
        all_entities = []
        for eid in entity_ids:
            entity = await kb.get_entity(eid)
            if entity:
                all_entities.append(entity)

        # Get all relations between these entities
        relations = []
        for entity in all_entities:
            entity_relations = await kb.get_entity_relations(entity.id)
            for rel in entity_relations:
                if rel.target_id in entity_ids:
                    relations.append(rel)

        # Convert to graph format
        nodes = []
        for entity in all_entities:
            nodes.append({
                "id": entity.id,
                "label": entity.name,
                "type": entity.entity_type,
                "properties": entity.properties,
            })

        edges = []
        for rel in relations:
            edges.append({
                "id": rel.id,
                "source": rel.source_id,
                "target": rel.target_id,
                "type": rel.relation_type,
                "properties": rel.properties,
            })

        return GraphExport(
            nodes=nodes,
            edges=edges,
            node_count=len(nodes),
            edge_count=len(edges),
            format=input_data.format,
        )
