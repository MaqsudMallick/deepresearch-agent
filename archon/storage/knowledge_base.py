"""Knowledge base storage with SQLite and Qdrant."""

import json
from datetime import datetime
from typing import Any, Literal
from functools import lru_cache

from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, Column, String, Float, DateTime, Text, JSON
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.future import select

from ..infrastructure.config import get_settings
from ..infrastructure.observability import get_logger, metrics
from .models import Fact, Entity, Relation

logger = get_logger("storage.knowledge_base")

Base = declarative_base()


class FactModel(Base):
    """SQLAlchemy model for facts."""

    __tablename__ = "facts"

    id = Column(String, primary_key=True)
    claim = Column(Text, nullable=False)
    source_url = Column(String, nullable=True)
    source_title = Column(String, nullable=True)
    confidence = Column(Float, default=0.8)
    created_at = Column(DateTime, default=datetime.utcnow)
    tags = Column(JSON, default=list)
    extra_metadata = Column(JSON, default=dict)


class EntityModel(Base):
    """SQLAlchemy model for entities."""

    __tablename__ = "entities"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False, index=True)
    entity_type = Column(String, nullable=False, index=True)
    description = Column(Text, nullable=True)
    properties = Column(JSON, default=dict)
    aliases = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)
    source_urls = Column(JSON, default=list)


class RelationModel(Base):
    """SQLAlchemy model for relations."""

    __tablename__ = "relations"

    id = Column(String, primary_key=True)
    source_id = Column(String, nullable=False, index=True)
    target_id = Column(String, nullable=False, index=True)
    relation_type = Column(String, nullable=False, index=True)
    properties = Column(JSON, default=dict)
    confidence = Column(Float, default=0.8)
    source_url = Column(String, nullable=True)


class KnowledgeBase:
    """
    Knowledge base with SQLite for structured data and Qdrant for vectors.

    Provides:
    - Fact storage and retrieval
    - Entity graph management
    - Semantic search via embeddings
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._init_sqlite()
        self._init_qdrant()

    def _init_sqlite(self) -> None:
        """Initialize SQLite database."""
        db_path = self.settings.sqlite_db_path
        self.engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def _init_qdrant(self) -> None:
        """Initialize Qdrant vector store."""
        if self.settings.qdrant_in_memory:
            self.qdrant = QdrantClient(":memory:")
        else:
            self.qdrant = QdrantClient(
                host=self.settings.qdrant_host,
                port=self.settings.qdrant_port,
            )

        # Create collections
        collections = ["facts", "entities"]
        for collection in collections:
            try:
                self.qdrant.create_collection(
                    collection_name=collection,
                    vectors_config=models.VectorParams(
                        size=self.settings.embedding_dimension,
                        distance=models.Distance.COSINE,
                    ),
                )
            except Exception:
                pass  # Collection may already exist

    async def _get_embedding(self, text: str) -> list[float]:
        """Get embedding for text."""
        from ..core.llm import get_default_embeddings

        embeddings = get_default_embeddings()
        return await embeddings.aembed_query(text)

    # Fact methods
    async def store_fact(self, fact: Fact) -> None:
        """Store a fact in the knowledge base."""
        with self.Session() as session:
            model = FactModel(
                id=fact.id,
                claim=fact.claim,
                source_url=fact.source_url,
                source_title=fact.source_title,
                confidence=fact.confidence,
                created_at=fact.created_at,
                tags=fact.tags,
                extra_metadata=fact.metadata,
            )
            session.add(model)
            session.commit()

        # Store embedding in Qdrant
        try:
            embedding = await self._get_embedding(fact.claim)
            self.qdrant.upsert(
                collection_name="facts",
                points=[
                    models.PointStruct(
                        id=fact.id,
                        vector=embedding,
                        payload={"claim": fact.claim, "confidence": fact.confidence},
                    )
                ],
            )
        except Exception as e:
            logger.warning("failed_to_store_embedding", error=str(e))

        metrics.knowledge_facts_total.inc()

    async def get_fact(self, fact_id: str) -> Fact | None:
        """Get a fact by ID."""
        with self.Session() as session:
            result = session.query(FactModel).filter_by(id=fact_id).first()
            if result:
                return Fact(
                    id=result.id,
                    claim=result.claim,
                    source_url=result.source_url,
                    source_title=result.source_title,
                    confidence=result.confidence,
                    created_at=result.created_at,
                    tags=result.tags or [],
                    metadata=result.extra_metadata or {},
                )
        return None

    async def search_facts(
        self,
        query: str,
        tags: list[str] | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> list[Fact]:
        """Search facts by semantic similarity."""
        try:
            embedding = await self._get_embedding(query)
            results = self.qdrant.search(
                collection_name="facts",
                query_vector=embedding,
                limit=limit,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="confidence",
                            range=models.Range(gte=min_confidence),
                        )
                    ]
                )
                if min_confidence > 0
                else None,
            )

            fact_ids = [r.id for r in results]

            with self.Session() as session:
                facts = session.query(FactModel).filter(FactModel.id.in_(fact_ids)).all()
                return [
                    Fact(
                        id=f.id,
                        claim=f.claim,
                        source_url=f.source_url,
                        source_title=f.source_title,
                        confidence=f.confidence,
                        created_at=f.created_at,
                        tags=f.tags or [],
                        metadata=f.extra_metadata or {},
                    )
                    for f in facts
                ]

        except Exception as e:
            logger.warning("fact_search_failed", error=str(e))
            # Fall back to text search
            with self.Session() as session:
                results = (
                    session.query(FactModel)
                    .filter(FactModel.claim.contains(query))
                    .filter(FactModel.confidence >= min_confidence)
                    .limit(limit)
                    .all()
                )
                return [
                    Fact(
                        id=f.id,
                        claim=f.claim,
                        source_url=f.source_url,
                        source_title=f.source_title,
                        confidence=f.confidence,
                        created_at=f.created_at,
                        tags=f.tags or [],
                        metadata=f.extra_metadata or {},
                    )
                    for f in results
                ]

    async def find_similar_facts(
        self,
        claim: str,
        threshold: float = 0.9,
    ) -> list[Fact]:
        """Find facts similar to the given claim."""
        try:
            embedding = await self._get_embedding(claim)
            results = self.qdrant.search(
                collection_name="facts",
                query_vector=embedding,
                limit=5,
                score_threshold=threshold,
            )

            if not results:
                return []

            fact_ids = [r.id for r in results]

            with self.Session() as session:
                facts = session.query(FactModel).filter(FactModel.id.in_(fact_ids)).all()
                return [
                    Fact(
                        id=f.id,
                        claim=f.claim,
                        source_url=f.source_url,
                        source_title=f.source_title,
                        confidence=f.confidence,
                        created_at=f.created_at,
                        tags=f.tags or [],
                        metadata=f.extra_metadata or {},
                    )
                    for f in facts
                ]

        except Exception:
            return []

    # Entity methods
    async def store_entity(self, entity: Entity) -> None:
        """Store an entity."""
        with self.Session() as session:
            model = EntityModel(
                id=entity.id,
                name=entity.name,
                entity_type=entity.entity_type,
                description=entity.description,
                properties=entity.properties,
                aliases=entity.aliases,
                created_at=entity.created_at,
                source_urls=entity.source_urls,
            )
            session.add(model)
            session.commit()

        # Store embedding
        try:
            text = f"{entity.name}. {entity.description or ''}"
            embedding = await self._get_embedding(text)
            self.qdrant.upsert(
                collection_name="entities",
                points=[
                    models.PointStruct(
                        id=entity.id,
                        vector=embedding,
                        payload={"name": entity.name, "type": entity.entity_type},
                    )
                ],
            )
        except Exception as e:
            logger.warning("failed_to_store_entity_embedding", error=str(e))

        metrics.knowledge_entities_total.inc()

    async def get_entity(self, entity_id: str) -> Entity | None:
        """Get an entity by ID."""
        with self.Session() as session:
            result = session.query(EntityModel).filter_by(id=entity_id).first()
            if result:
                return Entity(
                    id=result.id,
                    name=result.name,
                    entity_type=result.entity_type,
                    description=result.description,
                    properties=result.properties or {},
                    aliases=result.aliases or [],
                    created_at=result.created_at,
                    source_urls=result.source_urls or [],
                )
        return None

    async def find_entity_by_name(
        self,
        name: str,
        entity_type: str | None = None,
    ) -> Entity | None:
        """Find entity by name."""
        with self.Session() as session:
            query = session.query(EntityModel).filter_by(name=name)
            if entity_type:
                query = query.filter_by(entity_type=entity_type)
            result = query.first()
            if result:
                return Entity(
                    id=result.id,
                    name=result.name,
                    entity_type=result.entity_type,
                    description=result.description,
                    properties=result.properties or {},
                    aliases=result.aliases or [],
                    created_at=result.created_at,
                    source_urls=result.source_urls or [],
                )
        return None

    async def search_entities(
        self,
        query: str,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> list[Entity]:
        """Search entities."""
        try:
            embedding = await self._get_embedding(query)
            search_filter = None
            if entity_type:
                search_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="type",
                            match=models.MatchValue(value=entity_type),
                        )
                    ]
                )

            results = self.qdrant.search(
                collection_name="entities",
                query_vector=embedding,
                limit=limit,
                query_filter=search_filter,
            )

            entity_ids = [r.id for r in results]

            with self.Session() as session:
                entities = (
                    session.query(EntityModel)
                    .filter(EntityModel.id.in_(entity_ids))
                    .all()
                )
                return [
                    Entity(
                        id=e.id,
                        name=e.name,
                        entity_type=e.entity_type,
                        description=e.description,
                        properties=e.properties or {},
                        aliases=e.aliases or [],
                        created_at=e.created_at,
                        source_urls=e.source_urls or [],
                    )
                    for e in entities
                ]

        except Exception:
            # Fallback to text search
            with self.Session() as session:
                query_obj = session.query(EntityModel).filter(
                    EntityModel.name.contains(query)
                )
                if entity_type:
                    query_obj = query_obj.filter_by(entity_type=entity_type)
                results = query_obj.limit(limit).all()
                return [
                    Entity(
                        id=e.id,
                        name=e.name,
                        entity_type=e.entity_type,
                        description=e.description,
                        properties=e.properties or {},
                        aliases=e.aliases or [],
                        created_at=e.created_at,
                        source_urls=e.source_urls or [],
                    )
                    for e in results
                ]

    async def get_all_entities(
        self,
        entity_type: str | None = None,
    ) -> list[Entity]:
        """Get all entities."""
        with self.Session() as session:
            query = session.query(EntityModel)
            if entity_type:
                query = query.filter_by(entity_type=entity_type)
            results = query.all()
            return [
                Entity(
                    id=e.id,
                    name=e.name,
                    entity_type=e.entity_type,
                    description=e.description,
                    properties=e.properties or {},
                    aliases=e.aliases or [],
                    created_at=e.created_at,
                    source_urls=e.source_urls or [],
                )
                for e in results
            ]

    async def update_entity(self, entity: Entity) -> None:
        """Update an entity."""
        with self.Session() as session:
            result = session.query(EntityModel).filter_by(id=entity.id).first()
            if result:
                result.name = entity.name
                result.description = entity.description
                result.properties = entity.properties
                result.aliases = entity.aliases
                result.source_urls = entity.source_urls
                session.commit()

    async def delete_entity(self, entity_id: str) -> None:
        """Delete an entity."""
        with self.Session() as session:
            session.query(EntityModel).filter_by(id=entity_id).delete()
            session.query(RelationModel).filter(
                (RelationModel.source_id == entity_id)
                | (RelationModel.target_id == entity_id)
            ).delete()
            session.commit()

        try:
            self.qdrant.delete(
                collection_name="entities",
                points_selector=models.PointIdsList(points=[entity_id]),
            )
        except Exception:
            pass

    # Relation methods
    async def store_relation(self, relation: Relation) -> None:
        """Store a relation."""
        with self.Session() as session:
            model = RelationModel(
                id=relation.id,
                source_id=relation.source_id,
                target_id=relation.target_id,
                relation_type=relation.relation_type,
                properties=relation.properties,
                confidence=relation.confidence,
                source_url=relation.source_url,
            )
            session.add(model)
            session.commit()

    async def find_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
    ) -> Relation | None:
        """Find a specific relation."""
        with self.Session() as session:
            result = (
                session.query(RelationModel)
                .filter_by(
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation_type,
                )
                .first()
            )
            if result:
                return Relation(
                    id=result.id,
                    source_id=result.source_id,
                    target_id=result.target_id,
                    relation_type=result.relation_type,
                    properties=result.properties or {},
                    confidence=result.confidence,
                    source_url=result.source_url,
                )
        return None

    async def get_entity_relations(self, entity_id: str) -> list[Relation]:
        """Get all relations for an entity."""
        with self.Session() as session:
            results = (
                session.query(RelationModel)
                .filter(
                    (RelationModel.source_id == entity_id)
                    | (RelationModel.target_id == entity_id)
                )
                .all()
            )
            return [
                Relation(
                    id=r.id,
                    source_id=r.source_id,
                    target_id=r.target_id,
                    relation_type=r.relation_type,
                    properties=r.properties or {},
                    confidence=r.confidence,
                    source_url=r.source_url,
                )
                for r in results
            ]

    async def get_related_entities(
        self,
        entity_id: str,
        relation_types: list[str] | None = None,
        direction: Literal["outgoing", "incoming", "both"] = "both",
        limit: int = 20,
    ) -> list[Entity]:
        """Get entities related to a given entity."""
        with self.Session() as session:
            related_ids = set()

            if direction in ("outgoing", "both"):
                query = session.query(RelationModel).filter_by(source_id=entity_id)
                if relation_types:
                    query = query.filter(RelationModel.relation_type.in_(relation_types))
                for r in query.all():
                    related_ids.add(r.target_id)

            if direction in ("incoming", "both"):
                query = session.query(RelationModel).filter_by(target_id=entity_id)
                if relation_types:
                    query = query.filter(RelationModel.relation_type.in_(relation_types))
                for r in query.all():
                    related_ids.add(r.source_id)

            if not related_ids:
                return []

            entities = (
                session.query(EntityModel)
                .filter(EntityModel.id.in_(list(related_ids)[:limit]))
                .all()
            )
            return [
                Entity(
                    id=e.id,
                    name=e.name,
                    entity_type=e.entity_type,
                    description=e.description,
                    properties=e.properties or {},
                    aliases=e.aliases or [],
                    created_at=e.created_at,
                    source_urls=e.source_urls or [],
                )
                for e in entities
            ]

    async def transfer_relations(
        self,
        from_entity_id: str,
        to_entity_id: str,
    ) -> None:
        """Transfer all relations from one entity to another."""
        with self.Session() as session:
            # Update outgoing relations
            session.query(RelationModel).filter_by(source_id=from_entity_id).update(
                {"source_id": to_entity_id}
            )
            # Update incoming relations
            session.query(RelationModel).filter_by(target_id=from_entity_id).update(
                {"target_id": to_entity_id}
            )
            session.commit()

    async def cluster_by_similarity(
        self,
        entity_ids: list[str],
        num_clusters: int,
    ) -> list[dict[str, Any]]:
        """Cluster entities by semantic similarity."""
        # Simple clustering placeholder - would use actual clustering in production
        chunk_size = max(1, len(entity_ids) // num_clusters)
        clusters = []

        for i in range(0, len(entity_ids), chunk_size):
            clusters.append(
                {
                    "entity_ids": entity_ids[i : i + chunk_size],
                    "coherence": 0.7,
                }
            )

        return clusters[:num_clusters]


_knowledge_base: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """Get the global knowledge base instance."""
    global _knowledge_base
    if _knowledge_base is None:
        _knowledge_base = KnowledgeBase()
    return _knowledge_base
