"""Knowledge management tools."""

from .facts import (
    StoreFactTool,
    QueryFactsTool,
    ValidateFactTool,
    Fact,
    FactID,
    FactList,
    ValidationResult,
)
from .entities import (
    CreateEntityTool,
    CreateRelationTool,
    SearchEntitiesTool,
    GetEntityTool,
    MergeEntitiesTool,
    GetRelatedTool,
    Entity,
    EntityID,
    EntityList,
    Relation,
    RelationID,
)
from .graph import (
    GetTimelineTool,
    ClusterTopicsTool,
    ExportGraphTool,
    Timeline,
    TimelineEvent,
    TopicClusters,
    GraphExport,
)

__all__ = [
    # Fact tools
    "StoreFactTool",
    "QueryFactsTool",
    "ValidateFactTool",
    "Fact",
    "FactID",
    "FactList",
    "ValidationResult",
    # Entity tools
    "CreateEntityTool",
    "CreateRelationTool",
    "SearchEntitiesTool",
    "GetEntityTool",
    "MergeEntitiesTool",
    "GetRelatedTool",
    "Entity",
    "EntityID",
    "EntityList",
    "Relation",
    "RelationID",
    # Graph tools
    "GetTimelineTool",
    "ClusterTopicsTool",
    "ExportGraphTool",
    "Timeline",
    "TimelineEvent",
    "TopicClusters",
    "GraphExport",
]


def get_knowledge_tools() -> list:
    """Get all knowledge namespace tools."""
    return [
        StoreFactTool,
        QueryFactsTool,
        ValidateFactTool,
        CreateEntityTool,
        CreateRelationTool,
        SearchEntitiesTool,
        GetEntityTool,
        MergeEntitiesTool,
        GetRelatedTool,
        GetTimelineTool,
        ClusterTopicsTool,
        ExportGraphTool,
    ]
