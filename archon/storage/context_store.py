"""Context and checkpoint storage using LangGraph persistence."""

import json
import aiosqlite
from datetime import datetime
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import create_engine, Column, String, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

from ..infrastructure.config import get_settings
from ..infrastructure.observability import get_logger

logger = get_logger("storage.context")

Base = declarative_base()


class CheckpointModel(Base):
    """SQLAlchemy model for custom checkpoints (separate from LangGraph)."""

    __tablename__ = "archon_checkpoints"

    id = Column(String, primary_key=True)
    label = Column(String, nullable=False)
    thread_id = Column(String, index=True)
    state = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ContextStore:
    """
    Context store for agent state persistence.

    Integrates with LangGraph's checkpointing system for state recovery.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._init_db()
        self._aiosqlite_conn: aiosqlite.Connection | None = None
        self._checkpointer: AsyncSqliteSaver | None = None

    def _init_db(self) -> None:
        """Initialize SQLite database."""
        db_path = self.settings.sqlite_db_path
        self.engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    async def _get_async_checkpointer(self) -> AsyncSqliteSaver:
        """Get or create the async checkpointer."""
        if self._checkpointer is None:
            db_path = str(self.settings.sqlite_db_path)
            self._aiosqlite_conn = await aiosqlite.connect(db_path)
            self._checkpointer = AsyncSqliteSaver(self._aiosqlite_conn)
            await self._checkpointer.setup()
        return self._checkpointer

    def get_langgraph_checkpointer(self) -> AsyncSqliteSaver:
        """Get the LangGraph checkpointer for use with graphs.

        Note: Must call _get_async_checkpointer() first in async context.
        """
        if self._checkpointer is None:
            import asyncio
            loop = asyncio.get_event_loop()
            if loop.is_running():
                raise RuntimeError(
                    "Call await context_store._get_async_checkpointer() first"
                )
            loop.run_until_complete(self._get_async_checkpointer())
        return self._checkpointer

    async def save_checkpoint(
        self,
        checkpoint_id: str,
        label: str,
        thread_id: str,
        state: dict[str, Any],
    ) -> None:
        """Save a custom checkpoint."""
        with self.Session() as session:
            model = CheckpointModel(
                id=checkpoint_id,
                label=label,
                thread_id=thread_id,
                state=state,
                created_at=datetime.utcnow(),
            )
            session.add(model)
            session.commit()

        logger.info(
            "checkpoint_saved",
            checkpoint_id=checkpoint_id,
            label=label,
            thread_id=thread_id,
        )

    async def get_checkpoint(
        self,
        checkpoint_id: str,
    ) -> dict[str, Any] | None:
        """Get a checkpoint by ID."""
        with self.Session() as session:
            result = session.query(CheckpointModel).filter_by(id=checkpoint_id).first()
            if result:
                return {
                    "id": result.id,
                    "label": result.label,
                    "thread_id": result.thread_id,
                    "state": result.state,
                    "created_at": result.created_at.isoformat(),
                }
        return None

    async def list_checkpoints(
        self,
        thread_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List checkpoints, optionally filtered by thread."""
        with self.Session() as session:
            query = session.query(CheckpointModel)
            if thread_id:
                query = query.filter_by(thread_id=thread_id)
            results = query.order_by(CheckpointModel.created_at.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "label": r.label,
                    "thread_id": r.thread_id,
                    "created_at": r.created_at.isoformat(),
                }
                for r in results
            ]

    async def delete_checkpoint(self, checkpoint_id: str) -> bool:
        """Delete a checkpoint."""
        with self.Session() as session:
            result = session.query(CheckpointModel).filter_by(id=checkpoint_id).delete()
            session.commit()
            return result > 0


_context_store: ContextStore | None = None


def get_context_store() -> ContextStore:
    """Get the global context store instance."""
    global _context_store
    if _context_store is None:
        _context_store = ContextStore()
    return _context_store
