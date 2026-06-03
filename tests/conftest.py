"""Pytest configuration and fixtures."""

import pytest


@pytest.fixture
def mock_settings(monkeypatch):
    """Mock settings for testing without real API keys."""
    monkeypatch.setenv("ARCHON_ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ARCHON_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ARCHON_QDRANT_IN_MEMORY", "true")


@pytest.fixture
def clean_registry():
    """Get a clean tool registry for testing."""
    from archon.tools.registry import ToolRegistry

    return ToolRegistry()
