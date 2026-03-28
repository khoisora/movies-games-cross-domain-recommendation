"""Shared pytest fixtures."""

from __future__ import annotations

import asyncio
import os
from typing import AsyncGenerator, Generator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Ensure test environment
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")
os.environ.setdefault("DATABASE_URL_SYNC", "sqlite:///test.db")


@pytest.fixture(scope="session")
def event_loop() -> Generator:
    """Create a shared event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Provide an async test client for the FastAPI app."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def sample_interactions():
    """Return a small sample interactions DataFrame."""
    import pandas as pd

    return pd.DataFrame({
        "user_external_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3"],
        "item_external_id": ["i1", "i2", "i3", "i1", "i3", "i4", "i2", "i4"],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 2.0, 3.0, 5.0],
        "domain": ["movie", "game", "movie", "movie", "movie", "game", "game", "game"],
        "timestamp": [1000, 2000, 3000, 1500, 2500, 3500, 1800, 2800],
    })


@pytest.fixture
def sample_id_mappings(sample_interactions):
    """Return user/item ID mappings from sample data."""
    users = sorted(sample_interactions["user_external_id"].unique())
    items = sorted(sample_interactions["item_external_id"].unique())
    return (
        {uid: i for i, uid in enumerate(users)},
        {iid: i for i, iid in enumerate(items)},
    )


@pytest.fixture
def sample_embeddings():
    """Return small random embeddings for testing."""
    import numpy as np

    np.random.seed(42)
    return np.random.randn(4, 16).astype(np.float32)  # 4 items, 16-dim
