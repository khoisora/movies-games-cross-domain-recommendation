"""Item ORM model — unified for movies and games."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, TimestampMixin


class Item(Base, TimestampMixin):
    """An item (movie or game) that users can interact with."""

    __tablename__ = "items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[Optional[str]] = mapped_column(
        String(255), unique=True, index=True, nullable=True,
        comment="Original ASIN or external API ID",
    )
    domain: Mapped[str] = mapped_column(
        String(20), index=True, nullable=False,
        comment="'movie' or 'game'",
    )
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    genres: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="Comma-separated genre list",
    )
    tags: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="Comma-separated tag list",
    )
    release_date: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    developer: Mapped[Optional[str]] = mapped_column(
        String(512), nullable=True,
        comment="Developer (games) or studio/director (movies)",
    )
    publisher: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    image_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    avg_rating: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rating_count: Mapped[int] = mapped_column(Integer, default=0)
    metadata_source: Mapped[Optional[str]] = mapped_column(
        String(50), nullable=True,
        comment="Source: amazon, tmdb, rawg, scraper",
    )
    raw_text: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="Concatenated text used for embedding",
    )
    embedding_version: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Relationships
    ratings: Mapped[list["Rating"]] = relationship(  # noqa: F821
        "Rating", back_populates="item", lazy="selectin",
    )

    def build_text_representation(self) -> str:
        """Build a unified text string for embedding generation."""
        parts = [f"Title: {self.title}", f"Domain: {self.domain}"]
        if self.genres:
            parts.append(f"Genres: {self.genres}")
        if self.tags:
            parts.append(f"Tags: {self.tags}")
        if self.description:
            parts.append(f"Description: {self.description}")
        if self.developer:
            parts.append(f"Developer/Studio: {self.developer}")
        if self.publisher:
            parts.append(f"Publisher: {self.publisher}")
        return " | ".join(parts)

    def __repr__(self) -> str:
        return f"<Item id={self.id} domain={self.domain!r} title={self.title!r}>"
