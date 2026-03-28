"""Rating / interaction ORM model."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.models.base import Base, TimestampMixin


class Rating(Base, TimestampMixin):
    """A user-item interaction (explicit rating or implicit signal)."""

    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "item_id", name="uq_user_item"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False,
    )
    item_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("items.id", ondelete="CASCADE"), index=True, nullable=False,
    )
    rating: Mapped[float] = mapped_column(Float, nullable=False, comment="1.0 - 5.0 scale")
    review_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    interaction_type: Mapped[str] = mapped_column(
        String(20), default="explicit",
        comment="'explicit' for ratings, 'implicit' for views/clicks",
    )
    domain: Mapped[str] = mapped_column(
        String(20), index=True, nullable=False,
        comment="Denormalized domain for faster queries",
    )
    timestamp: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
        comment="Original interaction timestamp from dataset",
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="ratings")  # noqa: F821
    item: Mapped["Item"] = relationship("Item", back_populates="ratings")  # noqa: F821

    def __repr__(self) -> str:
        return f"<Rating user={self.user_id} item={self.item_id} rating={self.rating}>"
