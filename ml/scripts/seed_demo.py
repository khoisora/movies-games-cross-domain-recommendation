"""Seed the database with demo data for local development.

Creates demo users, sample items, and ratings so the UI and API
can be explored immediately without downloading the full Amazon dataset.

Usage:
    python scripts/seed_demo.py
"""

from __future__ import annotations

import asyncio
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.config.settings import get_settings
from backend.db.init_db import create_tables
from backend.db.session import AsyncSessionLocal, async_engine
from backend.models.item import Item
from backend.models.rating import Rating
from backend.models.user import User
from backend.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# ── Sample data ──────────────────────────────────────────────────────────

SAMPLE_MOVIES = [
    {"title": "The Shawshank Redemption", "genres": "Drama", "description": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.", "release_date": "1994-09-23", "developer": "Frank Darabont", "image_url": "https://image.tmdb.org/t/p/w500/q6y0Go1tsGEsmtFryDOJo3dEmqu.jpg"},
    {"title": "The Dark Knight", "genres": "Action, Crime, Drama, Thriller", "description": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests.", "release_date": "2008-07-18", "developer": "Christopher Nolan", "image_url": "https://image.tmdb.org/t/p/w500/qJ2tW6WMUDux911BTUgMe1nECeA.jpg"},
    {"title": "Inception", "genres": "Action, Science Fiction, Adventure", "description": "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea.", "release_date": "2010-07-16", "developer": "Christopher Nolan"},
    {"title": "Interstellar", "genres": "Adventure, Drama, Science Fiction", "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.", "release_date": "2014-11-07", "developer": "Christopher Nolan"},
    {"title": "The Matrix", "genres": "Action, Science Fiction", "description": "A computer programmer discovers that reality as he knows it is a simulation created by machines.", "release_date": "1999-03-31", "developer": "The Wachowskis"},
    {"title": "Spirited Away", "genres": "Animation, Family, Fantasy", "description": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches and spirits.", "release_date": "2001-07-20", "developer": "Hayao Miyazaki"},
    {"title": "Parasite", "genres": "Comedy, Thriller, Drama", "description": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.", "release_date": "2019-05-30", "developer": "Bong Joon-ho"},
    {"title": "Blade Runner 2049", "genres": "Science Fiction, Drama", "description": "Young Blade Runner K's discovery of a long-buried secret leads him to track down former Blade Runner Rick Deckard.", "release_date": "2017-10-04", "developer": "Denis Villeneuve"},
    {"title": "Mad Max: Fury Road", "genres": "Action, Adventure, Science Fiction", "description": "An apocalyptic story set in the furthest reaches of our planet, in a stark desert landscape.", "release_date": "2015-05-15", "developer": "George Miller"},
    {"title": "Your Name", "genres": "Animation, Romance, Drama", "description": "Two strangers find themselves linked in a bizarre way. When a connection forms, will distance be the only thing to keep them apart?", "release_date": "2016-08-26", "developer": "Makoto Shinkai"},
]

SAMPLE_GAMES = [
    {"title": "The Witcher 3: Wild Hunt", "genres": "RPG, Action, Adventure", "tags": "open-world, story-rich, fantasy", "description": "An action RPG set in a visually stunning fantasy open world full of meaningful choices and impactful consequences.", "release_date": "2015-05-19", "developer": "CD Projekt Red", "publisher": "CD Projekt"},
    {"title": "Red Dead Redemption 2", "genres": "Action, Adventure", "tags": "open-world, story-rich, western", "description": "An epic tale of life in America at the dawn of the modern age.", "release_date": "2018-10-26", "developer": "Rockstar Games", "publisher": "Rockstar Games"},
    {"title": "The Legend of Zelda: Breath of the Wild", "genres": "Action, Adventure, RPG", "tags": "open-world, exploration, puzzle", "description": "Step into a world of discovery, exploration and adventure.", "release_date": "2017-03-03", "developer": "Nintendo EPD", "publisher": "Nintendo"},
    {"title": "Elden Ring", "genres": "RPG, Action", "tags": "souls-like, open-world, dark-fantasy", "description": "A new fantasy action RPG where worlds collide in the Lands Between.", "release_date": "2022-02-25", "developer": "FromSoftware", "publisher": "Bandai Namco"},
    {"title": "Hollow Knight", "genres": "Action, Adventure, Indie", "tags": "metroidvania, souls-like, atmospheric", "description": "An epic action adventure through a vast ruined kingdom of insects and heroes.", "release_date": "2017-02-24", "developer": "Team Cherry", "publisher": "Team Cherry"},
    {"title": "Hades", "genres": "Action, Indie, RPG", "tags": "roguelike, hack-and-slash, mythology", "description": "Defy the god of the dead as you hack and slash out of the Underworld in this rogue-like dungeon crawler.", "release_date": "2020-09-17", "developer": "Supergiant Games", "publisher": "Supergiant Games"},
    {"title": "Cyberpunk 2077", "genres": "RPG, Action, Adventure", "tags": "cyberpunk, open-world, sci-fi", "description": "An open-world, action-adventure RPG set in the megalopolis of Night City.", "release_date": "2020-12-10", "developer": "CD Projekt Red", "publisher": "CD Projekt"},
    {"title": "Portal 2", "genres": "Puzzle, Adventure", "tags": "co-op, comedy, physics", "description": "The sequel to the acclaimed Portal brings new puzzles, characters and challenges.", "release_date": "2011-04-19", "developer": "Valve", "publisher": "Valve"},
    {"title": "Disco Elysium", "genres": "RPG, Adventure", "tags": "story-rich, detective, choices-matter", "description": "A groundbreaking role playing game where you inhabit a detective with a unique skill system.", "release_date": "2019-10-15", "developer": "ZA/UM", "publisher": "ZA/UM"},
    {"title": "Stardew Valley", "genres": "Simulation, RPG, Indie", "tags": "farming, relaxing, pixel-art", "description": "You've inherited your grandfather's old farm plot. Armed with hand-me-down tools, you set out to begin your new life.", "release_date": "2016-02-26", "developer": "ConcernedApe", "publisher": "ConcernedApe"},
]


async def seed() -> None:
    """Run the demo data seeding process."""
    setup_logging("INFO")
    logger.info("Starting demo data seed...")

    await create_tables(async_engine)

    async with AsyncSessionLocal() as session:
        # Create demo users
        users = []
        for i in range(1, 6):
            user = User(
                username=f"demo_user_{i}",
                display_name=f"Demo User {i}",
                is_demo=True,
            )
            session.add(user)
            users.append(user)
        await session.flush()
        logger.info("Created %d demo users", len(users))

        # Create sample movies
        movie_items = []
        for m in SAMPLE_MOVIES:
            item = Item(domain="movie", metadata_source="demo", **m)
            item.raw_text = item.build_text_representation()
            session.add(item)
            movie_items.append(item)
        await session.flush()
        logger.info("Created %d sample movies", len(movie_items))

        # Create sample games
        game_items = []
        for g in SAMPLE_GAMES:
            item = Item(domain="game", metadata_source="demo", **g)
            item.raw_text = item.build_text_representation()
            session.add(item)
            game_items.append(item)
        await session.flush()
        logger.info("Created %d sample games", len(game_items))

        # Create sample ratings
        all_items = movie_items + game_items
        random.seed(42)
        rating_count = 0
        for user in users:
            # Each user rates 8-15 random items
            n_ratings = random.randint(8, 15)
            rated_items = random.sample(all_items, min(n_ratings, len(all_items)))
            for item in rated_items:
                rating_val = round(random.uniform(1.0, 5.0), 1)
                rating = Rating(
                    user_id=user.id,
                    item_id=item.id,
                    rating=rating_val,
                    domain=item.domain,
                    interaction_type="explicit",
                )
                session.add(rating)
                rating_count += 1
        await session.flush()
        logger.info("Created %d sample ratings", rating_count)

        # Update item rating stats
        for item in all_items:
            ratings = [
                r for r in await session.execute(
                    __import__("sqlalchemy").select(Rating.rating).where(Rating.item_id == item.id)
                )
            ]
            if ratings:
                vals = [r[0] for r in ratings]
                item.avg_rating = round(sum(vals) / len(vals), 2)
                item.rating_count = len(vals)
        await session.flush()

        await session.commit()
        logger.info("Demo data seeding complete!")


if __name__ == "__main__":
    asyncio.run(seed())
