"""Script to download Amazon review datasets.

Usage:
    python scripts/download_data.py --domain movies --max-rows 100000
    python scripts/download_data.py --domain games --max-rows 100000
    python scripts/download_data.py --domain all --max-rows 50000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.config.settings import get_settings
from backend.utils.logging import setup_logging
from ml.data.amazon_dataset import AMAZON_META_URLS, AMAZON_REVIEW_URLS

logger = logging.getLogger(__name__)


def download_file(url: str, dest: Path) -> None:
    """Download a file with progress reporting."""
    import httpx

    if dest.exists():
        logger.info("File already exists: %s", dest)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest)

    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in response.iter_bytes(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0 and downloaded % (10 * 1024 * 1024) < 8192:
                    pct = downloaded / total * 100
                    logger.info("  %.1f%% (%d / %d bytes)", pct, downloaded, total)

    logger.info("Download complete: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)


def main() -> None:
    setup_logging("INFO")
    parser = argparse.ArgumentParser(description="Download Amazon review datasets")
    parser.add_argument(
        "--domain",
        choices=["movies", "games", "all"],
        default="all",
        help="Which domain to download",
    )
    parser.add_argument(
        "--include-meta",
        action="store_true",
        default=True,
        help="Also download metadata files",
    )
    args = parser.parse_args()

    settings = get_settings()
    raw_dir = settings.raw_data_path

    domains = ["movies", "games"] if args.domain == "all" else [args.domain]

    for domain in domains:
        # Reviews
        review_url = AMAZON_REVIEW_URLS[domain]
        review_dest = raw_dir / f"{domain}_reviews.jsonl.gz"
        download_file(review_url, review_dest)

        # Metadata
        if args.include_meta:
            meta_url = AMAZON_META_URLS[domain]
            meta_dest = raw_dir / f"{domain}_meta.jsonl.gz"
            download_file(meta_url, meta_dest)

    logger.info("All downloads complete.")


if __name__ == "__main__":
    main()
