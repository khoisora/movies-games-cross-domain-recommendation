"""FastAPI backend backed by SQLite + pre-trained embeddings.

Run:
    uvicorn backend.app_sqlite:app --reload --port 8000
"""

import json as _json
import re
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.db.database import db_service
from backend.services.recommendation_service_sqlite import RecommendationService

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_rec_service = RecommendationService()
_RESULTS_DIR = _PROJECT_ROOT / "artifacts" / "results"
_RESULT_FILES = {
    "MF":       "MF.json",
    "NCF":      "NCF.json",
    "LightGCN": "LightGCN.json",
    "CMF":      "CMF.json",
    "DeepAPF":  "DeepAPF.json",
    "Bi-TGCF":  "Bi-TGCF.json",
    "DeepFM":   "DeepFM.json",
}

_YEAR_RE = re.compile(r"\((\d{4})\)")

app = FastAPI(title="CrossRec API", version="2.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_list_field(value: Optional[str], max_items: int = 5) -> str:
    """Turn a JSON-encoded list (or raw string) into a comma-separated string."""
    if not value:
        return ""
    try:
        parsed = _json.loads(value)
        if isinstance(parsed, list):
            return ", ".join(str(x) for x in parsed[:max_items])
    except Exception:
        pass
    return str(value)[:200]


def _item_to_out(item: dict, score: float = 0.0, reason: str = "") -> dict:
    year_m = _YEAR_RE.search(item.get("title") or "")
    return {
        "idx":          item.get("idx", 0),
        "external_id":  item.get("external_id", ""),
        "title":        item.get("title", ""),
        "domain":       item.get("domain", ""),
        "genres":       _parse_list_field(item.get("categories"), max_items=3),
        "tags":         _parse_list_field(item.get("features"), max_items=5),
        "image_url":    item.get("image_url") or "",
        "description":  item.get("description") or "",
        "avg_rating":   item.get("avg_rating"),
        "rating_count": item.get("rating_count", 0),
        "year":         year_m.group(1) if year_m else "",
        "score":        score,
        "reason":       reason,
    }


def _item_to_detail(item: dict) -> dict:
    year_m = _YEAR_RE.search(item.get("title") or "")
    return {
        "idx":          item.get("idx", 0),
        "external_id":  item.get("external_id", ""),
        "title":        item.get("title", ""),
        "domain":       item.get("domain", ""),
        "genres":       _parse_list_field(item.get("categories"), max_items=3),
        "tags":         _parse_list_field(item.get("features"), max_items=5),
        "image_url":    item.get("image_url") or "",
        "description":  item.get("description") or "",
        "avg_rating":   item.get("avg_rating"),
        "rating_count": item.get("rating_count", 0),
        "year":         year_m.group(1) if year_m else "",
    }


def _user_to_sample(user: dict) -> dict:
    return {
        "id":            user["id"],
        "external_id":   user["external_id"],
        "name":          user["name"],
        "avatar":        user["avatar"],
        "taste_summary": user["taste_summary"],
        "total_ratings": user["total_ratings"],
        "avg_rating":    round(float(user.get("avg_rating") or 0), 2),
    }


def _build_rec_rows(user_external_id: str, user_id: int, user_name: str) -> dict:
    """Generate recommendation rows for a user."""
    algo_configs = [
        ("mf",        "Personalized Picks",      "Matrix Factorization"),
        ("lightgcn",  "Graph-Based Picks",       "LightGCN (graph model)"),
        ("cmf",       "Cross-Domain Picks",      "Collective Matrix Factorization"),
        ("deepapf",   "Deep Cross-Domain Picks", "Deep APF model"),
        ("bi_tgcf",   "Sequence-Aware Picks",    "Bi-TGCF model"),
        ("deepfm",    "Feature-Powered Picks",   "DeepFM model"),
        ("ncf",       "Neural Picks",            "Neural Collaborative Filtering"),
    ]

    rows = []

    # ── SBERT content-based row: "Because You Rated" ──────────────────────────
    # Seeded from the user's last 3 rated items so it reflects recent taste.
    if "sbert" in _rec_service.embeddings:
        last_ratings = db_service.get_user_ratings(user_external_id, limit=3)
        seed_ids = [r["item_id"] for r in last_ratings]
        if seed_ids:
            all_rated_ids = {
                r["item_id"]
                for r in db_service.get_user_ratings(user_external_id, limit=1000)
            }
            sbert_recs = _rec_service.get_sbert_recommendations_from_seeds(
                seed_ids, exclude_ids=all_rated_ids, limit=15
            )
            if sbert_recs:
                item_map = db_service.get_items_bulk([r["item_id"] for r in sbert_recs])
                sbert_items_out = [
                    _item_to_out(item_map[r["item_id"]], score=r["score"],
                                 reason="Content Similarity (SBERT)")
                    for r in sbert_recs
                    if r["item_id"] in item_map
                ]
                if sbert_items_out:
                    rows.append({
                        "key":      "sbert",
                        "title":    "Because You Rated",
                        "subtitle": "Semantically similar to your recent ratings",
                        "items":    sbert_items_out,
                    })

    # ── Collaborative-filtering rows ───────────────────────────────────────────
    for algo, title, subtitle in algo_configs:
        if algo not in _rec_service.embeddings:
            continue
        recs = _rec_service.get_recommendations(user_external_id, algorithm=algo, limit=12)
        if not recs:
            continue

        item_ids = [r["item_id"] for r in recs]
        item_map = db_service.get_items_bulk(item_ids)

        items_out = []
        for rec in recs:
            item = item_map.get(rec["item_id"])
            if item:
                items_out.append(_item_to_out(item, score=rec.get("score", 0.0), reason=subtitle))

        if items_out:
            rows.append({"key": algo, "title": title, "subtitle": subtitle, "items": items_out})

    # Trending fallback row if we have no embedding rows
    if not rows:
        trending = db_service.get_trending_items(limit=12)
        if trending:
            rows.append({
                "key":      "trending",
                "title":    "Popular Right Now",
                "subtitle": "Most rated items",
                "items":    [_item_to_out(it, reason="Trending") for it in trending],
            })

    return {"user_id": user_id, "user_name": user_name, "rows": rows}


# ── Benchmark results ────────────────────────────────────────────────────────

@app.get("/api/results")
def get_results():
    out = {}
    for name, fname in _RESULT_FILES.items():
        path = _RESULTS_DIR / fname
        if path.exists():
            with open(path) as f:
                out[name] = _json.load(f)
    return out


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return db_service.health_check()


# ── Users ─────────────────────────────────────────────────────────────────────

@app.get("/api/users")
def list_users(
    limit: int = Query(20, ge=1, le=200),
    min_ratings: int = Query(0, ge=0),
    max_ratings: int = Query(0, ge=0),
):
    # Over-fetch to get enough mapped users (embeddings cover ~37k of 136k)
    users = db_service.get_users(limit=5000, min_ratings=min_ratings, max_ratings=max_ratings)
    known = _rec_service.user_to_idx
    mapped = [u for u in users if u["external_id"] in known][:limit]
    return [_user_to_sample(u) for u in mapped]


class CreateUserIn(BaseModel):
    name: str


@app.post("/api/users", status_code=201)
def create_user(body: CreateUserIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Name must not be empty")
    user = db_service.create_user(name)
    if not user:
        raise HTTPException(500, "Failed to create user")
    return _user_to_sample(user)


@app.get("/api/users/{user_id}")
def get_user(user_id: int):
    user = db_service.get_user(user_id)
    if not user:
        raise HTTPException(404, "User not found")
    ratings_raw = db_service.get_user_ratings_by_id(user_id, limit=50)
    ratings = [
        {
            "item_id":   r["item_id"],
            "item_idx":  r.get("item_idx"),
            "title":     r.get("title", ""),
            "domain":    r.get("domain", ""),
            "rating":    r["rating"],
            "image_url": r.get("image_url") or "",
            "genres":    _parse_list_field(r.get("categories"), max_items=3),
        }
        for r in ratings_raw
    ]
    return {**_user_to_sample(user), "ratings": ratings}


# ── Recommendations ───────────────────────────────────────────────────────────

@app.get("/api/recommendations/{user_id}")
def get_recommendations(user_id: int):
    user = db_service.get_user(user_id)
    if not user:
        raise HTTPException(404, "User not found")
    return _build_rec_rows(user["external_id"], user["id"], user["name"])


# ── Items ─────────────────────────────────────────────────────────────────────

@app.get("/api/items/search")
def search_items(
    q: str = "",
    limit: int = Query(20, ge=1, le=100),
    user_id: Optional[int] = None,
    domain: str = "",
):
    results = db_service.search_items(q, domain=domain, limit=limit)
    total = len(results)
    # If user_id is provided, include user's past rating in the `score` field
    # so the frontend can show "Your rating" badge without changing types.
    rating_map = db_service.get_user_rating_map_by_idx(user_id) if user_id is not None else {}
    items_out = []
    for it in results:
        rating = float(rating_map.get(int(it.get("idx", -1)), 0.0)) if rating_map else 0.0
        items_out.append(_item_to_out(it, score=rating))
    return {"items": items_out, "total": total}


@app.get("/api/items/{item_idx}")
def get_item(item_idx: int):
    item = db_service.get_item_by_idx(item_idx)
    if not item:
        raise HTTPException(404, "Item not found")
    return _item_to_detail(item)


@app.get("/api/items/{item_idx}/similar")
def get_similar_items(item_idx: int, limit: int = Query(10, ge=1, le=50)):
    """Return items semantically similar to the given item via SBERT content embeddings.

    Returns same-domain and cross-domain results separately.
    """
    anchor = db_service.get_item_by_idx(item_idx)
    if not anchor:
        raise HTTPException(404, "Item not found")

    anchor_domain = anchor.get("domain", "movie")
    same_recs, cross_recs = _rec_service.get_similar_by_content_split(
        anchor["external_id"], anchor_domain, limit=limit
    )

    if not same_recs and not cross_recs:
        # Fallback: same-domain popular items when SBERT embeddings aren't loaded yet
        fallback = db_service.get_similar_items_by_idx(item_idx, limit=limit)
        return {"items": [_item_to_out(it, reason="Popular in category") for it in fallback], "cross_domain_items": [], "total": len(fallback)}

    all_recs = same_recs + cross_recs
    item_map = db_service.get_items_bulk([r["item_id"] for r in all_recs])

    def _to_out(r: dict) -> Optional[dict]:
        it = item_map.get(r["item_id"])
        return _item_to_out(it, score=r["score"], reason="Content Similarity (SBERT)") if it else None

    same_out = [o for r in same_recs if (o := _to_out(r)) is not None]
    cross_out = [o for r in cross_recs if (o := _to_out(r)) is not None]
    return {"items": same_out, "cross_domain_items": cross_out, "total": len(same_out) + len(cross_out)}


@app.get("/api/items/{item_idx}/graph")
def get_item_graph(item_idx: int, user_id: Optional[int] = None):
    center = db_service.get_item_by_idx(item_idx)
    if not center:
        raise HTTPException(404, "Item not found")

    center_user_rating = None
    if user_id is not None:
        center_user_rating = db_service.get_user_rating_for_item_idx(user_id, item_idx)

    nodes = [
        {
            "id":          center["idx"],
            "label":       center["title"],
            "domain":      center["domain"],
            "type":        "center",
            "genres":      _parse_list_field(center.get("categories"), 3),
            "tags":        _parse_list_field(center.get("features"), 5),
            "image_url":   center.get("image_url") or "",
            "avg_rating":  center.get("avg_rating"),
            **({"user_rating": center_user_rating} if center_user_rating is not None else {}),
        }
    ]
    edges = []

    # Related items (same domain, top by rating)
    related = db_service.get_similar_items_by_idx(item_idx, limit=8)
    for rel in related:
        nodes.append({
            "id":         rel["idx"],
            "label":      rel["title"],
            "domain":     rel["domain"],
            "type":       "related",
            "genres":     _parse_list_field(rel.get("categories"), 3),
            "tags":       _parse_list_field(rel.get("features"), 5),
            "image_url":  rel.get("image_url") or "",
            "avg_rating": rel.get("avg_rating"),
        })
        edges.append({
            "source": center["idx"],
            "target": rel["idx"],
            "weight": 0.5,
            "label":  "similar",
        })

    # User-rated items (if user supplied)
    if user_id is not None:
        user = db_service.get_user(user_id)
        if user:
            rated = db_service.get_user_ratings(user["external_id"], limit=6)
            for r in rated:
                iidx = r.get("item_idx")
                if iidx is None or iidx == item_idx:
                    continue
                nodes.append({
                    "id":           iidx,
                    "label":        r.get("title", ""),
                    "domain":       r.get("domain", ""),
                    "type":         "rated",
                    "genres":       _parse_list_field(r.get("categories"), 3),
                    "tags":         "",
                    "image_url":    r.get("image_url") or "",
                    "avg_rating":   None,
                    "user_rating":  r["rating"],
                })
                edges.append({
                    "source": center["idx"],
                    "target": iidx,
                    "weight": r["rating"] / 5.0,
                    "label":  "rated",
                })

    explanation_text = (
        f"{center['title']} is a {center['domain']} with {center.get('rating_count', 0)} ratings"
        + (f" and an average score of {center['avg_rating']:.1f}" if center.get("avg_rating") else "")
        + "."
    )
    return {"nodes": nodes, "edges": edges, "explanation_text": explanation_text}


@app.get("/api/items/{item_idx}/explanation")
def get_item_explanation(item_idx: int, user_id: Optional[int] = None):
    item = db_service.get_item_by_idx(item_idx)
    if not item:
        raise HTTPException(404, "Item not found")

    reasons = [
        {
            "type":   "domain",
            "text":   f"Popular {item['domain']} with {item.get('rating_count', 0)} ratings",
            "weight": 0.4,
        },
        {
            "type":   "genre",
            "text":   f"Genres: {_parse_list_field(item.get('categories'), 3) or 'N/A'}",
            "weight": 0.3,
        },
    ]
    if item.get("avg_rating"):
        reasons.append({
            "type":   "rating",
            "text":   f"Community score: {item['avg_rating']:.1f} / 5",
            "weight": 0.3,
        })

    if user_id is not None:
        user = db_service.get_user(user_id)
        if user:
            rated = db_service.get_user_ratings(user["external_id"], limit=100)
            same_domain = [r for r in rated if r.get("domain") == item["domain"]]
            if same_domain:
                reasons.append({
                    "type":   "history",
                    "text":   f"You've rated {len(same_domain)} {item['domain']}(s) before",
                    "weight": 0.5,
                    "source_item_idx": same_domain[0].get("item_idx"),
                })

    summary = (
        f"Recommended because it's a well-rated {item['domain']} "
        + (f"in {_parse_list_field(item.get('categories'), 1)}" if item.get("categories") else "")
        + "."
    )
    return {"reasons": reasons, "summary": summary}


# ── Ratings ───────────────────────────────────────────────────────────────────

class RatingIn(BaseModel):
    user_id: int
    item_idx: int
    rating: float


@app.post("/api/ratings", status_code=201)
def submit_rating(body: RatingIn):
    if not (1.0 <= body.rating <= 5.0):
        raise HTTPException(422, "Rating must be between 1 and 5")
    ok = db_service.add_rating_by_idx(body.user_id, body.item_idx, body.rating)
    if not ok:
        raise HTTPException(500, "Failed to save rating")
    return {"success": True, "message": "Rating saved"}


# ── Retrain ───────────────────────────────────────────────────────────────────

import logging as _logging
_retrain_logger = _logging.getLogger(__name__)

@app.post("/api/retrain")
def retrain():
    """Retrain fast models (MF SGD, < 30s) on all current DB ratings and hot-swap embeddings."""
    try:
        result = _rec_service.retrain_fast_models()
        return {"status": "done", **result}
    except Exception as exc:
        _retrain_logger.error("Retraining failed: %s", exc)
        raise HTTPException(500, f"Retraining failed: {exc}")


# ── Search & Trending (legacy) ────────────────────────────────────────────────

@app.get("/api/search")
def search_legacy(q: str = "", domain: str = "", limit: int = Query(20, ge=1, le=100)):
    return db_service.search_items(q, domain=domain, limit=limit)


@app.get("/api/trending")
def trending(domain: str = "", limit: int = Query(10, ge=1, le=100)):
    items = db_service.get_trending_items(domain=domain, limit=limit)
    return [_item_to_out(it) for it in items]
