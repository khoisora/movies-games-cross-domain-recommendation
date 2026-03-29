"""Recommendation service using SQLite and trained model artifacts."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity

from backend.db.database import db_service

logger = logging.getLogger(__name__)

class RecommendationService:
    """Service for generating recommendations using trained models and SQLite."""
    
    def __init__(self, artifacts_dir: str = "../artifacts/demo"):
        self.artifacts_dir = Path(artifacts_dir)
        self.user_to_idx = None
        self.idx_to_item = None
        self.item_to_idx = None
        self.embeddings = {}
        self._load_mappings()
        self._load_embeddings()
    
    def _load_mappings(self):
        """Load user and item mappings."""
        try:
            # Load mappings from demo artifacts
            mappings_file = self.artifacts_dir / "mappings.json"
            if mappings_file.exists():
                import json
                with open(mappings_file, 'r') as f:
                    mappings = json.load(f)
                    self.user_to_idx = mappings.get('user_to_idx', {})
                    self.idx_to_item = {int(k): v for k, v in mappings.get('idx_to_item', {}).items()}
                    self.item_to_idx = {v: k for k, v in self.idx_to_item.items()}
                    logger.info(f"Loaded mappings: {len(self.user_to_idx)} users, {len(self.idx_to_item)} items")
            else:
                logger.warning("Mappings file not found, using database fallback")
                self._create_mappings_from_db()
        except Exception as e:
            logger.error(f"Failed to load mappings: {e}")
            self._create_mappings_from_db()
    
    def _create_mappings_from_db(self):
        """Create mappings from database as fallback."""
        users = db_service.get_users(limit=10000)  # Limit for performance
        items = db_service.get_items(limit=10000)
        
        self.user_to_idx = {user['external_id']: idx for idx, user in enumerate(users)}
        self.idx_to_item = {idx: item['external_id'] for idx, item in enumerate(items)}
        self.item_to_idx = {item['external_id']: idx for idx, item in enumerate(items)}
        
        logger.info(f"Created DB mappings: {len(self.user_to_idx)} users, {len(self.idx_to_item)} items")
    
    def _load_embeddings(self):
        """Load trained model embeddings."""
        models = ['mf', 'ncf', 'lightgcn', 'cmf', 'emcdr']
        
        for model in models:
            try:
                user_emb_file = self.artifacts_dir / f"{model}_user.npy"
                item_emb_file = self.artifacts_dir / f"{model}_item.npy"
                
                if user_emb_file.exists() and item_emb_file.exists():
                    user_embeddings = np.load(user_emb_file)
                    item_embeddings = np.load(item_emb_file)
                    
                    self.embeddings[model] = {
                        'user': user_embeddings,
                        'item': item_embeddings
                    }
                    logger.info(f"Loaded {model} embeddings: users={user_embeddings.shape[0]}, items={item_embeddings.shape[0]}")
                else:
                    logger.warning(f"Embeddings not found for {model}")
            except Exception as e:
                logger.error(f"Failed to load {model} embeddings: {e}")
    
    def get_recommendations(self, user_external_id: str, algorithm: str = 'mf', limit: int = 20) -> List[Dict[str, Any]]:
        """Get recommendations for a user using specified algorithm."""
        try:
            # Check if user exists in mappings
            if user_external_id not in self.user_to_idx:
                logger.warning(f"User {user_external_id} not found in mappings")
                return self._get_popular_recommendations(algorithm, limit)
            
            user_idx = self.user_to_idx[user_external_id]
            
            # Get recommendations based on algorithm
            if algorithm == 'mf' and 'mf' in self.embeddings:
                return self._get_mf_recommendations(user_idx, limit)
            elif algorithm == 'ncf' and 'ncf' in self.embeddings:
                return self._get_ncf_recommendations(user_idx, limit)
            elif algorithm == 'lightgcn' and 'lightgcn' in self.embeddings:
                return self._get_lightgcn_recommendations(user_idx, limit)
            elif algorithm == 'cmf' and 'cmf' in self.embeddings:
                return self._get_cmf_recommendations(user_idx, limit)
            elif algorithm == 'emcdr' and 'emcdr' in self.embeddings:
                return self._get_emcdr_recommendations(user_idx, limit)
            elif algorithm == 'hybrid':
                return self._get_hybrid_recommendations(user_idx, limit)
            else:
                logger.warning(f"Algorithm {algorithm} not available, using popular recommendations")
                return self._get_popular_recommendations(algorithm, limit)
                
        except Exception as e:
            logger.error(f"Failed to get recommendations: {e}")
            return self._get_popular_recommendations(algorithm, limit)
    
    def _get_mf_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get Matrix Factorization recommendations."""
        user_emb = self.embeddings['mf']['user'][user_idx]
        item_emb = self.embeddings['mf']['item']
        
        # Compute scores
        scores = np.dot(item_emb, user_emb)
        
        # Get user's rated items to exclude them
        user_external_id = list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)]
        user_ratings = db_service.get_user_ratings(user_external_id, limit=1000)
        rated_items = {r['item_external_id'] for r in user_ratings}
        
        # Get top recommendations
        top_indices = np.argsort(scores)[::-1][:limit + len(rated_items)]
        
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
                
            item_external_id = self.idx_to_item.get(idx)
            if item_external_id and item_external_id not in rated_items:
                item = db_service.get_item(item_external_id)
                if item:
                    recommendations.append({
                        'item_external_id': item_external_id,
                        'title': item['title'],
                        'description': item['description'],
                        'domain': item['domain'],
                        'image_url': item['image_url'],
                        'score': float(scores[idx]),
                        'algorithm': 'mf'
                    })
        
        return recommendations
    
    def _get_ncf_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get NCF recommendations (similar to MF but using NCF embeddings)."""
        user_emb = self.embeddings['ncf']['user'][user_idx]
        item_emb = self.embeddings['ncf']['item']
        
        # Compute scores (simplified - in real NCF would use neural network)
        scores = np.dot(item_emb, user_emb)
        
        # Get user's rated items to exclude them
        user_external_id = list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)]
        user_ratings = db_service.get_user_ratings(user_external_id, limit=1000)
        rated_items = {r['item_external_id'] for r in user_ratings}
        
        # Get top recommendations
        top_indices = np.argsort(scores)[::-1][:limit + len(rated_items)]
        
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
                
            item_external_id = self.idx_to_item.get(idx)
            if item_external_id and item_external_id not in rated_items:
                item = db_service.get_item(item_external_id)
                if item:
                    recommendations.append({
                        'item_external_id': item_external_id,
                        'title': item['title'],
                        'description': item['description'],
                        'domain': item['domain'],
                        'image_url': item['image_url'],
                        'score': float(scores[idx]),
                        'algorithm': 'ncf'
                    })
        
        return recommendations
    
    def _get_lightgcn_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get LightGCN recommendations."""
        user_emb = self.embeddings['lightgcn']['user'][user_idx]
        item_emb = self.embeddings['lightgcn']['item']
        
        # Compute scores
        scores = np.dot(item_emb, user_emb)
        
        # Get user's rated items to exclude them
        user_external_id = list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)]
        user_ratings = db_service.get_user_ratings(user_external_id, limit=1000)
        rated_items = {r['item_external_id'] for r in user_ratings}
        
        # Get top recommendations
        top_indices = np.argsort(scores)[::-1][:limit + len(rated_items)]
        
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
                
            item_external_id = self.idx_to_item.get(idx)
            if item_external_id and item_external_id not in rated_items:
                item = db_service.get_item(item_external_id)
                if item:
                    recommendations.append({
                        'item_external_id': item_external_id,
                        'title': item['title'],
                        'description': item['description'],
                        'domain': item['domain'],
                        'image_url': item['image_url'],
                        'score': float(scores[idx]),
                        'algorithm': 'lightgcn'
                    })
        
        return recommendations
    
    def _get_cmf_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get Collective Matrix Factorization recommendations."""
        user_emb = self.embeddings['cmf']['user'][user_idx]
        item_emb = self.embeddings['cmf']['item']
        
        # Compute scores
        scores = np.dot(item_emb, user_emb)
        
        # Get user's rated items to exclude them
        user_external_id = list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)]
        user_ratings = db_service.get_user_ratings(user_external_id, limit=1000)
        rated_items = {r['item_external_id'] for r in user_ratings}
        
        # Get top recommendations
        top_indices = np.argsort(scores)[::-1][:limit + len(rated_items)]
        
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
                
            item_external_id = self.idx_to_item.get(idx)
            if item_external_id and item_external_id not in rated_items:
                item = db_service.get_item(item_external_id)
                if item:
                    recommendations.append({
                        'item_external_id': item_external_id,
                        'title': item['title'],
                        'description': item['description'],
                        'domain': item['domain'],
                        'image_url': item['image_url'],
                        'score': float(scores[idx]),
                        'algorithm': 'cmf'
                    })
        
        return recommendations
    
    def _get_emcdr_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get EMCDR recommendations."""
        user_emb = self.embeddings['emcdr']['user'][user_idx]
        item_emb = self.embeddings['emcdr']['item']
        
        # Compute scores
        scores = np.dot(item_emb, user_emb)
        
        # Get user's rated items to exclude them
        user_external_id = list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)]
        user_ratings = db_service.get_user_ratings(user_external_id, limit=1000)
        rated_items = {r['item_external_id'] for r in user_ratings}
        
        # Get top recommendations
        top_indices = np.argsort(scores)[::-1][:limit + len(rated_items)]
        
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
                
            item_external_id = self.idx_to_item.get(idx)
            if item_external_id and item_external_id not in rated_items:
                item = db_service.get_item(item_external_id)
                if item:
                    recommendations.append({
                        'item_external_id': item_external_id,
                        'title': item['title'],
                        'description': item['description'],
                        'domain': item['domain'],
                        'image_url': item['image_url'],
                        'score': float(scores[idx]),
                        'algorithm': 'emcdr'
                    })
        
        return recommendations
    
    def _get_hybrid_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get hybrid recommendations combining multiple algorithms."""
        all_recommendations = {}
        
        # Get recommendations from multiple algorithms
        algorithms = ['mf', 'lightgcn', 'cmf']
        weights = {'mf': 0.4, 'lightgcn': 0.4, 'cmf': 0.2}
        
        for algo in algorithms:
            if algo in self.embeddings:
                try:
                    recs = self.get_recommendations(
                        list(self.user_to_idx.keys())[list(self.user_to_idx.values()).index(user_idx)],
                        algo,
                        limit * 2  # Get more to have better combination
                    )
                    
                    for rec in recs:
                        item_id = rec['item_external_id']
                        if item_id not in all_recommendations:
                            all_recommendations[item_id] = {
                                'item_external_id': item_id,
                                'title': rec['title'],
                                'description': rec['description'],
                                'domain': rec['domain'],
                                'image_url': rec['image_url'],
                                'scores': {}
                            }
                        all_recommendations[item_id]['scores'][algo] = rec['score']
                        
                except Exception as e:
                    logger.error(f"Failed to get {algo} recommendations for hybrid: {e}")
        
        # Combine scores
        final_recommendations = []
        for item_id, rec_data in all_recommendations.items():
            combined_score = 0
            total_weight = 0
            
            for algo, score in rec_data['scores'].items():
                if algo in weights:
                    combined_score += score * weights[algo]
                    total_weight += weights[algo]
            
            if total_weight > 0:
                final_recommendations.append({
                    **rec_data,
                    'score': combined_score / total_weight,
                    'algorithm': 'hybrid'
                })
        
        # Sort by combined score and return top recommendations
        final_recommendations.sort(key=lambda x: x['score'], reverse=True)
        return final_recommendations[:limit]
    
    def _get_popular_recommendations(self, algorithm: str, limit: int) -> List[Dict[str, Any]]:
        """Get popular items as fallback recommendations."""
        try:
            trending_items = db_service.get_trending_items(limit=limit)
            
            recommendations = []
            for item in trending_items:
                recommendations.append({
                    'item_external_id': item['external_id'],
                    'title': item['title'],
                    'description': item['description'],
                    'domain': item['domain'],
                    'image_url': item['image_url'],
                    'score': float(item['rating_count'] or 0),
                    'algorithm': f'popular_{algorithm}'
                })
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to get popular recommendations: {e}")
            return []

# Global recommendation service instance
recommendation_service = RecommendationService()
