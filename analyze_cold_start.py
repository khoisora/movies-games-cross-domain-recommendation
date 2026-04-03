#!/usr/bin/env python3
"""Analyze cold-start user characteristics and cross-domain challenges."""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add ml to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.scripts.benchmarks.benchmark_common import load_cross_domain_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def analyze_cold_start_characteristics():
    """Analyze why cross-domain might not beat single-domain for cold start."""
    
    # Load data with overlap_min_interactions=0 (all users)
    data = load_cross_domain_split(target_domain="game", max_eval_users=None, overlap_min_interactions=0)
    
    # Get user interaction counts
    user_movie_count = {}
    user_game_count = {}
    
    # Count interactions per user per domain
    for _, row in data.cross_train.iterrows():
        user_id = row['user_id']
        domain = row['domain']
        
        if domain == 'movie':
            user_movie_count[user_id] = user_movie_count.get(user_id, 0) + 1
        elif domain == 'game':
            user_game_count[user_id] = user_game_count.get(user_id, 0) + 1
    
    # Analyze cold-start users
    cold_start_stats = {
        'super_cold_start': [],
        'cdr_cold_start': [],
        'sparse_target': [],
        'single_domain_only': []
    }
    
    idx_to_user = {v: k for k, v in data.user_to_idx.items()}
    
    for uid_idx in data.eval_user_indices:
        uid_str = idx_to_user[uid_idx]
        mc = user_movie_count.get(uid_str, 0)
        gc = user_game_count.get(uid_str, 0)
        
        target_count = gc  # games
        source_count = mc  # movies
        
        user_stats = {
            'user_id': uid_str,
            'movie_count': mc,
            'game_count': gc,
            'target_count': target_count,
            'source_count': source_count
        }
        
        if target_count == 1:
            if source_count >= 5:
                cold_start_stats['super_cold_start'].append(user_stats)
            else:
                cold_start_stats['sparse_target'].append(user_stats)
        elif target_count <= 5:
            if source_count >= 10:
                cold_start_stats['cdr_cold_start'].append(user_stats)
            else:
                cold_start_stats['sparse_target'].append(user_stats)
        else:
            # Not cold start
            pass
    
    # Analyze characteristics
    print("🔍 COLD-START USER CHARACTERISTICS ANALYSIS")
    print("=" * 60)
    
    for group_name, users in cold_start_stats.items():
        if not users:
            continue
            
        print(f"\n📊 {group_name.upper()} ({len(users)} users):")
        
        # Calculate statistics
        movie_counts = [u['movie_count'] for u in users]
        game_counts = [u['game_count'] for u in users]
        
        print(f"  Movies: mean={np.mean(movie_counts):.1f}, median={np.median(movie_counts):.1f}, max={max(movie_counts)}")
        print(f"  Games:  mean={np.mean(game_counts):.1f}, median={np.median(game_counts):.1f}, max={max(game_counts)}")
        
        # Show sample users
        print(f"  Sample users:")
        for i, user in enumerate(users[:3]):
            print(f"    User {user['user_id']}: Movies={user['movie_count']}, Games={user['game_count']}")
    
    print("\n🎯 WHY CROSS-DOMAIN MIGHT NOT BEAT SINGLE-DOMAIN")
    print("=" * 60)
    
    # Analyze challenges
    cdr_users = cold_start_stats['cdr_cold_start']
    if cdr_users:
        print(f"\n1. CDR COLD-START CHALLENGES ({len(cdr_users)} users):")
        
        # Source domain quality
        source_diversity = []
        source_strength = []
        for user in cdr_users:
            source_diversity.append(user['movie_count'])
            source_strength.append(user['movie_count'] / 10)  # Normalized
        
        print(f"   • Source diversity: mean={np.mean(source_diversity):.1f} interactions")
        print(f"   • Target sparsity: mean={np.mean([u['game_count'] for u in cdr_users]):.1f} interactions")
        print(f"   • Transfer difficulty: High (rich source → very sparse target)")
    
    sparse_users = cold_start_stats['sparse_target']
    if sparse_users:
        print(f"\n2. SPARSE TARGET CHALLENGES ({len(sparse_users)} users):")
        
        target_counts = [u['game_count'] for u in sparse_users]
        source_counts = [u['movie_count'] for u in sparse_users]
        
        print(f"   • Target sparsity: mean={np.mean(target_counts):.1f} interactions")
        print(f"   • Source weakness: mean={np.mean(source_counts):.1f} interactions")
        print(f"   • Transfer difficulty: Very high (weak source + sparse target)")
    
    super_cold_users = cold_start_stats['super_cold_start']
    if super_cold_users:
        print(f"\n3. SUPER COLD-START CHALLENGES ({len(super_cold_users)} users):")
        
        print(f"   • Target interactions: Exactly 1 game interaction")
        print(f"   • Source strength: mean={np.mean([u['movie_count'] for u in super_cold_users]):.1f} interactions")
        print(f"   • Transfer difficulty: Extreme (1 target interaction = almost zero-shot)")
    
    print(f"\n📈 KEY INSIGHTS:")
    print(f"   • Total cold-start users: {sum(len(users) for users in cold_start_stats.values())}")
    print(f"   • Ideal CDR users (cdr_cold_start): {len(cdr_users)}")
    print(f"   • Challenging users (sparse + super_cold): {len(sparse_users) + len(super_cold_users)}")
    print(f"   • Cross-domain only helps when source is rich AND relevant")
    
    print(f"\n🎯 WHY SINGLE-DOMAIN CAN COMPETE:")
    print(f"   1. SIMPLICITY: No transfer learning complexity")
    print(f"   2. FOCUS: Learns target domain patterns directly")
    print(f"   3. NOISE-FREE: No irrelevant source domain interference")
    print(f"   4. EFFICIENT: Faster training, less overfitting risk")
    print(f"   5. ROBUST: Works when source-target relationship is weak")

if __name__ == "__main__":
    analyze_cold_start_characteristics()
