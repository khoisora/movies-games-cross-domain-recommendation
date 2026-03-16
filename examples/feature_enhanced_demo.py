"""Demo: Feature-Enhanced Recommender Systems.

Shows how to extend MF and Multi-VAE with item features like
descriptions, tags, and genres for better recommendations.
"""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from ml.models.feature_enhanced_mf import FeatureMatrixFactorization
from ml.models.conditional_vae import ConditionalMultiVAE


def create_sample_data():
    """Create sample interactions and item features."""
    
    # Sample interactions
    interactions = pd.DataFrame({
        'user_external_id': [f'user_{i}' for i in range(100) for _ in range(np.random.randint(5, 20))],
        'item_external_id': [f'item_{i}' for i in range(50) for _ in range(np.random.randint(10, 30))],
        'rating': np.random.uniform(1, 5, 1000),
    })
    
    # Sample item metadata
    item_metadata = {
        f'item_{i}': {
            'title': f'Movie/Game {i}',
            'description': f'Action-packed adventure movie with thrilling scenes and compelling storyline. Genre: {"Action" if i % 2 == 0 else "Comedy"}',
            'tags': f'{"action,adventure" if i % 2 == 0 else "comedy,romance"}',
            'genre': 'Action' if i % 2 == 0 else 'Comedy',
        }
        for i in range(50)
    }
    
    return interactions, item_metadata


def compute_text_features(item_metadata: dict, model_name: str = 'all-MiniLM-L6-v2') -> np.ndarray:
    """Compute Sentence-BERT embeddings for item descriptions."""
    print(f"Loading text model: {model_name}")
    model = SentenceTransformer(model_name)
    
    # Combine title, description, and tags
    texts = []
    item_ids = sorted(item_metadata.keys())
    
    for item_id in item_ids:
        meta = item_metadata[item_id]
        text = f"{meta['title']}. {meta['description']}. Tags: {meta['tags']}"
        texts.append(text)
    
    print("Computing text embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Computed {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
    
    return embeddings


def demo_feature_enhanced_mf():
    """Demo Feature-Enhanced Matrix Factorization."""
    print("\n=== Feature-Enhanced MF Demo ===")
    
    interactions, item_metadata = create_sample_data()
    item_features = compute_text_features(item_metadata)
    
    # Create mappings
    users = sorted(interactions['user_external_id'].unique())
    items = sorted(interactions['item_external_id'].unique())
    user_to_idx = {uid: i for i, uid in enumerate(users)}
    item_to_idx = {iid: i for i, iid in enumerate(items)}
    
    # Initialize model
    model = FeatureMatrixFactorization(
        num_users=len(users),
        num_items=len(items),
        collaborative_dim=32,
        content_dim=item_features.shape[1],
        hidden_dim=128,
        device='cpu',
    )
    
    # Set item features
    model.set_item_features(item_features)
    
    # Train
    print("Training Feature-Enhanced MF...")
    metrics = model.fit(
        interactions, user_to_idx, item_to_idx,
        epochs=10, lr=0.01, batch_size=32
    )
    print(f"Training loss: {metrics['final_loss']:.4f}")
    
    # Generate recommendations
    user_idx = 0
    recommendations = model.recommend(user_idx, top_k=5)
    print(f"\nTop 5 recommendations for user {users[user_idx]}:")
    for item_idx, score in recommendations:
        item_id = items[item_idx]
        meta = item_metadata[item_id]
        print(f"  {item_id}: {meta['title']} (score: {score:.3f})")
        print(f"    Genre: {meta['genre']}")
    
    # Demonstrate real-time update
    print("\n=== Real-time Update Demo ===")
    new_user_idx = len(users) - 1
    new_item_idx = len(items) - 1
    
    print(f"Updating interaction for user {users[new_user_idx]} with item {items[new_item_idx]}")
    model.online_update(new_user_idx, new_item_idx, rating=5.0, lr=0.01)
    
    # Get updated recommendations
    updated_recs = model.recommend(new_user_idx, top_k=3)
    print("Updated recommendations:")
    for item_idx, score in updated_recs:
        item_id = items[item_idx]
        meta = item_metadata[item_id]
        print(f"  {item_id}: {meta['title']} (score: {score:.3f})")


def demo_conditional_vae():
    """Demo Conditional Multi-VAE."""
    print("\n=== Conditional Multi-VAE Demo ===")
    
    interactions, item_metadata = create_sample_data()
    item_features = compute_text_features(item_metadata)
    
    # Create mappings
    users = sorted(interactions['user_external_id'].unique())
    items = sorted(interactions['item_external_id'].unique())
    user_to_idx = {uid: i for i, uid in enumerate(users)}
    item_to_idx = {iid: i for i, iid in enumerate(items)}
    
    # Initialize model
    model = ConditionalMultiVAE(
        num_items=len(items),
        feature_dim=item_features.shape[1],
        hidden_dim=256,
        latent_dim=64,
        dropout=0.5,
        device='cpu',
    )
    
    # Set item features
    model.set_item_features(item_features)
    
    # Train
    print("Training Conditional Multi-VAE...")
    metrics = model.fit(
        interactions, user_to_idx, item_to_idx,
        epochs=15, lr=1e-3, batch_size=16,
        beta_max=0.2, anneal_steps=100
    )
    print(f"Training loss: {metrics['final_loss']:.4f}")
    
    # Generate recommendations
    user_idx = 0
    recommendations = model.recommend(user_idx, top_k=5)
    print(f"\nTop 5 recommendations for user {users[user_idx]}:")
    for item_idx, score in recommendations:
        item_id = items[item_idx]
        meta = item_metadata[item_id]
        print(f"  {item_id}: {meta['title']} (score: {score:.3f})")
        print(f"    Genre: {meta['genre']}")
        print(f"    Description: {meta['description'][:50]}...")


def compare_models():
    """Compare feature-enhanced vs original models."""
    print("\n=== Model Comparison ===")
    
    interactions, item_metadata = create_sample_data()
    item_features = compute_text_features(item_metadata)
    
    users = sorted(interactions['user_external_id'].unique())
    items = sorted(interactions['item_external_id'].unique())
    user_to_idx = {uid: i for i, uid in enumerate(users)}
    item_to_idx = {iid: i for i, iid in enumerate(items)}
    
    # Feature-Enhanced MF
    feature_mf = FeatureMatrixFactorization(
        num_users=len(users), num_items=len(items),
        collaborative_dim=32, content_dim=item_features.shape[1],
        device='cpu'
    )
    feature_mf.set_item_features(item_features)
    feature_mf.fit(interactions, user_to_idx, item_to_idx, epochs=5)
    
    # Conditional VAE
    cond_vae = ConditionalMultiVAE(
        num_items=len(items), feature_dim=item_features.shape[1],
        hidden_dim=128, latent_dim=32, device='cpu'
    )
    cond_vae.set_item_features(item_features)
    cond_vae.fit(interactions, user_to_idx, item_to_idx, epochs=5)
    
    # Compare recommendations for same user
    user_idx = 0
    
    print(f"\nRecommendations for user {users[user_idx]}:")
    
    print("\n--- Feature-Enhanced MF ---")
    for item_idx, score in feature_mf.recommend(user_idx, top_k=3):
        item_id = items[item_idx]
        meta = item_metadata[item_id]
        print(f"  {item_id}: {meta['title']} ({meta['genre']}) - {score:.3f}")
    
    print("\n--- Conditional Multi-VAE ---")
    for item_idx, score in cond_vae.recommend(user_idx, top_k=3):
        item_id = items[item_idx]
        meta = item_metadata[item_id]
        print(f"  {item_id}: {meta['title']} ({meta['genre']}) - {score:.3f}")


if __name__ == "__main__":
    print("Feature-Enhanced Recommender Systems Demo")
    print("=" * 50)
    
    # Run demos
    demo_feature_enhanced_mf()
    demo_conditional_vae()
    compare_models()
    
    print("\n" + "=" * 50)
    print("Demo completed!")
    print("\nKey Takeaways:")
    print("1. Feature-Enhanced MF supports real-time updates")
    print("2. Conditional Multi-VAE generates diverse, content-aware recommendations")
    print("3. Both models leverage item features for better recommendations")
    print("4. Choose based on your needs: speed (MF) vs diversity (VAE)")
