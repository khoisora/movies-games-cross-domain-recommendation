"""Tests for the 6 target ML model components.

Algorithms tested:
  Single-domain: MF, NCF/NeuMF, LightGCN
  Cross-domain:  CMF, EMCDR, Bi-TGCF
"""

import numpy as np
import pandas as pd
import pytest
import torch


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_interactions():
    """Small interactions DataFrame for fast tests."""
    rows = []
    for u in range(5):
        for i in range(8):
            if (u + i) % 3 != 0:
                continue
            rows.append({
                "user_external_id": f"u{u}",
                "item_external_id": f"i{i}",
                "rating": 3.0 + (u + i) % 3,
                "domain": "movie" if i < 4 else "game",
                "timestamp": 1000 + u * 10 + i,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_mappings(tiny_interactions):
    users = sorted(tiny_interactions["user_external_id"].unique())
    items = sorted(tiny_interactions["item_external_id"].unique())
    return {u: i for i, u in enumerate(users)}, {it: i for i, it in enumerate(items)}


# ── MF ────────────────────────────────────────────────────────────────────────

class TestMatrixFactorization:
    def test_predict_shape(self):
        from ml.models.matrix_factorization import MatrixFactorization
        mf = MatrixFactorization(num_users=10, num_items=20, embedding_dim=8)
        scores = mf.predict(user_idx=0)
        assert scores.shape == (20,)

    def test_recommend_returns_top_k(self):
        from ml.models.matrix_factorization import MatrixFactorization
        mf = MatrixFactorization(num_users=10, num_items=20, embedding_dim=8)
        recs = mf.recommend(user_idx=0, top_k=5)
        assert len(recs) == 5
        assert all(isinstance(r[0], int) for r in recs)
        assert all(isinstance(r[1], float) for r in recs)

    def test_recommend_excludes_items(self):
        from ml.models.matrix_factorization import MatrixFactorization
        mf = MatrixFactorization(num_users=10, num_items=20, embedding_dim=8)
        exclude = {0, 1, 2}
        recs = mf.recommend(user_idx=0, top_k=5, exclude_items=exclude)
        rec_ids = {r[0] for r in recs}
        assert len(rec_ids & exclude) == 0


# ── CMF ───────────────────────────────────────────────────────────────────────

class TestCMF:
    def test_fit_and_predict(self, tiny_interactions, tiny_mappings):
        from ml.models.cmf import CMF
        user_to_idx, item_to_idx = tiny_mappings
        cmf = CMF(num_users=len(user_to_idx), num_items=len(item_to_idx), embedding_dim=8)
        cmf.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=3, batch_size=16)
        scores = cmf.predict(0)
        assert scores.shape == (len(item_to_idx),)

    def test_embeddings_shape(self, tiny_interactions, tiny_mappings):
        from ml.models.cmf import CMF
        user_to_idx, item_to_idx = tiny_mappings
        cmf = CMF(num_users=len(user_to_idx), num_items=len(item_to_idx), embedding_dim=8)
        cmf.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=2, batch_size=16)
        assert cmf.get_user_embeddings().shape == (len(user_to_idx), 8)
        assert cmf.get_item_embeddings().shape == (len(item_to_idx), 8)


# ── NCF ───────────────────────────────────────────────────────────────────────

class TestNCF:
    def test_fit_and_recommend(self, tiny_interactions, tiny_mappings):
        from ml.models.ncf import NCF
        user_to_idx, item_to_idx = tiny_mappings
        ncf = NCF(num_users=len(user_to_idx), num_items=len(item_to_idx),
                   gmf_dim=8, mlp_dim=8, mlp_layers=(16,))
        ncf.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=2, batch_size=16, num_negatives=1)
        recs = ncf.recommend(0, top_k=3)
        assert len(recs) == 3

    def test_embeddings_shape(self, tiny_interactions, tiny_mappings):
        from ml.models.ncf import NCF
        user_to_idx, item_to_idx = tiny_mappings
        ncf = NCF(num_users=len(user_to_idx), num_items=len(item_to_idx),
                   gmf_dim=8, mlp_dim=8, mlp_layers=(16,))
        ncf.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=2, batch_size=16, num_negatives=1)
        u_emb = ncf.get_user_embeddings()
        i_emb = ncf.get_item_embeddings()
        assert u_emb.shape[0] == len(user_to_idx)
        assert i_emb.shape[0] == len(item_to_idx)
        assert u_emb.shape[1] == i_emb.shape[1]  # dot-product compatible


# ── EMCDR ─────────────────────────────────────────────────────────────────────

class TestEMCDR:
    def test_fit_and_predict(self, tiny_interactions, tiny_mappings):
        from ml.models.emcdr import EMCDR
        user_to_idx, item_to_idx = tiny_mappings
        emcdr = EMCDR(num_users=len(user_to_idx), num_items=len(item_to_idx), embedding_dim=8)
        emcdr.fit(tiny_interactions, user_to_idx, item_to_idx, epochs_mf=2, epochs_map=3, batch_size=16)
        scores = emcdr.predict(0)
        assert scores.shape == (len(item_to_idx),)

    def test_embeddings_available(self, tiny_interactions, tiny_mappings):
        from ml.models.emcdr import EMCDR
        user_to_idx, item_to_idx = tiny_mappings
        emcdr = EMCDR(num_users=len(user_to_idx), num_items=len(item_to_idx), embedding_dim=8)
        emcdr.fit(tiny_interactions, user_to_idx, item_to_idx, epochs_mf=2, epochs_map=3, batch_size=16)
        assert emcdr.get_user_embeddings() is not None
        assert emcdr.get_item_embeddings() is not None


# ── LightGCN ─────────────────────────────────────────────────────────────────

class TestLightGCN:
    def test_fit_and_predict(self, tiny_interactions, tiny_mappings):
        from ml.models.lightgcn import LightGCN
        user_to_idx, item_to_idx = tiny_mappings
        lgcn = LightGCN(num_users=len(user_to_idx), num_items=len(item_to_idx),
                         embedding_dim=8, n_layers=2)
        lgcn.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=3, positive_threshold=3.0)
        scores = lgcn.predict(0)
        assert scores.shape == (len(item_to_idx),)

    def test_recommend_excludes(self, tiny_interactions, tiny_mappings):
        from ml.models.lightgcn import LightGCN
        user_to_idx, item_to_idx = tiny_mappings
        lgcn = LightGCN(num_users=len(user_to_idx), num_items=len(item_to_idx),
                         embedding_dim=8, n_layers=2)
        lgcn.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=3, positive_threshold=3.0)
        exclude = {0, 1}
        recs = lgcn.recommend(0, top_k=3, exclude_items=exclude)
        assert all(r[0] not in exclude for r in recs)


# ── Bi-TGCF ──────────────────────────────────────────────────────────────────

class TestBiTGCF:
    def test_fit_and_predict(self, tiny_interactions, tiny_mappings):
        from ml.models.bi_tgcf import BiTGCF
        user_to_idx, item_to_idx = tiny_mappings
        bt = BiTGCF(num_users=len(user_to_idx), num_items=len(item_to_idx),
                     embedding_dim=8, n_layers=1)
        bt.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=3, positive_threshold=3.0)
        scores = bt.predict(0)
        assert scores.shape == (len(item_to_idx),)

    def test_embeddings_shape(self, tiny_interactions, tiny_mappings):
        from ml.models.bi_tgcf import BiTGCF
        user_to_idx, item_to_idx = tiny_mappings
        bt = BiTGCF(num_users=len(user_to_idx), num_items=len(item_to_idx),
                     embedding_dim=8, n_layers=1)
        bt.fit(tiny_interactions, user_to_idx, item_to_idx, epochs=3, positive_threshold=3.0)
        assert bt.get_user_embeddings().shape == (len(user_to_idx), 8)
        assert bt.get_item_embeddings().shape == (len(item_to_idx), 8)
