"""Tests for ML model components."""

import numpy as np
import pandas as pd
import pytest
import torch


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
        # Each rec is (item_idx, score)
        assert all(isinstance(r[0], int) for r in recs)
        assert all(isinstance(r[1], float) for r in recs)

    def test_recommend_excludes_items(self):
        from ml.models.matrix_factorization import MatrixFactorization

        mf = MatrixFactorization(num_users=10, num_items=20, embedding_dim=8)
        exclude = {0, 1, 2}
        recs = mf.recommend(user_idx=0, top_k=5, exclude_items=exclude)
        rec_ids = {r[0] for r in recs}
        assert len(rec_ids & exclude) == 0


class TestPopularityModel:
    def test_fit_and_recommend(self, sample_interactions, sample_id_mappings):
        from ml.models.popularity import PopularityModel

        _, item_to_idx = sample_id_mappings
        pop = PopularityModel()
        pop.fit(sample_interactions, item_to_idx)

        recs = pop.recommend(top_k=3)
        assert len(recs) <= 3
        assert all(isinstance(r[0], int) for r in recs)

    def test_domain_filter(self, sample_interactions, sample_id_mappings):
        from ml.models.popularity import PopularityModel

        _, item_to_idx = sample_id_mappings
        # Pass item_domains for domain filtering
        item_domains = {}
        for _, row in sample_interactions.iterrows():
            iid = row["item_external_id"]
            item_domains[iid] = row["domain"]

        pop = PopularityModel()
        pop.fit(sample_interactions, item_to_idx, item_domains=item_domains)

        movie_recs = pop.recommend(top_k=10, domain="movie")
        # All returned items should be movies
        for item_idx, _ in movie_recs:
            assert pop.item_domains[item_idx] == "movie"


class TestItemBasedCF:
    def test_fit_and_predict(self, sample_interactions, sample_id_mappings):
        from ml.models.item_cf import ItemBasedCF

        user_to_idx, item_to_idx = sample_id_mappings
        icf = ItemBasedCF(num_neighbors=3)
        icf.fit(sample_interactions, user_to_idx, item_to_idx)

        scores = icf.predict(user_idx=0)
        assert scores.shape == (len(item_to_idx),)

    def test_similar_items(self, sample_interactions, sample_id_mappings):
        from ml.models.item_cf import ItemBasedCF

        user_to_idx, item_to_idx = sample_id_mappings
        icf = ItemBasedCF(num_neighbors=3)
        icf.fit(sample_interactions, user_to_idx, item_to_idx)

        similar = icf.get_similar_items(item_idx=0, top_k=2)
        assert len(similar) <= 2


class TestUserBasedCF:
    def test_fit_and_predict(self, sample_interactions, sample_id_mappings):
        from ml.models.user_cf import UserBasedCF

        user_to_idx, item_to_idx = sample_id_mappings
        ucf = UserBasedCF(num_neighbors=2)
        ucf.fit(sample_interactions, user_to_idx, item_to_idx)

        scores = ucf.predict(user_idx=0)
        assert scores.shape == (len(item_to_idx),)


class TestTwoTowerModel:
    def test_forward_shapes(self):
        from ml.models.two_tower import TwoTowerModel

        model = TwoTowerModel(
            user_input_dim=16, item_input_dim=16,
            hidden_dim=32, output_dim=8,
        )
        user_emb = torch.randn(4, 16)
        item_emb = torch.randn(4, 16)

        user_out, item_out = model(user_emb, item_emb)
        assert user_out.shape == (4, 8)
        assert item_out.shape == (4, 8)

    def test_score_shape(self):
        from ml.models.two_tower import TwoTowerModel

        model = TwoTowerModel(
            user_input_dim=16, item_input_dim=16,
            hidden_dim=32, output_dim=8,
        )
        scores = model.score(torch.randn(4, 16), torch.randn(4, 16))
        assert scores.shape == (4,)

    def test_contrastive_loss(self):
        from ml.models.two_tower import TwoTowerModel

        model = TwoTowerModel(
            user_input_dim=16, item_input_dim=16,
            hidden_dim=32, output_dim=8,
        )
        loss = model.compute_contrastive_loss(
            torch.randn(4, 16),
            torch.randn(4, 16),
            torch.randn(4, 3, 16),
        )
        assert loss.ndim == 0  # Scalar
        assert loss.item() > 0


class TestGraphSAGE:
    def test_forward_shapes(self):
        from ml.models.graphsage import HeteroGraphSAGE
        from torch_geometric.data import HeteroData

        data = HeteroData()
        data["user"].x = torch.randn(5, 16)
        data["user"].num_nodes = 5
        data["item"].x = torch.randn(8, 16)
        data["item"].num_nodes = 8
        data["user", "rates", "item"].edge_index = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long
        )
        data["item", "rated_by", "user"].edge_index = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long
        )

        model = HeteroGraphSAGE(
            in_channels_dict={"user": 16, "item": 16},
            hidden_channels=32,
            out_channels=8,
            num_layers=2,
            metadata=(data.node_types, data.edge_types),
        )

        out = model(data)
        assert "user" in out
        assert "item" in out
        assert out["user"].shape == (5, 8)
        assert out["item"].shape == (8, 8)
