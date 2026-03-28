# Evolutionary Story of Recommendation Algorithms

This document tells the story of how recommendation algorithms evolved from simple
linear models to sophisticated cross-domain graph-based systems. Our system implements
**6 algorithms** across two parallel evolutionary paths.

---

## Two Evolutionary Paths

```
Single-Domain Path               Cross-Domain Path
━━━━━━━━━━━━━━━━━━               ━━━━━━━━━━━━━━━━━━
MF (2009)                        CMF (2008)
  │  Linear latent factors         │  Shared user factors
  ▼                                ▼
NCF / NeuMF (2017)               EMCDR (2017)
  │  Non-linear deep fusion        │  Learned mapping functions
  ▼                                ▼
LightGCN (2020)                  Bi-TGCF (2020)
  │  Graph convolution             │  Bi-directional graph transfer
  ▼                                ▼
Best single-domain quality       Best cross-domain transfer
```

---

## Single-Domain Path: MF → NCF → LightGCN

### 1. MF — Matrix Factorization

**Paper:** Koren et al. (2009) — "Matrix Factorization Techniques for Recommender Systems"

**Key Idea:** Decompose the user-item rating matrix R ≈ P·Q^T, where P contains user
latent factors and Q contains item latent factors. Each user and item is represented
as a vector in a shared low-dimensional space. Prediction is a dot product plus biases.

**How it works:**
- Learn embeddings: `user_emb[u]` (d-dim), `item_emb[i]` (d-dim)
- Score: `score(u,i) = user_emb[u] · item_emb[i] + user_bias[u] + item_bias[i] + global_bias`
- Train via MSE loss on observed ratings (explicit feedback)

**Pros:**
- Simple, interpretable, and fast to train
- Well-understood theory (SVD connection)
- Supports **real-time refresh**: a single SGD step can update a user's embedding
  when they rate a new item — no need to retrain the full model
- Low memory footprint

**Cons:**
- Linear interaction only — cannot capture complex non-linear user-item patterns
- No structural information (graph topology is ignored)
- Struggles with **cold-start**: new users/items have no interaction history to
  learn embeddings from

**Cold-Start:** ❌ Poor. New users get random embeddings. Can be partially mitigated
with content-based fallback or popularity-based initialisation.

**Real-Time Refresh:** ✅ Excellent. Online SGD update is a single matrix operation.

---

### 2. NCF / NeuMF — Neural Collaborative Filtering

**Paper:** He et al. (2017) — "Neural Collaborative Filtering"

**Key Idea:** Replace the dot product in MF with a neural network that can learn
arbitrary non-linear user-item interactions. NeuMF fuses two pathways:
- **GMF (Generalised Matrix Factorisation):** element-wise product of user/item embeddings
- **MLP:** concatenation of user/item embeddings passed through hidden layers

**How it works:**
- GMF pathway: `gmf_out = user_emb_gmf[u] ⊙ item_emb_gmf[i]`
- MLP pathway: `mlp_out = MLP(concat(user_emb_mlp[u], item_emb_mlp[i]))`
- Fusion: `score = σ(W · concat(gmf_out, mlp_out))`
- Train via binary cross-entropy with negative sampling

**Pros:**
- Captures non-linear interactions that MF misses
- More expressive than pure dot-product models
- Still reasonably fast for moderate-sized datasets
- Separate GMF and MLP embeddings allow the model to learn both linear and
  non-linear patterns simultaneously

**Cons:**
- Harder to train (more hyperparameters: layer sizes, dropout, negative ratio)
- Does not naturally produce dot-product compatible embeddings (requires projection
  heads for efficient serving)
- Still ignores graph structure
- Slower training than MF due to MLP forward/backward passes

**Cold-Start:** ❌ Poor — same ID-based limitation as MF.

**Real-Time Refresh:** ⚠️ Moderate. The MLP layers make single-step updates less
effective than MF. In practice, periodic batch retraining is preferred.

---

### 3. LightGCN — Light Graph Convolutional Network

**Paper:** He et al. (2020) — "LightGCN: Simplifying and Powering Graph Convolution
Network for Recommendation"

**Key Idea:** Build a bipartite user-item interaction graph and propagate embeddings
through it using simplified graph convolution (no feature transformation, no
activation function). The final embedding is the mean of all propagation layers.

**How it works:**
- Build normalised adjacency matrix: `Â = D^(-½) A D^(-½)`
- L-layer propagation: `e^(l+1) = Â · e^(l)` (no weights, no activation!)
- Final embedding: `e_final = mean(e^(0), e^(1), ..., e^(L))`
- Train with BPR (Bayesian Personalized Ranking) pairwise loss

**Pros:**
- Captures high-order collaborative signals (2-hop, 3-hop neighbourhood patterns)
- Simpler than full GCN — fewer parameters, less overfitting
- Naturally handles the graph structure of user-item interactions
- State-of-the-art single-domain performance on many benchmarks
- Embeddings are dot-product compatible — efficient ANN serving

**Cons:**
- Requires building and storing the full adjacency matrix (memory-intensive for
  very large graphs)
- Graph must be rebuilt when new interactions arrive
- Training is slower than MF (sparse matrix multiplication per epoch)
- Still ID-based — no cold-start solution built in

**Cold-Start:** ❌ Poor for brand-new users with zero interactions. Slightly better
than MF for users with a few interactions, since graph propagation captures
transitive patterns (user→item→other_users→other_items).

**Real-Time Refresh:** ⚠️ Moderate. Adding a new edge requires graph rebuild and
re-propagation. In practice, embeddings are cached and periodically refreshed.

---

## Cross-Domain Path: CMF → EMCDR → Bi-TGCF

### 4. CMF — Collective Matrix Factorisation

**Paper:** Singh & Gordon (2008) — "Relational Learning via Collective Matrix Factorization"

**Key Idea:** The simplest cross-domain extension of MF. Users share a **single**
embedding matrix across all domains, while each domain has its own item embedding
matrix. Joint optimisation couples the domains through the shared user factors.

**How it works:**
- Shared: `user_emb[u]` — same for movies and games
- Per-domain: `item_emb_movie[i]`, `item_emb_game[i]`
- Score: `score(u, i, domain) = user_emb[u] · item_emb_domain[i] + biases`
- Train jointly on interactions from all domains

**Pros:**
- Simple extension of MF — easy to implement and understand
- Cross-domain knowledge transfer through shared user embeddings
- A user's game preferences immediately inform their movie recommendations
  and vice versa
- Fast training (same complexity as MF per domain)

**Cons:**
- Assumes user preferences transfer linearly across domains — this is a strong
  assumption that may not hold
- The shared user embedding must compromise between domains, potentially
  degrading single-domain performance
- No explicit modelling of domain differences or transfer mechanisms

**Cold-Start:** ⚠️ Moderate improvement over single-domain MF. A user who is new to
games but has movie ratings will get non-random game embeddings via the shared user
factors. This is the key advantage of cross-domain models.

**Real-Time Refresh:** ✅ Good — same as MF (online SGD on the shared user embedding).

---

### 5. EMCDR — Embedding and Mapping for Cross-Domain Recommendation

**Paper:** Man et al. (2017) — "Cross-Domain Recommendation: An Embedding and
Mapping Approach"

**Key Idea:** Instead of forcing shared embeddings (like CMF), train **separate**
domain-specific MF models, then learn an explicit **mapping function** (MLP) that
transforms user embeddings from one domain to another. This is trained only on
overlapping users (users who appear in both domains).

**How it works:**
1. Train `MF_movie` and `MF_game` independently
2. Find overlapping users (present in both domains)
3. Train mapping MLP: `f: user_emb_movie → user_emb_game` (and reverse)
4. For a movie-only user wanting game recs: `score = f(user_emb_movie[u]) · item_emb_game[i]`

**Pros:**
- Does not compromise single-domain performance (separate MF per domain)
- Explicit mapping captures non-linear cross-domain relationships
- Can handle asymmetric transfer (movie→game may differ from game→movie)
- Modular: domain MF models can be trained independently, mapping added later

**Cons:**
- Requires overlapping users to train the mapping — if overlap is small, mapping
  quality degrades
- Two-phase training (MF then mapping) — not end-to-end
- Mapping is a fixed function — doesn't adapt at inference time
- More complex to maintain than CMF

**Cold-Start:** ✅ Good for cross-domain cold start. A user who has only rated movies
can get game recommendations via the learned mapping function. This is the primary
use case EMCDR was designed for.

**Real-Time Refresh:** ⚠️ Moderate. The domain MF models support online updates,
but the mapping function is static and needs periodic retraining.

---

### 6. Bi-TGCF — Bi-directional Transfer Graph Collaborative Filtering

**Paper:** Liu et al. (2020) — "Cross-Domain Recommendation via Bi-directional
Transfer Graph Collaborative Filtering Networks"

**Key Idea:** Combine graph-based recommendation (like LightGCN) with bi-directional
cross-domain knowledge transfer. Each domain has its own user-item graph with
LightGCN-style propagation. **Transfer gates** control how much knowledge flows
between domains for overlapping users.

**How it works:**
1. Build per-domain bipartite graphs
2. LightGCN propagation within each domain graph
3. For overlapping users, apply transfer gates:
   `user_final[u] = user_local[u] + gate(user_local[u], user_foreign[u]) * user_foreign[u]`
4. BPR loss per domain + alignment loss on overlapping users
5. The gate learns to selectively transfer relevant cross-domain knowledge

**Pros:**
- Combines the strengths of LightGCN (graph structure) with cross-domain transfer
- Gated transfer mechanism avoids negative transfer — the model learns WHEN to
  transfer and when to rely on domain-specific knowledge
- End-to-end training — all components are jointly optimised
- Bi-directional: movie knowledge helps game recs AND game knowledge helps movie recs
- State-of-the-art cross-domain recommendation quality

**Cons:**
- Most complex model to train and tune
- Requires building per-domain graphs + cross-domain connections
- Higher memory and compute requirements
- Sensitive to the ratio of overlapping vs domain-specific users

**Cold-Start:** ✅ Best among all 6. Graph propagation captures transitive patterns,
and cross-domain transfer means a user's movie history directly informs game
recommendations (and vice versa). Even users with sparse interactions in one domain
benefit from their activity in the other domain.

**Real-Time Refresh:** ❌ Poor. Graph rebuild + re-propagation + gate recalculation
required. Best used with periodic batch retraining (e.g. nightly).

---

## Comparison Summary

| Aspect | MF | NCF | LightGCN | CMF | EMCDR | Bi-TGCF |
|--------|-----|------|----------|------|-------|---------|
| **Type** | Single | Single | Single | Cross | Cross | Cross |
| **Year** | 2009 | 2017 | 2020 | 2008 | 2017 | 2020 |
| **Interaction** | Linear | Non-linear | Graph conv | Linear | Mapped | Gated graph |
| **Cold-Start** | ❌ Poor | ❌ Poor | ❌ Poor | ⚠️ Moderate | ✅ Good | ✅ Best |
| **Real-Time** | ✅ Best | ⚠️ Moderate | ⚠️ Moderate | ✅ Good | ⚠️ Moderate | ❌ Poor |
| **Training Speed** | ✅ Fast | ⚠️ Moderate | ⚠️ Moderate | ✅ Fast | ⚠️ Moderate | ❌ Slow |
| **Complexity** | Low | Medium | Medium | Low | Medium | High |
| **Cross-Domain** | ❌ No | ❌ No | ❌ No | ✅ Yes | ✅ Yes | ✅ Yes |

---

## When to Use Which Algorithm

- **MF**: Best for real-time systems that need instant response to new ratings.
  Use as a baseline and for online learning scenarios.

- **NCF/NeuMF**: When you need to capture non-linear patterns but don't have
  graph data. Good middle ground between MF and LightGCN.

- **LightGCN**: When you want the best single-domain quality and can afford
  periodic batch retraining. The default choice for mature single-domain systems.

- **CMF**: When you have multi-domain data and want the simplest possible
  cross-domain transfer. Good starting point for cross-domain experiments.

- **EMCDR**: When you specifically need to handle users who are new to one domain
  but active in another. The mapping approach is modular and doesn't compromise
  single-domain performance.

- **Bi-TGCF**: When you want the best possible cross-domain quality and can
  afford the training complexity. Use for offline batch recommendation generation.

---

## Architecture Diagram

```
┌────────────────────────────────────────────────────────────────┐
│                    Processed Parquet Data                       │
│   interactions.parquet  │  movies.parquet  │  games.parquet     │
└──────────────┬─────────────────────────────────────────────────┘
               │
    ┌──────────┴──────────┐
    │  train_and_benchmark.py  │
    │  (unified training)      │
    └──────────┬──────────┘
               │
    ┌──────────┴──────────────────────────────────────┐
    │               Model Training                     │
    │                                                  │
    │  Single-Domain:         Cross-Domain:            │
    │  ┌─────┐ ┌─────┐ ┌──────────┐  ┌─────┐ ┌─────┐ ┌────────┐ │
    │  │ MF  │ │ NCF │ │ LightGCN │  │ CMF │ │EMCDR│ │Bi-TGCF │ │
    │  └──┬──┘ └──┬──┘ └────┬─────┘  └──┬──┘ └──┬──┘ └───┬────┘ │
    │     │       │         │            │       │         │      │
    │     └───────┴─────────┴────────────┴───────┴─────────┘      │
    │                        │                                     │
    └────────────────────────┴─────────────────────────────────────┘
                             │
                    ┌────────┴────────┐
                    │  artifacts/demo/ │
                    │  *_user.npy      │
                    │  *_item.npy      │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │    DemoStore     │
                    │  (in-memory)     │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │ HybridRecommender│
                    │ (1 row per algo) │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │   FastAPI API    │
                    │ /api/recs/{uid}  │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │  Next.js Frontend│
                    │  6 RecommendationRows │
                    └─────────────────┘
```
