# Cross-Domain Recommendation: Lessons Learned
## Movies → Games (Amazon 2023 Transfer-Loose Dataset)

---

## 1. Dataset & Setup

- **Dataset**: Amazon 2023 reviews, filtered to users with both movie and game interactions
- **Transfer-loose split**: 7,049 users, all with movie AND game history (100% user overlap)
- **Items**: 19,435 movies, 6,908 games (26,343 total unique items)
- **Evaluation**: Leave-last-out (chronologically last game = test), full-rank over all 6,908 games
- **Source domain**: Movies (rich history, avg >27 ratings/user)
- **Target domain**: Games (sparser, avg ~6 ratings/user after k-core filtering)

---

## 2. Single-Domain Baseline Results (Standard Benchmark)

| Model | R@10 | NDCG@10 |
|-------|------|---------|
| LightGCN (game-only) | **0.0627** | **0.0332** |
| NCF (game-only) | 0.0369 | 0.0184 |
| MF-BPR (game-only) | 0.0267 | 0.0138 |

**Lesson**: LightGCN is the strongest single-domain model. Its graph-based collaborative filtering effectively captures the game interaction graph even with sparse data (~4.6 interactions/user in training after leave-last-out).

---

## 3. Cross-Domain Model Results (Standard Benchmark)

| Model | R@10 | NDCG@10 | vs LightGCN |
|-------|------|---------|-------------|
| LightGCN | 0.0627 | 0.0332 | baseline |
| BiTGCF | 0.0498 | 0.0267 | -21% |
| PTUPCDR (tuned) | 0.0426 | 0.0226 | -32% |
| PTUPCDR (base) | 0.0383 | 0.0198 | -39% |
| DeepAPF | 0.0411 | 0.0223 | -34% |
| EMCDR | 0.0281 | 0.0154 | -55% |
| SSCDR | 0.0247 | 0.0139 | -61% |
| CMF | 0.0210 | 0.0110 | -67% |

**Lesson**: On the standard benchmark (all users have game history), **no CDR model beats LightGCN**. Cross-domain transfer from movies adds noise rather than signal when game data is already sufficient. The movie→game preference correlation in this dataset is weak — a user's movie taste does not strongly predict which games they'll enjoy.

---

## 4. Why CDR Fails to Beat Single-Domain on Warm Users

The core issue is **domain preference misalignment**:
- Movie taste spans many genres (a horror fan might play strategy games)
- A user's movie embedding encodes broad entertainment preference, not gaming preference
- CDR propagates this noisy signal into game embeddings, diluting the precise game signal
- Even with 100% user overlap (BiTGCF has all cross-domain bridges it could need), the movie→game signal adds more noise than value

**BiTGCF specifically**: Uses bi-directional GCN propagation through shared users (`movie_items ↔ overlap_users ↔ game_items`). The 100% user overlap means all propagation paths exist, but the signal quality (movie→game correlation) is too weak. BiTGCF would shine in datasets where:
- Target domain is very sparse (<3 games/user)
- Source and target domains are more semantically aligned (e.g., movies↔TV shows, books↔audiobooks)
- The overlap graph density creates meaningful multi-hop paths

---

## 5. Cold-Start: Where CDR Wins

**Setup**: User-split cold-start — 20% of eligible users have ALL game history hidden during training. Only their movie history is available as CDR signal. Test = their last game interaction.

### Full-Rank Results (n=1,232 cold-start users)

| Model | R@10 | NDCG@10 |
|-------|------|---------|
| Popularity | 0.0373 | 0.0212 |
| CMF | **0.0252** | 0.0136 |
| SSCDR | 0.0235 | **0.0156** |
| EMCDR | 0.0219 | 0.0092 |
| PTUPCDR | 0.0211 | 0.0138 |
| LightGCN | 0.0065 | 0.0022 |
| BiTGCF | 0.0000 | 0.0000 |

### Sampled Negative Results (1 pos + 99 neg, n=1,232)

| Model | HR@1 | HR@5 | HR@10 | NDCG@10 |
|-------|------|------|-------|---------|
| Popularity | 0.1136 | 0.3222 | 0.4562 | 0.2633 |
| SSCDR | 0.0812 | 0.2435 | 0.3498 | **0.1996** |
| EMCDR | 0.0771 | 0.2411 | **0.3563** | 0.1978 |
| PTUPCDR | **0.0828** | 0.2435 | 0.3433 | 0.1965 |
| CMF | 0.0690 | 0.1648 | 0.2297 | 0.1394 |
| LightGCN | 0.0357 | 0.0974 | 0.1591 | 0.0869 |

**Key lessons**:
- **CDR provides 2-5× advantage over LightGCN at cold-start** — EMCDR/SSCDR HR@10 is 2.2× LightGCN in sampled evaluation
- **BiTGCF completely fails at cold-start** (R@10=0.0000) — its GCN requires target-domain training interactions to initialize meaningful embeddings; without them, the bi-directional propagation has no foothold
- **Popularity is a surprisingly strong baseline** — first game choice is heavily popularity-driven (users pick well-known titles). Practical recommendation: blend CDR scores with popularity for new users
- **Sampled@99 is more sensitive** than full-rank for detecting cold-start CDR advantage — the signal is clearer when ranking among 100 candidates vs 6,908
- **PTUPCDR has the best HR@1** (0.0828) in cold-start — the personalized preference mapping places the correct item at rank 1 most often

---

## 6. Few-Shot Regime: CDR vs Single-Domain

**Setup**: Test users have 2-10 total game interactions (1-9 in training after leave-last-out). Warm users (>10 games) contribute all interactions to training.

| Model | R@10 (overall) | k=1 | k=2 | k=3-5 | k=6-9 |
|-------|---------------|-----|-----|-------|-------|
| LightGCN | **0.0843** | **0.0936** | **0.0978** | **0.0784** | **0.0561** |
| PTUPCDR | 0.0469 | 0.0483 | 0.0489 | 0.0478 | 0.0382 |
| EMCDR | 0.0243 | 0.0264 | 0.0216 | 0.0282 | 0.0140 |
| CMF | 0.0234 | 0.0244 | 0.0254 | 0.0219 | 0.0217 |

**Key lessons**:
- **LightGCN dominates even at k=1 game in training** (R@10=0.0936). A single game interaction is a very high-precision signal that beats any amount of movie history
- **The CDR gap closes but never reverses** as game count grows — LightGCN's advantage persists across all k values
- **PTUPCDR is the best CDR model at few-shot** (0.0483 at k=1) due to the embedding blend: `(1/(1+k)) * movie_mapping + (k/(1+k)) * game_emb`
- **EMCDR fails few-shot** (0.0216 at k=2) because it completely ignores actual game interactions for overlap users, routing them purely through mapping(movie_emb)
- **NDCG@99 narrows the gap**: PTUPCDR NDCG@99 at k=6-9 (0.0475) vs LightGCN (0.0616) — only 23% behind at wider cutoff, meaning CDR still places items in the broader top-100

---

## 7. Algorithm Profiles

### LightGCN
- **Strength**: Best on all warm/few-shot scenarios; clean graph-based CF
- **Weakness**: Complete failure at 0-game cold-start (falls back to popularity-biased predictions)
- **When to use**: Any user with ≥1 game interaction

### BiTGCF
- **Strength**: Best CDR on standard benchmark (R@10=0.0498); bi-directional propagation leverages graph structure
- **Weakness**: Hard failure at cold-start (R@10=0.0000); requires game interactions to initialize
- **When to use**: Warm users with moderate game history AND strong source-target domain correlation
- **Architecture note**: Requires user overlap (not item overlap); movies and games are always completely separate item sets; the cross-domain signal flows through shared user nodes

### EMCDR
- **Strength**: Best HR@10 at cold-start (HR@10=0.3563 sampled); simple explicit global MLP mapping
- **Weakness**: Ignores actual game history for few-shot users — they get the same treatment as cold-start
- **When to use**: Pure cold-start users with zero game history

### SSCDR
- **Strength**: Slight edge over EMCDR on some cold-start metrics (NDCG@10=0.1996); semi-supervised consistency improves mapping
- **Weakness**: Same as EMCDR for few-shot; additional complexity provides marginal gains in high-overlap settings
- **When to use**: Cold-start with low-overlap datasets (originally designed for ~5.9% overlap scenarios)

### CMF (Collective Matrix Factorization)
- **Strength**: Joint factorization naturally handles both domains; non-zero cold-start scores; no hard failure
- **Weakness**: Weaker than explicit mapping for cold-start; weaker than LightGCN for warm users
- **When to use**: Middle ground when no catastrophic failure mode is acceptable; good default CDR baseline

### PTUPCDR
- **Strength**: Best HR@1 at cold-start (0.0828); best few-shot CDR; personalized mapping via HyperMapper (Mixture-of-Experts); principled few-shot blend
- **Weakness**: Overall still below LightGCN and BiTGCF on standard benchmark; embedding_dim=128 causes convergence failure in HyperMapper
- **Architecture**: `pref_u = mean(source_item_emb[rated movies])` → HyperMapper (MoE: K expert d×d matrices, gate MLP → softmax → weighted combination) → target embedding; blend weight = `1/(1+k_games)` for few-shot users
- **Best hyperparameters**: emb=64, n_experts=8, meta_epochs=100, meta_lr=0.0005, epochs=30 → R@10=0.0426 (+11.1% vs baseline 0.0383)
- **Hyperparameter sensitivity**: HyperMapper with emb=128 completely fails to converge (val=0.0); always use emb=64

### Popularity Baseline
- **Surprisingly strong at cold-start** (HR@10=0.4562 sampled) — first game choice is heavily popularity-driven
- **Practical insight**: Blend any CDR model with popularity for new users to cover both preference transfer and viral game discovery

---

## 8. Evaluation Protocol Lessons

### Full-Rank vs Sampled Evaluation

- **Full-rank** (all 6,908 games): Hard to differentiate models; cold-start CDR advantage appears small in absolute terms (EMCDR 0.0219 vs LightGCN 0.0065 = 3.4× but absolute values tiny)
- **Sampled@99** (1 pos + 99 neg): Much more sensitive; advantage clearly visible (EMCDR HR@10=0.3563 vs LightGCN=0.1591 = 2.2×)
- **Recommendation**: Always report both; sampled is better for understanding relative model ranking, full-rank is better for absolute real-world performance estimates

### Subgroup Analysis

The overall R@10 masks critical per-group behavior:

| Subgroup | LightGCN | BiTGCF | PTUPCDR | Lesson |
|----------|----------|--------|---------|--------|
| super_cold (0 game train) | ~0.007 | 0.000 | ~0.021 | CDR mandatory; BiTGCF excluded |
| one_shot_target (1 game) | ~0.097 | — | ~0.052 | LightGCN still best; CDR 54% |
| high_source_low_target | — | — | ~0.047 | PTUPCDR best CDR; 35% above EMCDR |

---

## 9. Production Recommendations

| User type | Recommended model | Rationale |
|-----------|------------------|-----------|
| 0 games, rich movies | EMCDR or SSCDR + popularity blend | CDR provides 2-5× vs LightGCN; blend with popularity for discovery |
| 1-2 games | PTUPCDR | Best CDR that blends sparse game signal with preference mapping |
| 3-9 games | LightGCN (game-only) | Single-domain already dominates; CDR adds noise |
| 10+ games | LightGCN | Strong collaborative signal; cross-domain signal is pure noise |

The crossover point from CDR to single-domain is approximately **3 game interactions** — at k=3-5, LightGCN (0.0784) is already 64% ahead of the best CDR model (PTUPCDR at 0.0478).

---

## 10. Key Takeaways

1. **CDR advantage is real but narrow**: CDR wins decisively only at 0 games; advantage vanishes by k=3
2. **Domain correlation determines CDR ceiling**: Weak movie→game correlation fundamentally limits all collaborative CDR approaches — better results would require semantically closer domains
3. **Popularity is a CDR competitor at cold-start**: First game choice is popularity-driven — a simple popularity ranking beats most CDR models in full-rank evaluation; always include it as a baseline
4. **BiTGCF needs game history to work**: Despite being a CDR model, it requires target-domain training interactions to initialize GCN embeddings; it is NOT a cold-start solution
5. **Personalized mapping (PTUPCDR) > global mapping (EMCDR) for HR@1** but not always HR@10 — personalization helps place the right item at the very top but EMCDR's global mapping may cover more users broadly
6. **Sampled evaluation reveals CDR advantage more clearly** than full-rank — always include both protocols when reporting CDR results
7. **Hyperparameter sensitivity matters**: PTUPCDR's HyperMapper is sensitive to embedding_dim (128 fails completely); stick to emb=64, tune n_experts (16 > 8) and meta_epochs (100 > 30)
8. **Items don't need to overlap for CDR**: All collaborative CDR models (BiTGCF, EMCDR, SSCDR, CMF, PTUPCDR) work through user overlap only — movies and games are always completely separate item sets
9. **Few-shot CDR: blend > ignore**: PTUPCDR's principled blend `(1/(1+k))*mapping + (k/(1+k))*target_emb` outperforms EMCDR's strategy of ignoring game history entirely
10. **LightGCN is the practical default**: Unless your system has substantial cold-start traffic (new users with movie history but no game history), LightGCN is the best choice; add CDR as a cold-start fallback layer
