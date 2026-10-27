# Retrieval Algorithms & Fusion Math

Findwise retrieves passages per product page using up to **six complementary information retrieval models**, followed by **intent-adaptive score fusion**, **MMR diversification**, and **multi-signal LTR reranking**.

## 1. First-Stage Retrievers

| Algorithm | Class | Strength |
|---|---|---|
| **BM25Okapi** | `LexicalIndexBundle` | Classic probabilistic TF-IDF; excels at exact model names (`S4`, `iPhone 6`, `2.1A`). |
| **BM25+** | `LexicalIndexBundle` | Lower-bounded term frequency (`delta=1.0`) with spec-preserving tokenizer (`usb-c`, `2.1a`); avoids over-penalizing long product descriptions. |
| **Word Bigram TF-IDF** | `LexicalIndexBundle` | Sublinear `(1,2)`-gram cosine similarity; captures exact multi-word phrases (`fast charging`, `blue light`, `screen protector`). |
| **Char N-gram TF-IDF** | `LexicalIndexBundle` | `char_wb` 3–5 character grams; recovers relevant passages under heavy shopper typos (`"chrg lightnng cabl"`). |
| **QLM-Dirichlet** | `DirichletQLMIndex` | Bayesian query-likelihood language model smoothed with product collection background (`mu=250`): $\sum_{w \in q} \log \frac{c(w,d) + \mu P(w|C)}{|d| + \mu}$. |
| **Dense + HyDE** | `DenseSemanticRetriever` | 768-dim L2-normalized `gemini-embedding-001` cosine similarity, plus HyDE document-space matching triggered on CRAG Hop-2. |

## 2. Score Fusion Operators

1. **Weighted Reciprocal Rank Fusion (`rrf`)**:
   $$\text{wRRF}(d) = \sum_{m \in M} \frac{w_m(\text{intent})}{60 + \text{rank}_m(d)}$$
2. **Distribution-Based Score Fusion (`dbsf`)**:
   Each retriever's score distribution is Z-score normalized onto $[0, 1]$ using 3-sigma clipping $[\mu - 3\sigma, \mu + 3\sigma]$, preserving score margins rather than only ordinal ranks.
3. **CombMNZ (`comb_mnz`)**:
   Min-max normalized weighted score sum amplified by $(1 + \ln(1 + \text{hits}(d)))$, rewarding passages independently surfaced by multiple orthogonal retrievers.

## 3. MMR Diversification

From the top fused candidate pool, **Maximal Marginal Relevance** iteratively selects passages maximizing:
$$\text{MMR}(d) = \lambda \cdot \text{rel}(d) - (1 - \lambda) \cdot \max_{d' \in S} \text{sim}(d, d')$$
Intent routing adapts $\lambda$: opinion/consensus queries use lower $\lambda$ (`0.58`) to surface both positive and critical customer reviews, while exact compatibility queries use higher $\lambda$ (`0.78`).

## 4. Multi-Signal LTR Reranker

Candidate passages are reranked via a linear feature combiner blending:
- Normalized fusion score (`0.52`)
- Exact technical entity / model overlap (`0.20`)
- Query term coverage (`0.12`) & ordered bigram proximity (`0.07`)
- Intent-conditioned source authority prior (`0.05` — boosts `product_info` for spec lookups, reviews for consensus queries)
- Passage length informativeness curve (`0.04` — down-weights 3-word reviews)
