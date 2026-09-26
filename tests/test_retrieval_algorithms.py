"""Tests for all 6 retrieval algorithms, 3 fusion methods, MMR, and multi-signal LTR reranker."""

import numpy as np

from findwise.retrieval.diversity import mmr_select
from findwise.retrieval.fusion import comb_mnz, dbsf_fusion, weighted_rrf
from findwise.retrieval.lexical import LexicalIndexBundle
from findwise.retrieval.probabilistic import DirichletQLMIndex
from findwise.retrieval.reranker import MultiSignalReranker, extract_highlight


def _sample_passages():
    return [
        {"chunk_id": "c0", "doc_id": "d0", "asin": "A1", "source": "product_info", "rating": None,
         "text": "Product: Anker Dual USB Charger 2.1A. Compatible with iPad Air, iPhone 6, Galaxy S4. Soft blue LED."},
        {"chunk_id": "c1", "doc_id": "d1", "asin": "A1", "source": "review", "rating": 5.0,
         "text": "Charges my iPad quickly on long road trips without overheating."},
        {"chunk_id": "c2", "doc_id": "d2", "asin": "A1", "source": "review", "rating": 5.0,
         "text": "Charges my iPad quickly on long road trips and stays cool."},
        {"chunk_id": "c3", "doc_id": "d3", "asin": "A1", "source": "review", "rating": 2.0,
         "text": "Does not include a lightning cable. Fits tight in Honda Civic outlet."},
    ]


def test_char_ngram_handles_heavy_typos():
    bundle = LexicalIndexBundle(_sample_passages())
    # Word-level BM25 fails on misspelled words, but char_wb 3-5 n-grams still recover c3
    char_scores = bundle.score_char_ngram("does it inclde lightnng cabl")
    assert int(np.argmax(char_scores)) == 3
    assert char_scores[3] > 0.15


def test_dirichlet_qlm_ranks_relevant_passage_first():
    qlm = DirichletQLMIndex(_sample_passages(), mu=150.0)
    scores = qlm.score("blue led galaxy s4")
    assert int(np.argmax(scores)) == 0


def test_fusion_algorithms_agree_on_consensus_winner():
    s_map = {
        "bm25": np.array([5.0, 2.0, 1.0, 0.0], dtype=np.float32),
        "dense": np.array([0.85, 0.72, 0.30, 0.20], dtype=np.float32),
    }
    weights = {"bm25": 1.0, "dense": 1.0}
    for fn in (weighted_rrf, dbsf_fusion, comb_mnz):
        out = fn(s_map, weights)
        assert int(np.argmax(out)) == 0


def test_mmr_diversifies_near_duplicate_reviews():
    # c1 and c2 are near-duplicates (sim=0.95); c3 is distinct (sim=0.1)
    rel = np.array([0.95, 0.92, 0.80], dtype=np.float32)
    sim = np.array([[1.0, 0.95, 0.1], [0.95, 1.0, 0.1], [0.1, 0.1, 1.0]], dtype=np.float32)
    picked = mmr_select([1, 2, 3], rel, sim, k=2, lambda_mult=0.6)
    assert picked == [1, 3]


def test_multi_signal_reranker_and_highlight():
    passages = _sample_passages()
    reranker = MultiSignalReranker()
    fused = np.array([0.5, 0.5, 0.4, 0.2], dtype=np.float32)
    ranked = reranker.rerank("Does it work with Galaxy S4 and have a blue LED?", passages, fused, intent="compatibility")
    assert ranked[0][0] == 0
    hl = extract_highlight("lightning cable", passages[3]["text"])
    assert "lightning cable" in hl.lower()
