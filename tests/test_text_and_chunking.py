"""Tests for text normalization, entity extraction, PII masking, and sentence-aware chunking."""

from findwise.core.chunking import chunk_text
from findwise.core.text import (
    clean_html_text,
    extract_entities,
    mask_pii,
    normalize_query,
    tokenize,
    word_overlap,
)


def test_clean_html_and_pii_masking():
    raw = "Fits <b>Galaxy S4</b> &amp; mail me at alice.smith@example.com or 555-234-5678"
    cleaned = mask_pii(clean_html_text(raw))
    assert "<b>" not in cleaned
    assert "&" in cleaned
    assert "[EMAIL]" in cleaned and "[PHONE]" in cleaned


def test_normalize_query_expands_shopper_slang():
    assert "with your" in normalize_query("does this work w/ ur batt?")
    assert "battery" in normalize_query("how good is the batt")


def test_extract_entities_preserves_models_and_specs():
    ents = extract_entities("Will this 2.1A USB-C charger work with Galaxy S4 and iPhone 6 on Verizon?")
    assert any("2.1a" in e for e in ents)
    assert any("galaxy s4" in e for e in ents)
    assert any("iphone 6" in e for e in ents)
    assert "verizon" in ents


def test_tokenize_keeps_short_model_ids():
    toks = tokenize("Does this fit the S4 or V2?")
    assert "s4" in toks and "v2" in toks
    assert "the" not in toks


def test_sentence_aware_chunking_bounds_and_overlap():
    sentences = [f"Sentence {i} talks about battery charging speed and compatibility." for i in range(40)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_words=60, overlap_words=15)
    assert len(chunks) >= 4
    assert all(len(c.split()) <= 65 for c in chunks)
    assert chunks[0].startswith("Sentence 0")
    assert "Sentence 39" in chunks[-1]


def test_word_overlap():
    assert word_overlap("charges ipad rapidly", "it charges my ipad rapidly") == 1.0
    assert word_overlap("yes", "anything") is None
