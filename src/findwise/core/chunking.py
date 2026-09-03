"""Initial fixed-window word chunker prototype."""
def chunk_text(text: str, chunk_words: int = 120, overlap_words: int = 20) -> list[str]:
    words = (text or "").split()
    if len(words) <= chunk_words: return [text.strip()] if text.strip() else []
    step = max(chunk_words - overlap_words, 1)
    return [" ".join(words[i:i+chunk_words]) for i in range(0, len(words), step)]
