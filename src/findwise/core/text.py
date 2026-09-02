"""Basic text cleaning and tokenization helpers."""
import html, re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HTML_TAG_RE = re.compile(r"<[^>]+>")
SIMPLE_TOKEN_RE = re.compile(r"[a-z0-9]+")

def clean_html_text(text: object) -> str:
    if not isinstance(text, str): return ""
    return re.sub(r"\s+", " ", HTML_TAG_RE.sub(" ", html.unescape(text))).strip()

def tokenize(text: str) -> list[str]:
    return [w for w in SIMPLE_TOKEN_RE.findall((text or "").lower()) if w not in ENGLISH_STOP_WORDS]
