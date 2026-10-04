"""Text normalization, entity extraction, tokenization, and PII scrubbing."""

from __future__ import annotations

import html
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

HTML_TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)?")
SIMPLE_TOKEN_RE = re.compile(r"[a-z0-9]+")
WHITESPACE_RE = re.compile(r"\s+")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Preserves model identifiers, specs, voltages, capacities, dimensions (e.g., S4, 2.1A, 5000mAh, USB-C, iPhone 6)
SPEC_ENTITY_RE = re.compile(
    r"\b(?:"
    r"(?:iphone|ipad|ipod|galaxy|note|pixel|nexus|moto|droid|htc|lumia|blackberry|kindle|otterbox|lifeproof)"
    r"(?:\s+(?:[a-z]?\d+[a-z0-9+\-]*|air|mini|pro|plus|max|edge|ultra|touch|nano|defender|commuter))?"
    r"|[a-z]{1,2}\d{1,3}[a-z]?"
    r"|\d+(?:\.\d+)?\s*(?:v|volt|volts|a|amp|amps|w|watt|watts|mah|gb|mb|mm|cm|in|inch|inches|ft|feet|hz|ghz)"
    r"|usb(?:[\s\-]?(?:c|a|b|2\.0|3\.0|3\.1))?"
    r"|micro[\s\-]?usb|type[\s\-]?c|lightning|bluetooth|qi|nfc|lte|gsm|cdma|verizon|at&t|sprint|t-mobile"
    r")\b",
    re.IGNORECASE,
)

ABBREVIATION_MAP = {
    "w/": "with",
    "w/o": "without",
    "ur": "your",
    "u": "you",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "any1": "anyone",
    "kno": "know",
    "cuz": "because",
    "batt": "battery",
    "chg": "charge",
    "chgr": "charger",
    "compat": "compatible",
    "diff": "difference",
    "info": "information",
    "pics": "pictures",
    "blk": "black",
    "wht": "white",
}

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "[EMAIL]": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE),
    "[PHONE]": re.compile(r"(?<!\d)(?:\+?1[\s.\-])?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)"),
    "[SSN]": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "[CARD]": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
}

DOMAIN_STOP_WORDS = set(ENGLISH_STOP_WORDS) - {
    "no",
    "not",
    "without",
    "none",
    "never",
    "yes",
    "off",
    "on",
    "up",
    "down",
    "top",
    "back",
    "front",
    "side",
    "two",
    "three",
    "four",
    "five",
}


def clean_html_text(text: object) -> str:
    """Decode HTML entities, strip tags and control chars, normalize whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_query(text: str) -> str:
    """Normalize shopper slang, abbreviations, and whitespace while keeping specs intact."""
    cleaned = CONTROL_CHARS_RE.sub("", text or "").strip()
    cleaned = WHITESPACE_RE.sub(" ", cleaned)
    tokens = cleaned.split()
    expanded: list[str] = []
    for tok in tokens:
        low = tok.lower().strip("?.,!")
        if low in ABBREVIATION_MAP:
            expanded.append(ABBREVIATION_MAP[low])
        else:
            expanded.append(tok)
    return " ".join(expanded).strip()


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer for BM25/QLM preserving short model names like 's4', 'v2', '2.1a'."""
    raw = SIMPLE_TOKEN_RE.findall((text or "").lower())
    return [w for w in raw if w not in ENGLISH_STOP_WORDS]


def tokenize_with_specs(text: str) -> list[str]:
    """Tokenizer that retains negation terms and dotted spec tokens like '2.1a' or 'usb-c'."""
    raw = TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw:
        if tok not in DOMAIN_STOP_WORDS:
            out.append(tok)
            if "-" in tok or "." in tok:
                out.extend(p for p in SIMPLE_TOKEN_RE.findall(tok) if p not in DOMAIN_STOP_WORDS)
    return out


def content_words(text: str) -> list[str]:
    """Lowercase alphanumeric content words (>2 chars, stop words removed) for overlap metrics."""
    return [
        w
        for w in SIMPLE_TOKEN_RE.findall(str(text or "").lower())
        if len(w) > 2 and w not in ENGLISH_STOP_WORDS
    ]


def extract_entities(text: str) -> set[str]:
    """Extract normalized product models, specs, carriers, and technical tokens."""
    found: set[str] = set()
    for match in SPEC_ENTITY_RE.findall(text or ""):
        norm = WHITESPACE_RE.sub(" ", match.lower().strip())
        if len(norm) >= 2:
            found.add(norm)
    return found


def word_overlap(answer: str, evidence_text: str) -> float | None:
    """Fraction of answer content words present in evidence_text (None if <3 content words)."""
    words = set(content_words(answer))
    if len(words) < 3:
        return None
    evidence_words = set(content_words(evidence_text))
    return len(words & evidence_words) / len(words)


def mask_pii(text: str) -> str:
    """Mask email addresses, phone numbers, SSNs, and payment card numbers before logging."""
    masked = text or ""
    for tag, pattern in PII_PATTERNS.items():
        masked = pattern.sub(tag, masked)
    return masked
