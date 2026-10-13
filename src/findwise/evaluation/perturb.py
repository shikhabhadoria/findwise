"""Deterministic robustness perturbation suite: typos and casual shopper slang."""

from __future__ import annotations

import random
import re

SLANG_MAP = {
    "you": "u",
    "are": "r",
    "your": "ur",
    "please": "pls",
    "with": "w/",
    "without": "w/o",
    "for": "4",
    "to": "2",
    "anyone": "any1",
    "know": "kno",
    "thanks": "thx",
    "because": "cuz",
    "battery": "batt",
}


def add_typos(question: str, rate: float = 0.18, seed: int = 42) -> str:
    """Deterministically inject swap/drop/double typos into ~rate of longer words."""
    rng = random.Random(seed)
    words = question.split()
    for i, w in enumerate(words):
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            j = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "drop", "double"])
            if op == "swap":
                w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
            elif op == "drop":
                w = w[:j] + w[j + 1 :]
            else:
                w = w[:j] + w[j] + w[j:]
            words[i] = w
    return " ".join(words)


def to_casual_slang(question: str) -> str:
    """Rewrite question into lowercase, unpunctuated mobile-shopper shorthand."""
    words = re.sub(r"[^\w\s/.-]", "", question.lower()).replace("?", "").split()
    return " ".join(SLANG_MAP.get(w, w) for w in words)
