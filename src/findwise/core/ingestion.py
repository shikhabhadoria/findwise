"""Production ETL pipeline for the Amazon Cell Phones & Accessories knowledge base."""

from __future__ import annotations

import ast
import gzip
import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from findwise.core.text import clean_html_text, content_words, mask_pii

logger = logging.getLogger(__name__)

DATASET_URLS: dict[str, str] = {
    "qa": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon/qa/qa_Cell_Phones_and_Accessories.json.gz",
    "meta": "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Cell_Phones_and_Accessories.json.gz",
    "reviews": "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Cell_Phones_and_Accessories_5.json.gz",
}

ASIN_RE = re.compile(r"'asin': '([^']+)'")
NON_ANSWER_RE = re.compile(r"\b(?:i don'?t know|not sure|no idea|can'?t say|sorry)\b", re.IGNORECASE)


def _read_python_lines(path: Path, keep_asins: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if keep_asins is not None:
                m = ASIN_RE.search(line)
                if not m or m.group(1) not in keep_asins:
                    continue
            rows.append(ast.literal_eval(line))
    return rows


def download_raw_files(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, url in DATASET_URLS.items():
        target = raw_dir / url.split("/")[-1]
        if not target.exists():
            tmp = target.with_suffix(target.suffix + ".part")
            logger.info("Downloading %s", url)
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
        paths[key] = target
    return paths


def _format_product_doc(row: Any) -> str:
    parts = [f"Product: {row.title}"]
    if row.brand:
        parts.append(f"Brand: {row.brand}")
    if pd.notna(row.price):
        parts.append(f"Price: ${row.price:.2f}")
    if row.description:
        parts.append(f"Description: {row.description}")
    return "\n".join(parts)



def run_ingestion(raw_dir: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Download, clean, scrub PII, group-split by ASIN, and export Parquet + CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = download_raw_files(raw_dir)

    qa_raw = pd.DataFrame(_read_python_lines(paths["qa"]))
    meta_raw = pd.DataFrame(_read_python_lines(paths["meta"], keep_asins=set(qa_raw["asin"])))
    reviews_raw = pd.read_json(paths["reviews"], lines=True, compression="gzip", dtype=False)

    products = meta_raw[["asin", "title", "brand", "price", "description"]].copy()
    for col in ("title", "brand", "description"):
        products[col] = products[col].map(clean_html_text).map(mask_pii)
    products["price"] = pd.to_numeric(products["price"], errors="coerce")
    products = products[(products.title != "") | (products.description != "")].drop_duplicates("asin")

    reviews = reviews_raw[["asin", "overall", "summary", "reviewText", "unixReviewTime"]].rename(
        columns={"overall": "rating", "reviewText": "review_text", "unixReviewTime": "review_time"}
    )
    reviews["summary"] = reviews["summary"].map(clean_html_text).map(mask_pii)
    reviews["review_text"] = reviews["review_text"].map(clean_html_text).map(mask_pii)
    reviews = reviews[reviews.review_text != ""].drop_duplicates(["asin", "review_text"])

    qa = qa_raw.copy()
    qa["question"] = qa["question"].map(clean_html_text).map(mask_pii)
    qa["answer"] = qa["answer"].map(clean_html_text).map(mask_pii)
    qa = qa[(qa.question != "") & (qa.answer != "")].drop_duplicates(["asin", "question"])
    non_ans = (qa.answer.str.split().str.len() <= 8) & qa.answer.str.contains(NON_ANSWER_RE)
    qa = qa[~non_ans]

    rag_ready = set(products.asin) & set(reviews.asin) & set(qa.asin)
    qa = qa[qa.asin.isin(rag_ready)].copy()
    products = products[products.asin.isin(rag_ready)].copy()
    reviews = reviews[reviews.asin.isin(rag_ready)].copy()
    qa["answer_type"] = qa["answerType"].map({"Y": "Yes", "N": "No", "?": "Unclear"}).fillna("Open")

    kb_vocab: dict[str, set[str]] = {
        str(a): set(content_words(" ".join(g.summary + " " + g.review_text)))
        for a, g in reviews.groupby("asin")
    }
    for a, d, t in products[["asin", "description", "title"]].itertuples(index=False):
        kb_vocab.setdefault(str(a), set()).update(content_words(f"{t} {d}"))

    qa["answer_kb_overlap"] = [
        len(w & kb_vocab.get(str(s), set())) / len(w) if len(w) >= 3 else float("nan")
        for s, a in zip(qa.asin, qa.answer, strict=True)
        for w in (set(content_words(a)),)
    ]

    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    _, temp_idx = next(outer.split(qa, groups=qa.asin))
    temp = qa.iloc[temp_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(inner.split(temp, groups=temp.asin))
    qa["split"] = "train"
    qa.loc[temp.index[val_idx], "split"] = "val"
    qa.loc[temp.index[test_idx], "split"] = "test"

    product_docs = pd.DataFrame({
        "doc_id": products.asin + "_info", "asin": products.asin,
        "source": "product_info", "rating": np.nan, "text": products.apply(_format_product_doc, axis=1),
    })
    reviews = reviews.reset_index(drop=True)
    review_docs = pd.DataFrame({
        "doc_id": reviews.asin + "_review_" + reviews.groupby("asin").cumcount().astype(str),
        "asin": reviews.asin, "source": "review", "rating": reviews.rating.astype(float),
        "text": (reviews.summary + ". " + reviews.review_text).str.strip(". "),
    })
    kb = pd.concat([product_docs, review_docs], ignore_index=True)
    kb["split"] = kb.asin.map(qa.drop_duplicates("asin").set_index("asin").split)

    qa_out = qa.assign(product_title=qa.asin.map(products.set_index("asin").title)).reset_index(drop=True)
    qa_out.insert(0, "qid", [f"q{i:05d}" for i in range(len(qa_out))])
    qa_out = qa_out[[
        "qid", "split", "asin", "product_title", "questionType", "answer_type",
        "question", "answer", "answer_kb_overlap", "unixTime",
    ]].rename(columns={"questionType": "question_type", "unixTime": "answer_time"})

    for split_name in ("train", "val", "test"):
        qa_out[qa_out.split == split_name].drop(columns="split").to_csv(out_dir / f"{split_name}.csv", index=False)
    kb.to_parquet(out_dir / "knowledge_base.parquet", index=False)

    manifest = {
        "raw_questions": int(len(qa_raw)), "clean_questions": int(len(qa_out)),
        "clean_products": int(qa_out.asin.nunique()), "kb_documents": int(len(kb)),
        "kb_products": int(len(product_docs)), "kb_reviews": int(len(review_docs)),
        "splits": {k: int(v) for k, v in qa_out.split.value_counts().items()}, "seed": seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
