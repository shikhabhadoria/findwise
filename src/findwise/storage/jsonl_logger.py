"""Prototype append-only JSONL logger."""
import json
def append_jsonl(p, row):
    with open(p, "a") as f: f.write(json.dumps(row) + "\n")
