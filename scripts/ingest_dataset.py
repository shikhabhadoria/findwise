#!/usr/bin/env python3
"""Download and build the Findwise processed knowledge base from public Amazon datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from findwise.config import get_settings
from findwise.core.ingestion import run_ingestion
from findwise.logging_config import configure_logging


def main() -> None:
    cfg = get_settings()
    configure_logging(cfg.log_level)
    manifest = run_ingestion(cfg.raw_data_dir, cfg.processed_data_dir, seed=42)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
