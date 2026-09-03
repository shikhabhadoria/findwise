"""Temporary prototype loader."""
import pandas as pd
def load_raw_kb(p): return pd.read_parquet(p)
