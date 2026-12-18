"""Clean raw slang CSV data and build the local vectorstore index."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from rag.embedder import create_embedder, normalize_text, strip_vietnamese_accents
from rag.vectorstore import VectorStore


REQUIRED_COLUMNS = ("term", "meaning")
OPTIONAL_COLUMNS = ("example", "context", "origin", "tone", "variants", "source_url")


def clean_slang_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, trim, deduplicate, and enrich the slang dictionary DataFrame."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    cleaned = df.copy()
    for col in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS):
        if col not in cleaned.columns:
            cleaned[col] = ""
        cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()

    cleaned = cleaned[(cleaned["term"] != "") & (cleaned["meaning"] != "")].copy()
    cleaned["normalized_term"] = cleaned["term"].map(
        lambda value: strip_vietnamese_accents(normalize_text(value))
    )
    cleaned = cleaned.drop_duplicates(subset=["normalized_term"], keep="first")
    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def build_pipeline(
    raw_path: Path = settings.raw_data_path,
    processed_path: Path = settings.processed_data_path,
    vectorstore_dir: Path = settings.vectorstore_dir,
    embedding_backend: str = settings.embedding_backend,
    embedding_model: str = settings.embedding_model,
) -> tuple[int, Path]:
    """Run data cleaning, persist slang_cleaned.csv, and build the vectorstore."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw slang dictionary not found: {raw_path}")

    raw_df = pd.read_csv(raw_path, encoding="utf-8")
    cleaned_df = clean_slang_dataframe(raw_df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False, encoding="utf-8")

    records = cleaned_df.to_dict(orient="records")
    embedder = create_embedder(backend=embedding_backend, model_name=embedding_model)
    store = VectorStore.from_records(records=records, embedder=embedder)
    saved_dir = store.save(vectorstore_dir)
    return len(records), saved_dir


def main() -> None:
    count, saved_dir = build_pipeline()
    print(f"Cleaned {count} slang entries -> {settings.processed_data_path}")
    print(f"Saved vectorstore index -> {saved_dir}")


if __name__ == "__main__":
    main()
