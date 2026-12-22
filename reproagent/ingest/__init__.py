"""Deterministic M1 paper ingestion (no LLM calls)."""

from reproagent.ingest.fetch_paper import fetch_paper
from reproagent.ingest.models import (
    Cell,
    IngestWarning,
    PaperDoc,
    SourceLocation,
    Table,
    normalize,
)

__all__ = [
    "Cell",
    "IngestWarning",
    "PaperDoc",
    "SourceLocation",
    "Table",
    "fetch_paper",
    "normalize",
]
