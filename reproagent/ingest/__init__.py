"""Deterministic M1 paper ingestion (no LLM calls)."""

from reproagent.ingest.fetch_paper import fetch_paper
from reproagent.ingest.models import (
    Cell,
    EvidenceItem,
    IngestWarning,
    PaperDoc,
    ReadmeCommand,
    RepoFlag,
    RepoMap,
    SourceLocation,
    Table,
    normalize,
)
from reproagent.ingest.repo_map import map_local_repo, repo_map

__all__ = [
    "Cell",
    "EvidenceItem",
    "IngestWarning",
    "PaperDoc",
    "ReadmeCommand",
    "RepoFlag",
    "RepoMap",
    "SourceLocation",
    "Table",
    "fetch_paper",
    "map_local_repo",
    "normalize",
    "repo_map",
]
