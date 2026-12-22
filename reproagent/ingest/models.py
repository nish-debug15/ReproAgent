"""Pydantic models and text normalization for deterministic M1 ingestion."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

_WS_RE = re.compile(r"\s+")
_PM_WS_RE = re.compile(r"\s*±\s*")


def normalize(value: str, *, is_label: bool = False) -> str:
    """Single canonical normalizer for scorer matching (never alters raw_tex).

    - Unicode NFKC normalization
    - Collapse whitespace runs to a single space and strip
    - Remove whitespace around '±'
    - When `is_label=True`, drop '_' subscript markers in header labels
    - Never parses or rounds numbers
    """
    text = unicodedata.normalize("NFKC", value)
    if is_label:
        text = text.replace("_", "")
    text = _WS_RE.sub(" ", text).strip()
    text = _PM_WS_RE.sub("±", text)
    return text


class IngestWarning(BaseModel):
    code: str
    message: str
    location: str | None = None


class SourceLocation(BaseModel):
    file: str
    line: int | None = None
    page: int | None = None


class Cell(BaseModel):
    row_idx: int
    col_idx: int
    raw_tex: str | None = None
    text: str
    is_bold: bool = False
    row_header_path: list[str] = Field(default_factory=list)
    col_header_path: list[str] = Field(default_factory=list)
    location: SourceLocation


class Table(BaseModel):
    table_id: str
    number: str | None = None
    panel_index: int = 0
    panel_title: str | None = None
    label: str | None = None
    caption: str | None = None
    source: Literal["tex", "pdf"]
    n_rows: int
    n_cols: int
    cells: list[Cell] = Field(default_factory=list)
    warnings: list[IngestWarning] = Field(default_factory=list)


class PaperDoc(BaseModel):
    paper_id: str
    source_sha256: str
    source_kind: Literal["arxiv_tex", "pdf"]
    title: str | None = None
    text: str
    tables: list[Table] = Field(default_factory=list)
    warnings: list[IngestWarning] = Field(default_factory=list)
