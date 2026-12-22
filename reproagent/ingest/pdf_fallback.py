"""pdfplumber fallback table & text extractor (MIT license)."""

from __future__ import annotations

import re
from pathlib import Path

from reproagent.ingest.models import (
    Cell,
    IngestWarning,
    PaperDoc,
    SourceLocation,
    Table,
)

_NUM_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:\s*[±]\s*\d+(?:[.,]\d+)?)?%?$")


def _looks_numeric(text: str) -> bool:
    t = text.strip()
    return bool(t) and bool(_NUM_RE.match(t))


def extract_pdf_tables_from_grid(
    grid: list[list[str | None]],
    *,
    filename: str,
    page_num: int,
    table_idx: int,
) -> tuple[Table, list[IngestWarning]]:
    """Convert a raw pdfplumber table grid into a Table with explicit warnings."""
    warnings: list[IngestWarning] = [
        IngestWarning(
            code="pdf_heuristic_headers",
            message=(
                "Table extracted via pdfplumber fallback: headers are unreliable "
                "(known 0/9 limitation on anchor multi-level tables)."
            ),
            location=f"{filename}:p{page_num}",
        )
    ]
    if not grid:
        return (
            Table(
                table_id=f"table-p{page_num}-{table_idx}",
                number=None,
                panel_index=table_idx,
                source="pdf",
                n_rows=0,
                n_cols=0,
                cells=[],
                warnings=warnings,
            ),
            warnings,
        )

    widths = {len(row) for row in grid}
    if len(widths) > 1:
        warnings.append(
            IngestWarning(
                code="grid_width_mismatch",
                message=f"Inconsistent PDF row widths: {sorted(widths)}",
                location=f"{filename}:p{page_num}",
            )
        )
    n_rows = len(grid)
    n_cols = max(widths) if widths else 0

    # Heuristic: detect header rows (rows where >50% of non-empty cells are non-numeric)
    header_rows: list[int] = []
    for r_idx, row in enumerate(grid):
        non_empty = [c.strip() for c in row if c and c.strip()]
        if not non_empty:
            continue
        num_count = sum(1 for c in non_empty if _looks_numeric(c))
        if num_count == 0 or (num_count / len(non_empty) < 0.4 and r_idx < 3):
            header_rows.append(r_idx)
        else:
            break

    data_rows = [r for r in range(n_rows) if r not in header_rows]

    # Warn if first column of all data rows is numeric (row headers likely dropped by pdfplumber)
    if data_rows:
        first_col_vals = [
            (grid[r][0] or "").strip() for r in data_rows if grid[r] and len(grid[r]) > 0
        ]
        if first_col_vals and all(_looks_numeric(v) for v in first_col_vals if v):
            warnings.append(
                IngestWarning(
                    code="pdf_missing_row_headers",
                    message="Leftmost column of all data rows is numeric; row header column may have been dropped.",
                    location=f"{filename}:p{page_num}",
                )
            )

    # Warn if header row has trailing None / null cells (merged group header likely dropped)
    for hr in header_rows:
        row = grid[hr]
        none_count = sum(1 for c in row if c is None or not str(c).strip())
        if row and none_count > 0:
            warnings.append(
                IngestWarning(
                    code="pdf_missing_columns",
                    message=(
                        f"Header row {hr} has {none_count}/{len(row)} empty/null cells; "
                        "merged or trailing column headers may be missing."
                    ),
                    location=f"{filename}:p{page_num}",
                )
            )

    # Forward-fill header row labels ONLY for building header paths (never mutate raw cell text).
    col_paths: dict[int, list[str]] = {c: [] for c in range(n_cols)}
    for hr in header_rows:
        last_label = ""
        row = grid[hr]
        for c in range(len(row)):
            val = (row[c] or "").strip()
            if val:
                last_label = val
            if last_label and last_label not in col_paths[c]:
                col_paths[c].append(last_label)

    cells: list[Cell] = []
    for r_idx, row in enumerate(grid):
        row_label = (row[0] or "").strip() if row else ""
        row_path = [row_label] if (row_label and not _looks_numeric(row_label)) else []
        for c_idx, val in enumerate(row):
            text = (val or "").strip()
            cells.append(
                Cell(
                    row_idx=r_idx,
                    col_idx=c_idx,
                    raw_tex=None,
                    text=text,
                    is_bold=False,
                    row_header_path=row_path if r_idx in data_rows else [],
                    col_header_path=col_paths.get(c_idx, []) if r_idx in data_rows else [],
                    location=SourceLocation(file=filename, page=page_num),
                )
            )

    table = Table(
        table_id=f"table-p{page_num}-{table_idx}",
        number=None,
        panel_index=table_idx,
        panel_title=None,
        source="pdf",
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        warnings=warnings,
    )
    return table, warnings


def parse_pdf(pdf_path: str | Path, *, paper_id: str, source_sha256: str) -> PaperDoc:
    import pdfplumber

    path = Path(pdf_path)
    filename = path.name
    pages_text: list[str] = []
    tables: list[Table] = []
    warnings: list[IngestWarning] = []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            pages_text.append(page.extract_text() or "")
            raw_tables = page.extract_tables() or []
            for t_idx, grid in enumerate(raw_tables):
                table, t_warns = extract_pdf_tables_from_grid(
                    grid,
                    filename=filename,
                    page_num=page_num,
                    table_idx=t_idx,
                )
                tables.append(table)
                warnings.extend(t_warns)

    return PaperDoc(
        paper_id=paper_id,
        source_sha256=source_sha256,
        source_kind="pdf",
        title=None,
        text="\n\n".join(pages_text),
        tables=tables,
        warnings=warnings,
    )
