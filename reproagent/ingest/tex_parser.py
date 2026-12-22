"""Deterministic arXiv LaTeX table & text extractor using pylatexenc."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.latexwalker import (
    LatexCharsNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexMathNode,
    LatexWalker,
)

from reproagent.ingest.models import (
    Cell,
    IngestWarning,
    PaperDoc,
    SourceLocation,
    Table,
)

_L2T = LatexNodes2Text()
_BOLD_MACROS = {"textbf", "mathbf", "bf", "bfseries"}
_NUM_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:\s*[±]\s*\d+(?:[.,]\d+)?)?%?$")
_ROMAN = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]
_RULE_LINE_RE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|Xhline\{[^}]*\}|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}|addlinespace(?:\[[^\]]*\])?|arrayrulecolor\{[^}]*\})",
)
_OPTIONAL_BRACKET_RE = re.compile(r"^\s*\[[^\]]*\]")
_COMMENT_TABLE_RE = re.compile(r"^[ \t]*%.*\\begin\{table\*?\}", re.MULTILINE)


def _to_roman(num: int) -> str:
    out: list[str] = []
    n = num
    for val, sym in _ROMAN:
        while n >= val:
            out.append(sym)
            n -= val
    return "".join(out)


def _to_alph(num: int, *, upper: bool = True) -> str:
    if num <= 0:
        return str(num)
    chars: list[str] = []
    n = num
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr((ord("A") if upper else ord("a")) + rem))
    return "".join(reversed(chars))


_THE_TABLE_TOKEN_RE = re.compile(r"\\(arabic|Roman|roman|Alph|alph)\s*\{\s*table\s*\}")
_UNSUPPORTED_COUNTER_RE = re.compile(r"\\(?:addtocounter|stepcounter|refstepcounter)\s*\{\s*table\s*\}")


def _format_table_counter(num: int, fmt: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        kind = m.group(1)
        if kind == "arabic":
            return str(num)
        if kind == "Roman":
            return _to_roman(num)
        if kind == "roman":
            return _to_roman(num).lower()
        if kind == "Alph":
            return _to_alph(num, upper=True)
        return _to_alph(num, upper=False)

    return _THE_TABLE_TOKEN_RE.sub(_repl, fmt).strip()


def _validate_thetable_format(fmt: str) -> bool:
    stripped = _THE_TABLE_TOKEN_RE.sub("", fmt)
    return "\\" not in stripped and bool(_THE_TABLE_TOKEN_RE.search(fmt))


@dataclass
class _CaptionInfo:
    start: int
    end: int
    starred: bool
    text: str
    label: str | None
    number: str | None = None


def _associate_tabulars_and_captions(
    tabulars: list[tuple[int, int, str]],
    captions: list[_CaptionInfo],
) -> tuple[list[tuple[tuple[int, int, str], _CaptionInfo | None, int]], bool]:
    """Associate tabulars with captions inside one float/minipage/subtable.

    Returns (assignments, is_ambiguous), where each assignment is
    (tabular_tuple, caption_or_none, panel_index).
    """
    if not tabulars:
        return [], False
    if not captions:
        return [(tab, None, i) for i, tab in enumerate(tabulars)], False
    if len(captions) == 1:
        return [(tab, captions[0], i) for i, tab in enumerate(tabulars)], False
    if len(captions) == len(tabulars):
        return [(tab, cap, 0) for tab, cap in zip(tabulars, captions)], False

    # Check pure below-caption layout: first element is a tabular and last element is a caption.
    if tabulars[0][0] < captions[0].start and tabulars[-1][0] < captions[-1].start:
        assignments: list[tuple[tuple[int, int, str], _CaptionInfo | None, int]] = []
        cap_idx = 0
        panel_counts: dict[int, int] = {}
        for tab in tabulars:
            while cap_idx < len(captions) and captions[cap_idx].start < tab[0]:
                cap_idx += 1
            if cap_idx >= len(captions):
                return [(t, None, i) for i, t in enumerate(tabulars)], True
            p_idx = panel_counts.get(cap_idx, 0)
            panel_counts[cap_idx] = p_idx + 1
            assignments.append((tab, captions[cap_idx], p_idx))
        return assignments, False

    # Check pure above-caption layout: first element is a caption and every tabular follows a caption.
    if captions[0].start < tabulars[0][0]:
        assignments = []
        cap_idx = -1
        panel_counts = {}
        for tab in tabulars:
            while cap_idx + 1 < len(captions) and captions[cap_idx + 1].start < tab[0]:
                cap_idx += 1
            if cap_idx < 0:
                return [(t, None, i) for i, t in enumerate(tabulars)], True
            p_idx = panel_counts.get(cap_idx, 0)
            panel_counts[cap_idx] = p_idx + 1
            assignments.append((tab, captions[cap_idx], p_idx))
        return assignments, False

    return [(tab, None, i) for i, tab in enumerate(tabulars)], True


def _extract_subgroups(float_body: str) -> list[tuple[int, int]]:
    """Return non-overlapping (start, end) spans for \\begin{minipage}/\\begin{subtable}."""
    spans: list[tuple[int, int]] = []
    pat = re.compile(r"\\begin\{(minipage|subtable)\}")
    pos = 0
    while True:
        m = pat.search(float_body, pos)
        if not m:
            break
        env = m.group(1)
        end_tag = f"\\end{{{env}}}"
        end_idx = float_body.find(end_tag, m.end())
        if end_idx == -1:
            break
        spans.append((m.start(), end_idx + len(end_tag)))
        pos = end_idx + len(end_tag)
    return spans


def _extract_captions(float_body: str) -> list[_CaptionInfo]:
    """Extract all \\caption[*]{...} with optional trailing \\label{...} in order."""
    captions: list[_CaptionInfo] = []
    pat = re.compile(r"\\caption(\*?)\s*(?:\[[^\]]*\])?\s*\{")
    for m in pat.finditer(float_body):
        starred = m.group(1) == "*"
        raw, end_pos = _unwrap_group(float_body, m.end() - 1)
        if raw is None:
            continue
        # Look for an immediately following \label{...} before next \caption or \begin{tabular}
        next_tail = float_body[end_pos:]
        stop_m = re.search(r"\\caption\*?\s*(?:\[|\{)|\\begin\{tabular\*?\}", next_tail)
        label_window = next_tail[: stop_m.start()] if stop_m else next_tail
        lbl = _extract_command_arg(label_window, "label")
        if lbl is not None:
            lbl = lbl.strip()
        captions.append(
            _CaptionInfo(
                start=m.start(),
                end=end_pos,
                starred=starred,
                text=_render_latex_text(raw),
                label=lbl,
            )
        )
    return captions


def strip_tex_comments(tex: str) -> str:
    """Strip unescaped '%' comments while preserving line count."""
    out_lines: list[str] = []
    for line in tex.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _render_latex_text(raw: str) -> str:
    """Render LaTeX fragment to plain text via pylatexenc (no numeric conversion)."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    try:
        rendered = _L2T.latex_to_text(cleaned)
    except Exception:
        rendered = cleaned
    rendered = re.sub(r"\s+", " ", rendered).strip()
    return rendered


def _looks_numeric(text: str) -> bool:
    t = text.strip()
    return bool(t) and bool(_NUM_RE.match(t))


def _contains_bold_macro(raw: str) -> bool:
    return any(f"\\{m}" in raw for m in _BOLD_MACROS)


def _unwrap_group(raw: str, pos: int) -> tuple[str | None, int]:
    """Extract content of the next {...} group starting at or after pos."""
    n = len(raw)
    while pos < n and raw[pos].isspace():
        pos += 1
    if pos >= n or raw[pos] != "{":
        return None, pos
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = raw[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start:i], i + 1
        i += 1
    return None, pos


def _unwrap_span_macros(raw_cell: str) -> tuple[str, int, int]:
    """Peel \\multicolumn{c}{align}{...} and \\multirow{r}{w}{...} wrappers.

    Returns (inner_tex, colspan, rowspan).
    """
    colspan = 1
    rowspan = 1
    cur = raw_cell.strip()

    for _ in range(4):
        if cur.startswith("\\multicolumn"):
            pos = len("\\multicolumn")
            c_str, pos = _unwrap_group(cur, pos)
            _align, pos = _unwrap_group(cur, pos)
            inner, _end = _unwrap_group(cur, pos)
            if c_str is not None and inner is not None:
                try:
                    colspan = max(1, int(c_str.strip()))
                except ValueError:
                    colspan = 1
                cur = inner.strip()
                continue
        if cur.startswith("\\multirow"):
            pos = len("\\multirow")
            # Optional [vpos] argument
            m_opt = _OPTIONAL_BRACKET_RE.match(cur[pos:])
            if m_opt:
                pos += m_opt.end()
            r_str, pos = _unwrap_group(cur, pos)
            _width, pos = _unwrap_group(cur, pos)
            inner, _end = _unwrap_group(cur, pos)
            if r_str is not None and inner is not None:
                try:
                    # Handle negative rowspans (e.g. \multirow{-3}{*}{...}) as abs span >= 1
                    rowspan = max(1, abs(int(float(r_str.strip()))))
                except ValueError:
                    rowspan = 1
                cur = inner.strip()
                continue
        break

    return cur, colspan, rowspan


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split LaTeX text on `sep` only at brace depth 0 (respecting escapes)."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    sep_len = len(sep)
    while i < n:
        ch = text[i]
        if ch == "\\":
            if sep == "\\\\" and depth == 0 and text.startswith("\\\\", i):
                parts.append("".join(buf))
                buf = []
                i += 2
                # Skip optional [vspace] or '*' after \\
                if i < n and text[i] == "*":
                    i += 1
                m_opt = _OPTIONAL_BRACKET_RE.match(text[i:])
                if m_opt:
                    i += m_opt.end()
                continue
            buf.append(ch)
            if i + 1 < n:
                buf.append(text[i + 1])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        if depth == 0 and sep != "\\\\" and text.startswith(sep, i):
            parts.append("".join(buf))
            buf = []
            i += sep_len
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


@dataclass
class _GridSlot:
    raw_tex: str
    text: str
    is_bold: bool
    colspan: int
    rowspan: int
    origin_row: int
    origin_col: int
    line: int


@dataclass
class _TrackedLine:
    text: str
    file: str
    line: int


def find_root_tex(tex_dir: Path) -> Path | None:
    """Find the active root .tex file containing \\documentclass."""
    candidates: list[Path] = []
    for p in sorted(tex_dir.glob("*.tex")):
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        stripped = strip_tex_comments(content)
        if "\\documentclass" in stripped:
            candidates.append(p)
    if not candidates:
        return None
    for p in candidates:
        if p.stem.lower() == "main":
            return p
    return candidates[0]


def _resolve_input_path(base_dir: Path, root_dir: Path, target: str) -> Path | None:
    t = target.strip().strip('"').strip("'")
    if not t:
        return None
    candidates = [base_dir / t, root_dir / t]
    if not t.endswith(".tex"):
        candidates.extend([base_dir / f"{t}.tex", root_dir / f"{t}.tex"])
    root_resolved = root_dir.resolve()
    for c in candidates:
        try:
            resolved = c.resolve()
        except OSError:
            continue
        if resolved.is_file() and root_resolved in resolved.parents:
            return resolved
    return None


def load_active_tex_lines(
    root_file: Path,
    root_dir: Path,
    *,
    warnings: list[IngestWarning],
) -> list[_TrackedLine]:
    """Traverse active \\input/\\include graph from root_file with file:line tracking."""
    visited: set[Path] = set()
    lines: list[_TrackedLine] = []

    def _visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        rel = str(resolved.relative_to(root_dir.resolve())).replace("\\", "/")
        raw = resolved.read_text(encoding="utf-8", errors="ignore")

        # Record commented-out tables as explicit warnings (never parsed).
        for m in _COMMENT_TABLE_RE.finditer(raw):
            lineno = raw.count("\n", 0, m.start()) + 1
            warnings.append(
                IngestWarning(
                    code="commented_table_skipped",
                    message="Skipped commented-out table environment.",
                    location=f"{rel}:{lineno}",
                )
            )

        stripped = strip_tex_comments(raw)
        for idx, line in enumerate(stripped.splitlines(), start=1):
            m_inp = re.search(r"\\(?:input|include)\s*\{([^}]+)\}", line)
            if m_inp:
                # Preserve anything before \input on the same line
                before = line[: m_inp.start()].strip()
                if before:
                    lines.append(_TrackedLine(text=before, file=rel, line=idx))
                child = _resolve_input_path(resolved.parent, root_dir, m_inp.group(1))
                if child is not None:
                    _visit(child)
                else:
                    warnings.append(
                        IngestWarning(
                            code="missing_input_file",
                            message=f"Could not resolve \\input{{{m_inp.group(1)}}}",
                            location=f"{rel}:{idx}",
                        )
                    )
                after = line[m_inp.end() :].strip()
                if after:
                    lines.append(_TrackedLine(text=after, file=rel, line=idx))
            else:
                lines.append(_TrackedLine(text=line, file=rel, line=idx))

    _visit(root_file)
    return lines


def _extract_command_arg(text: str, command: str) -> str | None:
    m = re.search(rf"\\{command}\s*(?:\[[^\]]*\])?\s*\{{", text)
    if not m:
        return None
    val, _end = _unwrap_group(text, m.end() - 1)
    return val


def _extract_tabular_bodies(float_text: str) -> list[tuple[int, int, str]]:
    """Return list of (start, end, body_tex) for every \\begin{tabular*} inside float_text."""
    results: list[tuple[int, int, str]] = []
    pattern = re.compile(r"\\begin\{tabular\*?\}")
    pos = 0
    while True:
        m = pattern.search(float_text, pos)
        if not m:
            break
        env_name = "tabular*" if "*" in m.group(0) else "tabular"
        i = m.end()
        # Skip optional width (for tabular*), optional [pos], and required {colspec}
        if env_name == "tabular*":
            _w, i = _unwrap_group(float_text, i)
        m_opt = _OPTIONAL_BRACKET_RE.match(float_text[i:])
        if m_opt:
            i += m_opt.end()
        _colspec, body_start = _unwrap_group(float_text, i)
        end_tag = f"\\end{{{env_name}}}"
        end_idx = float_text.find(end_tag, body_start)
        if end_idx == -1:
            break
        results.append((m.start(), end_idx + len(end_tag), float_text[body_start:end_idx]))
        pos = end_idx + len(end_tag)
    return results


def _parse_tabular(
    body_tex: str,
    *,
    table_id: str,
    number: str | None,
    panel_index: int,
    label: str | None,
    caption: str | None,
    file: str,
    base_line: int,
) -> Table:
    warnings: list[IngestWarning] = []
    raw_rows = _split_top_level(body_tex, "\\\\")

    # Track active multirow fills: col_idx -> (_GridSlot, remaining_rows)
    active_multirows: dict[int, tuple[_GridSlot, int]] = {}
    grid: list[list[_GridSlot | None]] = []
    row_widths: list[int] = []
    row_line = base_line

    for raw_row in raw_rows:
        row_line_count = raw_row.count("\n")
        cleaned_row = _RULE_LINE_RE.sub("", raw_row).strip()
        if not cleaned_row:
            row_line += row_line_count
            continue

        raw_cells = _split_top_level(cleaned_row, "&")
        row_slots: list[_GridSlot] = []
        col = 0

        # Pre-populate leading multirow cells
        def _consume_active_multirow(c: int) -> None:
            while c in active_multirows:
                src_slot, rem = active_multirows[c]
                row_slots.append(src_slot)
                if rem - 1 <= 0:
                    del active_multirows[c]
                else:
                    active_multirows[c] = (src_slot, rem - 1)
                c += 1
            return

        cell_idx = 0
        while cell_idx < len(raw_cells):
            if col in active_multirows:
                src_slot, rem = active_multirows[col]
                placeholder = raw_cells[cell_idx].strip()
                cell_idx += 1
                row_slots.append(src_slot)
                if rem - 1 <= 0:
                    del active_multirows[col]
                else:
                    active_multirows[col] = (src_slot, rem - 1)
                placeholder_inner, _cs, _rs = _unwrap_span_macros(placeholder)
                placeholder_text = _render_latex_text(placeholder_inner)
                if placeholder_text:
                    warnings.append(
                        IngestWarning(
                            code="multirow_nonempty_overlap",
                            message=(
                                f"Non-empty cell '{placeholder_text[:40]}' overlaps active "
                                f"multirow '{src_slot.text[:40]}' at col {col}."
                            ),
                            location=f"{file}:{row_line}",
                        )
                    )
                col += 1
                continue

            raw_cell = raw_cells[cell_idx].strip()
            cell_idx += 1
            inner_tex, colspan, rowspan = _unwrap_span_macros(raw_cell)
            rendered = _render_latex_text(inner_tex)
            bold = _contains_bold_macro(inner_tex) or _contains_bold_macro(raw_cell)

            slot = _GridSlot(
                raw_tex=raw_cell,
                text=rendered,
                is_bold=bold,
                colspan=colspan,
                rowspan=rowspan,
                origin_row=len(grid),
                origin_col=col,
                line=row_line,
            )

            for dc in range(colspan):
                row_slots.append(slot)
                if rowspan > 1:
                    active_multirows[col + dc] = (slot, rowspan - 1)
            col += colspan

        # Drain any trailing active multirows to the right
        while col in active_multirows:
            src_slot, rem = active_multirows[col]
            row_slots.append(src_slot)
            if rem - 1 <= 0:
                del active_multirows[col]
            else:
                active_multirows[col] = (src_slot, rem - 1)
            col += 1

        row_widths.append(len(row_slots))
        grid.append(row_slots)
        row_line += row_line_count

    if not grid:
        return Table(
            table_id=table_id,
            number=number,
            panel_index=panel_index,
            panel_title=None,
            label=label,
            caption=caption,
            source="tex",
            n_rows=0,
            n_cols=0,
            cells=[],
            warnings=warnings,
        )

    # Consistent grid width check (NEVER pad silently).
    unique_widths = sorted(set(row_widths))
    if len(unique_widths) > 1:
        warnings.append(
            IngestWarning(
                code="grid_width_mismatch",
                message=f"Inconsistent row widths in tabular: {unique_widths} (no silent padding applied).",
                location=f"{file}:{base_line}",
            )
        )
    n_rows = len(grid)
    n_cols = max(unique_widths)

    # Detect banner panel_title if row 0 is a single cell spanning the whole table width
    panel_title: str | None = None
    content_start_row = 0
    first_row = grid[0]
    if first_row and first_row[0] is not None and first_row[0].colspan == n_cols and n_cols > 1:
        panel_title = first_row[0].text
        content_start_row = 1

    # Identify column header rows (rows before the first row that looks mostly numeric)
    header_rows: list[int] = []
    for r_idx in range(content_start_row, n_rows):
        row = grid[r_idx]
        non_empty = [s.text for s in row if s is not None and s.text]
        if not non_empty:
            continue
        num_count = sum(1 for t in non_empty if _looks_numeric(t))
        if num_count == 0 or (num_count / len(non_empty) < 0.4 and len(header_rows) < 3):
            header_rows.append(r_idx)
        else:
            break

    data_rows = [r for r in range(content_start_row, n_rows) if r not in header_rows]

    # Identify contiguous leading row-header columns (text, multirow/repeated % labels).
    # Stop at the first numeric result column; warn if the boundary is unclear.
    row_header_cols: list[int] = []
    for c_idx in range(n_cols):
        col_entries = [
            (grid[r][c_idx], grid[r][c_idx].text)
            for r in data_rows
            if c_idx < len(grid[r]) and grid[r][c_idx] is not None and grid[r][c_idx].text
        ]
        if not col_entries:
            continue
        col_slots = [s for s, _v in col_entries]
        col_vals = [v for _s, v in col_entries]
        non_num_frac = sum(1 for v in col_vals if not _looks_numeric(v)) / len(col_vals)
        pct_vals = [v.strip() for v in col_vals if v.strip().endswith("%")]
        pct_frac = len(pct_vals) / len(col_vals)
        all_int_pct = bool(pct_vals) and all(re.match(r"^\d+%$", v) for v in pct_vals)
        has_multirow = any(s.rowspan > 1 for s in col_slots)
        has_repeated = len(set(col_vals)) < len(col_vals)

        if non_num_frac >= 0.5:
            row_header_cols.append(c_idx)
        elif (
            pct_frac > 0
            and (pct_frac + non_num_frac) >= 0.8
            and (has_multirow or has_repeated or all_int_pct or c_idx == 0)
        ):
            row_header_cols.append(c_idx)
        else:
            if c_idx == 0 and non_num_frac == 0 and pct_frac == 0:
                warnings.append(
                    IngestWarning(
                        code="row_header_boundary_unclear",
                        message="Leading column 0 is entirely numeric; it may be a numeric row-label column.",
                        location=f"{file}:{base_line}",
                    )
                )
            elif 0.1 < non_num_frac < 0.5:
                warnings.append(
                    IngestWarning(
                        code="row_header_boundary_unclear",
                        message=(
                            f"Column {c_idx} mixes text and numeric values "
                            f"({non_num_frac:.0%} non-numeric); row-header boundary may be unclear."
                        ),
                        location=f"{file}:{base_line}",
                    )
                )
            break

    # Build column header paths (outer -> inner, deduplicating repeated consecutive span labels)
    col_header_paths: dict[int, list[str]] = {c: [] for c in range(n_cols)}
    for hr in header_rows:
        row = grid[hr]
        for c_idx in range(len(row)):
            slot = row[c_idx]
            if slot is None or not slot.text:
                continue
            path = col_header_paths[c_idx]
            if not path or path[-1] != slot.text:
                path.append(slot.text)

    # Emit Cell objects (never mutate raw_tex!)
    cells: list[Cell] = []
    for r_idx, row in enumerate(grid):
        row_path: list[str] = []
        if r_idx in data_rows:
            for c_idx in row_header_cols:
                if c_idx < len(row) and row[c_idx] is not None and row[c_idx].text:
                    lbl = row[c_idx].text
                    if not row_path or row_path[-1] != lbl:
                        row_path.append(lbl)

        for c_idx, slot in enumerate(row):
            if slot is None:
                continue
            cells.append(
                Cell(
                    row_idx=r_idx,
                    col_idx=c_idx,
                    raw_tex=slot.raw_tex,
                    text=slot.text,
                    is_bold=slot.is_bold,
                    row_header_path=row_path if r_idx in data_rows else [],
                    col_header_path=col_header_paths.get(c_idx, []) if r_idx in data_rows else [],
                    location=SourceLocation(file=file, line=slot.line),
                )
            )

    return Table(
        table_id=table_id,
        number=number,
        panel_index=panel_index,
        panel_title=panel_title,
        label=label,
        caption=caption,
        source="tex",
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        warnings=warnings,
    )


def parse_tex_project(
    tex_dir: str | Path,
    *,
    paper_id: str,
    source_sha256: str,
) -> PaperDoc:
    """Parse an extracted arXiv TeX project directory into a PaperDoc."""
    root_dir = Path(tex_dir)
    root_file = find_root_tex(root_dir)
    if root_file is None:
        raise ValueError(f"No root .tex file with \\documentclass found in {root_dir}")

    warnings: list[IngestWarning] = []
    tracked = load_active_tex_lines(root_file, root_dir, warnings=warnings)
    full_text = "\n".join(tl.text for tl in tracked)

    is_ieee = bool(re.search(r"\\documentclass(?:\[[^\]]*\])?\{IEEEtran\}", full_text))
    title_raw = _extract_command_arg(full_text, "title")
    title = _render_latex_text(title_raw) if title_raw else None

    tables: list[Table] = []
    table_counter = 0
    thetable_fmt = r"\Roman{table}" if is_ieee else r"\arabic{table}"
    in_appendix = False

    # Precompute line index lookup from char offset in full_text
    line_starts: list[int] = [0]
    for tl in tracked:
        line_starts.append(line_starts[-1] + len(tl.text) + 1)

    def _offset_to_loc(offset: int) -> tuple[str, int]:
        import bisect

        idx = max(0, bisect.bisect_right(line_starts, offset) - 1)
        idx = min(idx, len(tracked) - 1)
        return tracked[idx].file, tracked[idx].line

    # Walk document events in exact order: \appendix, \setcounter{table}, \renewcommand{\thetable}, table floats
    event_re = re.compile(
        r"(?P<appendix>\\appendix\b)"
        r"|(?P<setcounter>\\setcounter\s*\{\s*table\s*\}\s*\{(?P<sc_val>[^}]*)\})"
        r"|(?P<renew>\\renewcommand\*?\s*\{\s*\\thetable\s*\}\s*\{(?P<rn_val>(?:[^{}]|\{[^{}]*\})*)\})"
        r"|(?P<unsup>\\(?:addtocounter|stepcounter|refstepcounter)\s*\{\s*table\s*\})"
        r"|(?P<float>\\begin\{table(?P<star>\*?)\}(?P<body>.*?)\\end\{table(?P=star)\})",
        re.DOTALL,
    )

    for m in event_re.finditer(full_text):
        ev_file, ev_line = _offset_to_loc(m.start())

        if m.group("appendix") is not None:
            in_appendix = True
            continue

        if m.group("setcounter") is not None:
            val_str = (m.group("sc_val") or "").strip()
            try:
                table_counter = int(val_str)
            except ValueError:
                warnings.append(
                    IngestWarning(
                        code="unsupported_table_counter",
                        message=f"Non-integer \\setcounter{{table}}{{{val_str}}}",
                        location=f"{ev_file}:{ev_line}",
                    )
                )
            continue

        if m.group("renew") is not None:
            fmt = (m.group("rn_val") or "").strip()
            if _validate_thetable_format(fmt):
                thetable_fmt = fmt
            else:
                warnings.append(
                    IngestWarning(
                        code="unsupported_table_counter",
                        message=f"Unsupported \\renewcommand{{\\thetable}}{{{fmt}}}",
                        location=f"{ev_file}:{ev_line}",
                    )
                )
            continue

        if m.group("unsup") is not None:
            warnings.append(
                IngestWarning(
                    code="unsupported_table_counter",
                    message=f"Unsupported table counter command: {m.group('unsup')}",
                    location=f"{ev_file}:{ev_line}",
                )
            )
            continue

        # Float event
        float_body = m.group("body")
        body_offset = m.start("body")
        tabulars = _extract_tabular_bodies(float_body)
        captions = _extract_captions(float_body)

        # Advance counter for each non-starred \caption in document order
        for cap in captions:
            if not cap.starred:
                table_counter += 1
                cap.number = _format_table_counter(table_counter, thetable_fmt)

        if not tabulars:
            warnings.append(
                IngestWarning(
                    code="table_without_tabular",
                    message="Table float contains no \\begin{tabular} environment.",
                    location=f"{ev_file}:{ev_line}",
                )
            )
            continue

        # Associate each tabular with its caption, respecting minipage/subtable groups.
        # Every non-starred \caption advances the counter, paired or not.
        if len(captions) == 0:
            warnings.append(
                IngestWarning(
                    code="table_without_caption",
                    message="Table float contains no \\caption.",
                    location=f"{ev_file}:{ev_line}",
                )
            )

        subgroups = _extract_subgroups(float_body)
        emitted_assignments: list[tuple[tuple[int, int, str], _CaptionInfo | None, int, bool]] = []
        if subgroups:
            used_tab_starts: set[int] = set()
            used_cap_starts: set[int] = set()
            for sg_start, sg_end in subgroups:
                sg_tabs = [t for t in tabulars if sg_start <= t[0] < sg_end]
                sg_caps = [c for c in captions if sg_start <= c.start < sg_end]
                used_tab_starts.update(t[0] for t in sg_tabs)
                used_cap_starts.update(c.start for c in sg_caps)
                sg_assign, sg_ambig = _associate_tabulars_and_captions(sg_tabs, sg_caps)
                if sg_ambig:
                    warnings.append(
                        IngestWarning(
                            code="ambiguous_table_caption",
                            message=(
                                f"Ambiguous association inside subtable/minipage: "
                                f"{len(sg_tabs)} tabulars vs {len(sg_caps)} captions."
                            ),
                            location=f"{ev_file}:{ev_line}",
                        )
                    )
                for tab, cap, p_idx in sg_assign:
                    multi = sum(1 for _t, c, _p in sg_assign if c is cap and cap is not None) > 1
                    emitted_assignments.append((tab, cap, p_idx, multi))
            rem_tabs = [t for t in tabulars if t[0] not in used_tab_starts]
            rem_caps = [c for c in captions if c.start not in used_cap_starts]
            if rem_tabs:
                rem_assign, rem_ambig = _associate_tabulars_and_captions(rem_tabs, rem_caps)
                if rem_ambig:
                    warnings.append(
                        IngestWarning(
                            code="ambiguous_table_caption",
                            message=(
                                f"Ambiguous association: {len(rem_tabs)} tabulars vs "
                                f"{len(rem_caps)} captions in one float."
                            ),
                            location=f"{ev_file}:{ev_line}",
                        )
                    )
                for tab, cap, p_idx in rem_assign:
                    multi = sum(1 for _t, c, _p in rem_assign if c is cap and cap is not None) > 1
                    emitted_assignments.append((tab, cap, p_idx, multi))
        else:
            assignments, is_ambig = _associate_tabulars_and_captions(tabulars, captions)
            if is_ambig:
                warnings.append(
                    IngestWarning(
                        code="ambiguous_table_caption",
                        message=(
                            f"Ambiguous association: {len(tabulars)} tabulars vs "
                            f"{len(captions)} captions in one float."
                        ),
                        location=f"{ev_file}:{ev_line}",
                    )
                )
            for tab, cap, p_idx in assignments:
                multi = sum(1 for _t, c, _p in assignments if c is cap and cap is not None) > 1
                emitted_assignments.append((tab, cap, p_idx, multi))

        for (t_start, _t_end, t_body), cap, panel_idx, is_multi_panel in emitted_assignments:
            t_file, t_line = _offset_to_loc(body_offset + t_start)
            number = cap.number if cap is not None else None
            caption = cap.text if cap is not None else None
            label = cap.label if cap is not None else None
            base_id = label or f"table-{number or 'unnumbered'}"
            table_id = f"{base_id}-p{panel_idx}" if is_multi_panel else base_id
            tbl = _parse_tabular(
                t_body,
                table_id=table_id,
                number=number,
                panel_index=panel_idx,
                label=label,
                caption=caption,
                file=t_file,
                base_line=t_line,
            )
            tables.append(tbl)
            warnings.extend(tbl.warnings)

    _ = in_appendix  # tracked explicitly; standard LaTeX classes rely on \renewcommand{\thetable}

    # Render document text lightly via pylatexenc LatexWalker sanity check
    rendered_text = _render_latex_text(full_text) if len(full_text) < 200_000 else full_text

    return PaperDoc(
        paper_id=paper_id,
        source_sha256=source_sha256,
        source_kind="arxiv_tex",
        title=title,
        text=rendered_text,
        tables=tables,
        warnings=warnings,
    )
