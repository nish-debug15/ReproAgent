"""Phase 2 unit tests for fetch_paper, TeX parser, pdfplumber fallback, and normalize()."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from reproagent.ingest.fetch_paper import (
    UnsafeArchiveError,
    fetch_paper,
    parse_arxiv_id,
    safe_extract_tar,
)
from reproagent.ingest.models import normalize
from reproagent.ingest.pdf_fallback import extract_pdf_tables_from_grid
from reproagent.ingest.tex_parser import parse_tex_project


def test_normalize_rules() -> None:
    # NFKC + collapse whitespace + strip around ± + never rounds numbers
    assert normalize("  20.70  ±  0.12\n") == "20.70±0.12"
    assert normalize("ﬁle   name") == "file name"
    # Label mode drops '_' subscript markers
    assert normalize("AP_50", is_label=True) == "AP50"
    assert normalize("AP_50", is_label=False) == "AP_50"
    # Trailing zeros preserved
    assert normalize("66.30") == "66.30"


def test_parse_arxiv_id() -> None:
    assert parse_arxiv_id("2502.08474v1") == ("2502.08474", "v1")
    assert parse_arxiv_id("arxiv:2502.08474v2") == ("2502.08474", "v2")
    assert parse_arxiv_id("2502.08474") == ("2502.08474", None)
    assert parse_arxiv_id("not-an-arxiv-id.pdf") is None


def test_multicolumn_and_multirow_spans(tmp_path: Path) -> None:
    tex = r"""
\documentclass[journal]{IEEEtran}
\begin{document}
\begin{table*}[t]
\begin{tabular}{cc||c|c}
\multicolumn{2}{c||}{Setting} & \multicolumn{2}{c}{Metrics} \\
Criterion & Ratio & AP & AP$_{50}$ \\ \hline
\multirow{2}{*}{L2-norm} & 10\% & \textbf{20.70} & 37.08 \\
 & 30\% & 18.50 $\pm$ 0.10 & 31.20 \\
\end{tabular}
\caption{Detection results}
\label{tab:det}
\end{table*}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00001v1", source_sha256="abc")
    assert len(doc.tables) == 1
    tbl = doc.tables[0]
    assert tbl.number == "I"
    assert tbl.label == "tab:det"
    assert tbl.n_rows == 4
    assert tbl.n_cols == 4
    assert not any(w.code == "grid_width_mismatch" for w in tbl.warnings)

    # Check row 2 (L2-norm, 10%, 20.70 bold)
    bold_cells = [c for c in tbl.cells if c.row_idx == 2 and c.col_idx == 2]
    assert len(bold_cells) == 1
    c = bold_cells[0]
    assert c.raw_tex == r"\textbf{20.70}"
    assert c.text == "20.70"
    assert c.is_bold is True
    assert "L2-norm" in c.row_header_path
    assert "10%" in c.row_header_path
    assert "Metrics" in c.col_header_path
    assert "AP" in c.col_header_path

    # Check multirow propagated to row 3
    pm_cells = [c for c in tbl.cells if c.row_idx == 3 and c.col_idx == 2]
    assert len(pm_cells) == 1
    assert normalize(pm_cells[0].text) == "18.50±0.10"
    assert "L2-norm" in pm_cells[0].row_header_path
    assert "30%" in pm_cells[0].row_header_path


def test_stacked_tabulars_in_one_float(tmp_path: Path) -> None:
    tex = r"""
\documentclass[journal]{IEEEtran}
\begin{document}
\begin{table*}
\begin{tabular}{c|c|c}
\multicolumn{3}{c}{\textbf{Model A}} \\
Ratio & Ours & Prune \\ \hline
10\% & 69.22 & 63.74 \\
\end{tabular}
\begin{tabular}{c|c|c}
\multicolumn{3}{c}{\textbf{Model B}} \\
Ratio & Ours & Prune \\ \hline
10\% & 74.59 & 68.90 \\
\end{tabular}
\caption{Combined results}
\label{tab:combined}
\end{table*}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00002v1", source_sha256="def")
    assert len(doc.tables) == 2
    assert doc.tables[0].number == "I"
    assert doc.tables[0].panel_index == 0
    assert doc.tables[0].panel_title == "Model A"
    assert doc.tables[1].number == "I"
    assert doc.tables[1].panel_index == 1
    assert doc.tables[1].panel_title == "Model B"


def test_commented_out_table_skipped_and_input_traversal(tmp_path: Path) -> None:
    main_tex = r"""
\documentclass{article}
\begin{document}
\input{active_sec}
% \input{decoy}
% \begin{table}
% \begin{tabular}{cc} A & B \end{tabular}
% \end{table}
\end{document}
"""
    active_tex = r"""
\begin{table}
\begin{tabular}{cc}
Method & Acc \\
Ours & 91.50 \\
\end{tabular}
\caption{Real table}
\label{tab:real}
\end{table}
"""
    decoy_tex = r"""
\begin{table}
\begin{tabular}{cc}
Fake & 0.00 \\
\end{tabular}
\caption{Decoy table}
\end{table}
"""
    (tmp_path / "backup").mkdir()
    (tmp_path / "main.tex").write_text(main_tex, encoding="utf-8")
    (tmp_path / "active_sec.tex").write_text(active_tex, encoding="utf-8")
    (tmp_path / "decoy.tex").write_text(decoy_tex, encoding="utf-8")
    (tmp_path / "backup" / "old.tex").write_text(decoy_tex, encoding="utf-8")

    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00003v1", source_sha256="ghi")
    assert len(doc.tables) == 1
    assert doc.tables[0].label == "tab:real"
    assert any(w.code == "commented_table_skipped" for w in doc.warnings)


def test_grid_width_mismatch_warns_without_padding(tmp_path: Path) -> None:
    tex = r"""
\documentclass{article}
\begin{document}
\begin{table}
\begin{tabular}{ccc}
A & B & C \\
1 & 2 \\
\end{tabular}
\caption{Broken widths}
\end{table}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00004v1", source_sha256="jkl")
    assert len(doc.tables) == 1
    tbl = doc.tables[0]
    assert any(w.code == "grid_width_mismatch" for w in tbl.warnings)
    # Row 1 must still only have 2 cells (no silent padding)
    assert len([c for c in tbl.cells if c.row_idx == 1]) == 2


def test_unsafe_tar_member_rejected(tmp_path: Path) -> None:
    tar_path = tmp_path / "evil.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.tex")
        payload = b"bad"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with pytest.raises(UnsafeArchiveError, match="Unsafe tar member path"):
        safe_extract_tar(tar_path, tmp_path / "out")

    sym_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo("link.tex")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(UnsafeArchiveError, match="Link tar member rejected"):
        safe_extract_tar(sym_tar, tmp_path / "out2")


def test_pdfplumber_fallback_warns_missing_headers() -> None:
    grid = [
        ["L2-norm", None, None, "L2-GM", None],
        ["Ours", "NM", "Prune", "Ours", "NM"],
        ["69.22", "66.96", "63.74", "69.12", "66.59"],
        ["62.49", "55.70", "42.81", "62.27", "55.39"],
    ]
    tbl, warns = extract_pdf_tables_from_grid(
        grid, filename="anchor.pdf", page_num=8, table_idx=0
    )
    codes = {w.code for w in warns}
    assert "pdf_heuristic_headers" in codes
    assert "pdf_missing_row_headers" in codes
    assert "pdf_missing_columns" in codes
    assert tbl.source == "pdf"


def test_fetch_paper_cache_offline_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    fp = importlib.import_module("reproagent.ingest.fetch_paper")

    tar_buf = io.BytesIO()
    tex = b"\\documentclass{article}\\begin{document}Hello\\end{document}"
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("main.tex")
        info.size = len(tex)
        tf.addfile(info, io.BytesIO(tex))
    payload = tar_buf.getvalue()

    calls = 0

    def fake_download(url: str, **kwargs):
        nonlocal calls
        calls += 1
        return payload

    monkeypatch.setattr(fp, "_download_bytes", fake_download)
    doc1 = fetch_paper("arxiv:9999.00001v1", cache_dir=tmp_path / "cache")
    assert calls == 1
    assert doc1.paper_id == "arxiv:9999.00001v1"

    # Second call must be 100% offline (zero downloads)
    doc2 = fetch_paper("arxiv:9999.00001v1", cache_dir=tmp_path / "cache", offline=True)
    assert calls == 1
    assert doc2.source_sha256 == doc1.source_sha256


def test_multirow_empty_multicolumn_wrapper_not_warning(tmp_path: Path) -> None:
    tex = r"""
\documentclass{article}
\begin{document}
\begin{table}
\begin{tabular}{ccc}
Criterion & Ratio & Acc \\
\multirow{3}{*}{L2-norm} & 10\% & 69.22 \\
\multicolumn{1}{c|}{} & 20\% & 62.49 \\
\multicolumn{1}{c|}{REAL} & 30\% & 47.59 \\
\end{tabular}
\caption{Overlap check}
\end{table}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00005v1", source_sha256="mno")
    overlaps = [w for w in doc.warnings if w.code == "multirow_nonempty_overlap"]
    assert len(overlaps) == 1
    assert "REAL" in overlaps[0].message


def test_multiple_captions_in_one_float_and_caption_star(tmp_path: Path) -> None:
    tex = r"""
\documentclass[journal]{IEEEtran}
\begin{document}
\begin{table*}
\begin{tabular}{cc}
A & B \\
1 & 2 \\
\end{tabular}
\caption{First subtable}
\label{tab:first}
\begin{tabular}{cc}
C & D \\
3 & 4 \\
\end{tabular}
\caption{Second subtable}
\label{tab:second}
\begin{tabular}{cc}
E & F \\
5 & 6 \\
\end{tabular}
\caption*{Unnumbered note}
\end{table*}
\begin{table}
\caption{Above caption}
\label{tab:above}
\begin{tabular}{cc}
G & H \\
7 & 8 \\
\end{tabular}
\end{table}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00006v1", source_sha256="pqr")
    assert len(doc.tables) == 4
    assert [(t.number, t.caption, t.label) for t in doc.tables] == [
        ("I", "First subtable", "tab:first"),
        ("II", "Second subtable", "tab:second"),
        (None, "Unnumbered note", None),
        ("III", "Above caption", "tab:above"),
    ]


def test_setcounter_and_appendix_renewcommand_thetable(tmp_path: Path) -> None:
    tex = r"""
\documentclass{article}
\begin{document}
\begin{table}
\begin{tabular}{cc} A & B \\ 1 & 2 \\ \end{tabular}
\caption{Main one}
\end{table}
\appendix
\setcounter{table}{0}
\renewcommand{\thetable}{A\arabic{table}}
\begin{table}
\begin{tabular}{cc} C & D \\ 3 & 4 \\ \end{tabular}
\caption{Appendix one}
\end{table}
\begin{table}
\begin{tabular}{cc} E & F \\ 5 & 6 \\ \end{tabular}
\caption{Appendix two}
\end{table}
\renewcommand{\thetable}{\fnsymbol{table}}
\begin{table}
\begin{tabular}{cc} G & H \\ 7 & 8 \\ \end{tabular}
\caption{Unsupported format}
\end{table}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00007v1", source_sha256="stu")
    assert [t.number for t in doc.tables[:3]] == ["1", "A1", "A2"]
    assert any(w.code == "unsupported_table_counter" for w in doc.warnings)


def test_multirow_mixed_row_headers_and_pct_result_columns(tmp_path: Path) -> None:
    tex = r"""
\documentclass{article}
\begin{document}
\begin{table}
\begin{tabular}{ccc|cc}
\multicolumn{2}{c}{} & Method & Acc & Gain \\
Criterion & Ratio & Base & 25.35 & 42.75 \\
\multirow{2}{*}{L2-norm} & \multirow{2}{*}{10\%} & Prune & 20.7 & 37.08 \\
\multicolumn{1}{c}{} &  & Ours & 22.63 & 39.83 \\
\end{tabular}
\caption{Multi-column row headers}
\end{table}
\begin{table}
\begin{tabular}{c|cc}
Method & Top1 & Top5 \\
Baseline & 91.2\% & 99.1\% \\
Ours & 93.4\% & 99.5\% \\
\end{tabular}
\caption{Percentage result values}
\end{table}
\begin{table}
\begin{tabular}{c|cc}
Layer & Train & Test \\
1 & 80.1 & 75.2 \\
2 & 85.4 & 79.6 \\
\end{tabular}
\caption{Numeric leading label column}
\end{table}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00008v1", source_sha256="vwx")

    # Table 1: all 3 leading label columns (Criterion, Ratio, Method) in row_header_path
    t1 = doc.tables[0]
    ours_acc = [c for c in t1.cells if c.text == "22.63"]
    assert len(ours_acc) == 1
    assert ours_acc[0].row_header_path == ["L2-norm", "10%", "Ours"]
    assert ours_acc[0].col_header_path == ["Acc"]

    # Table 2: % result values stay data cells (NOT absorbed into row_header_path)
    t2 = doc.tables[1]
    pct_cell = [c for c in t2.cells if c.text == "93.4%"]
    assert len(pct_cell) == 1
    assert pct_cell[0].row_header_path == ["Ours"]
    assert pct_cell[0].col_header_path == ["Top1"]

    # Table 3: numeric leading column (1, 2) triggers unclear boundary warning (never silently guessed)
    t3 = doc.tables[2]
    assert any(w.code == "row_header_boundary_unclear" for w in t3.warnings)


def test_caption_below_and_above_ownership_grouping(tmp_path: Path) -> None:
    tex = r"""
\documentclass{article}
\begin{document}
\begin{table*}
\begin{tabular}{cc} A & B \\ 1 & 2 \\ \end{tabular}
\caption{Single below}
\label{tab:one}
\begin{tabular}{cc} C & D \\ 3 & 4 \\ \end{tabular}
\begin{tabular}{cc} E & F \\ 5 & 6 \\ \end{tabular}
\caption{Pair below}
\label{tab:two}
\end{table*}
\begin{table*}
\caption{Pair above}
\label{tab:three}
\begin{tabular}{cc} G & H \\ 7 & 8 \\ \end{tabular}
\begin{tabular}{cc} I & J \\ 9 & 10 \\ \end{tabular}
\caption{Single above}
\label{tab:four}
\begin{tabular}{cc} K & L \\ 11 & 12 \\ \end{tabular}
\end{table*}
\end{document}
"""
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    doc = parse_tex_project(tmp_path, paper_id="arxiv:0000.00009v1", source_sha256="yz1")
    assert [(t.number, t.panel_index, t.label) for t in doc.tables] == [
        ("1", 0, "tab:one"),
        ("2", 0, "tab:two"),
        ("2", 1, "tab:two"),
        ("3", 0, "tab:three"),
        ("3", 1, "tab:three"),
        ("4", 0, "tab:four"),
    ]
