"""Unit tests for eval/score_ingest.py exact header-label matching."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from reproagent.ingest.models import Cell, PaperDoc, SourceLocation, Table

_SPEC = importlib.util.spec_from_file_location("score_ingest", Path("eval/score_ingest.py"))
assert _SPEC and _SPEC.loader
score_ingest = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(score_ingest)


def test_exact_label_match_distinguishes_ap_ap50_ap75() -> None:
    loc = SourceLocation(file="main.tex", line=1)
    tbl = Table(
        table_id="tab:ap",
        number="I",
        source="tex",
        n_rows=2,
        n_cols=4,
        cells=[
            Cell(row_idx=1, col_idx=1, text="22.63", row_header_path=["L2-norm", "10%", "Ours"], col_header_path=["AP"], location=loc),
            Cell(row_idx=1, col_idx=2, text="39.83", row_header_path=["L2-norm", "10%", "Ours"], col_header_path=["AP_50"], location=loc),
            Cell(row_idx=1, col_idx=3, text="22.85", row_header_path=["L2-norm", "10%", "Ours"], col_header_path=["AP_75"], location=loc),
        ],
    )
    doc = PaperDoc(paper_id="arxiv:0000.00000v1", source_sha256="test", source_kind="arxiv_tex", text="", tables=[tbl])
    gold = {
        "claims": [
            {
                "id": "c-ap",
                "table": "I",
                "panel": "",
                "row": ["L2-norm", "10%", "Ours"],
                "column": ["AP"],
                "value": "22.63",
            },
            {
                "id": "c-ap50",
                "table": "I",
                "panel": "",
                "row": ["L2-norm", "10%", "Ours"],
                "column": ["AP50"],
                "value": "39.83",
            },
        ]
    }
    passed, total, ambiguous, results = score_ingest.score_doc(doc, gold)
    assert passed == 2
    assert total == 2
    assert ambiguous == 0
    assert all(r["status"] == "PASS" for r in results)
