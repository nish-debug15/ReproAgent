"""Deterministic ingestion scorer against eval/gold/*.yaml (read-only gold).

Usage:
    python eval/score_ingest.py --gold eval/gold/lbyl.yaml --paper-json .cache/reproagent/papers/<sha>/paper.json
    python eval/score_ingest.py --gold eval/gold/lbyl.yaml --pdf <path-to-pdf>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from reproagent.ingest.models import Cell, PaperDoc, Table, normalize
from reproagent.ingest.pdf_fallback import parse_pdf


def _table_matches(table: Table, gold_table: str, gold_panel: str) -> bool:
    # For PDF fallback, printed table numbers are often None; allow matching across tables only when table is set.
    if table.source == "tex":
        if normalize(table.number or "", is_label=True).lower() != normalize(gold_table, is_label=True).lower():
            return False
    else:
        # In PDF fallback, if table.number is unavailable, don't reject solely on None number
        if table.number is not None:
            if normalize(table.number, is_label=True).lower() != normalize(gold_table, is_label=True).lower():
                return False

    if gold_panel.strip():
        pt = normalize(table.panel_title or "", is_label=True).lower()
        gp = normalize(gold_panel, is_label=True).lower()
        if gp not in pt:
            return False
    return True


def _labels_present(required: list[str], actual_path: list[str]) -> bool:
    norm_actual = [normalize(x, is_label=True).lower() for x in actual_path]
    for req in required:
        req_n = normalize(req, is_label=True).lower()
        if not any(req_n == a or req_n in a for a in norm_actual):
            return False
    return True


def score_doc(doc: PaperDoc, gold: dict) -> tuple[int, int, int, list[dict]]:
    claims = gold.get("claims", [])
    passed = 0
    ambiguous = 0
    results: list[dict] = []

    for cl in claims:
        cid = cl["id"]
        g_table = str(cl.get("table", ""))
        g_panel = str(cl.get("panel", ""))
        g_row = [str(x) for x in cl.get("row", [])]
        g_col = [str(x) for x in cl.get("column", [])]
        g_val = str(cl.get("value", ""))
        g_val_n = normalize(g_val)

        # Find all cells matching table + panel + row labels + column labels
        header_matches: list[tuple[Table, Cell]] = []
        exact_matches: list[tuple[Table, Cell]] = []

        for tbl in doc.tables:
            if not _table_matches(tbl, g_table, g_panel):
                continue
            for cell in tbl.cells:
                if not cell.row_header_path and not cell.col_header_path:
                    continue
                if _labels_present(g_row, cell.row_header_path) and _labels_present(g_col, cell.col_header_path):
                    header_matches.append((tbl, cell))
                    if normalize(cell.text) == g_val_n:
                        exact_matches.append((tbl, cell))

        if len(exact_matches) == 1 and len(header_matches) == 1:
            tbl, cell = exact_matches[0]
            passed += 1
            results.append(
                {
                    "id": cid,
                    "status": "PASS",
                    "expected": g_val,
                    "got": cell.text,
                    "table_id": tbl.table_id,
                    "matches": 1,
                    "reason": "",
                }
            )
        elif len(exact_matches) > 1 or len(header_matches) > 1:
            ambiguous += 1
            first_tid = (exact_matches or header_matches)[0][0].table_id
            got_vals = [c.text for _t, c in (exact_matches or header_matches)[:3]]
            results.append(
                {
                    "id": cid,
                    "status": "FAIL",
                    "expected": g_val,
                    "got": str(got_vals),
                    "table_id": first_tid,
                    "matches": len(exact_matches) if exact_matches else len(header_matches),
                    "reason": f"ambiguous ({len(header_matches)} header matches, {len(exact_matches)} value matches)",
                }
            )
        else:
            # Diagnose which criterion failed (pass rule unchanged: 0 or >1 matches = FAIL).
            num_tables = [
                t for t in doc.tables
                if (t.source == "pdf" and t.number is None)
                or normalize(t.number or "", is_label=True).lower() == normalize(g_table, is_label=True).lower()
            ]
            panel_tables = [t for t in num_tables if _table_matches(t, g_table, g_panel)]
            if not num_tables:
                failed_crit = "number"
            elif not panel_tables:
                failed_crit = "panel"
            else:
                row_ok = any(
                    _labels_present(g_row, c.row_header_path)
                    for t in panel_tables for c in t.cells
                    if c.row_header_path or c.col_header_path
                )
                col_ok = any(
                    _labels_present(g_col, c.col_header_path)
                    for t in panel_tables for c in t.cells
                    if c.row_header_path or c.col_header_path
                )
                if not row_ok:
                    failed_crit = "row"
                elif not col_ok:
                    failed_crit = "column"
                else:
                    failed_crit = "value"

            any_val_hits = [
                (t.table_id, c.row_header_path, c.col_header_path)
                for t in panel_tables
                for c in t.cells
                if normalize(c.text) == g_val_n
            ]
            reason = f"failed={failed_crit}"
            got = "NONE"
            tid = panel_tables[0].table_id if panel_tables else "NONE"
            if any_val_hits:
                tid = any_val_hits[0][0]
                got = f"val_found_at row={any_val_hits[0][1]} col={any_val_hits[0][2]}"
            results.append(
                {
                    "id": cid,
                    "status": "FAIL",
                    "expected": g_val,
                    "got": got,
                    "table_id": tid,
                    "matches": 0,
                    "reason": reason,
                }
            )

    return passed, len(claims), ambiguous, results


def _print_report(label: str, doc: PaperDoc, gold: dict) -> int:
    passed, total, ambiguous, results = score_doc(doc, gold)
    recall = (passed / total) if total else 0.0
    print(f"=== SCORE REPORT: {label} ({doc.paper_id}, source={doc.source_kind}) ===")
    print(f"tables={len(doc.tables)} | passed={passed}/{total} ({recall:.1%}) | ambiguous={ambiguous}")
    print("-" * 100)
    for r in results:
        extra = f" | {r['reason']}" if r["reason"] else ""
        print(
            f"{r['status']:4s} | {r['id']:8s} | expected={r['expected']!r:16s} | "
            f"got={r['got']!r} | table_id={r['table_id']}{extra}"
        )
    print("-" * 100)
    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score ingested PaperDoc against gold YAML.")
    parser.add_argument("--gold", required=True, help="Path to read-only eval/gold/*.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--paper-json", help="Path to cached PaperDoc JSON (TeX path).")
    group.add_argument("--pdf", help="Path to local PDF (pdfplumber fallback path).")
    args = parser.parse_args(argv)

    gold = yaml.safe_load(Path(args.gold).read_text(encoding="utf-8"))
    if args.paper_json:
        doc = PaperDoc.model_validate_json(Path(args.paper_json).read_text(encoding="utf-8"))
        return _print_report("TeX primary", doc, gold)

    import hashlib

    pdf_path = Path(args.pdf)
    sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    doc = parse_pdf(pdf_path, paper_id=gold.get("paper", pdf_path.name), source_sha256=sha)
    return _print_report("pdfplumber fallback", doc, gold)


if __name__ == "__main__":
    sys.exit(main())
