# Known Limitations (as of `m1-frozen`)

Recorded honestly without post-hoc patching. Changes under `reproagent/` or `eval/score_ingest.py` after `m1-frozen` require explicit approval.

## 1. `lbyl-09` — math/punctuation rendering mismatch in `tex_parser` & `normalize()`
- **Status:** Unfixed (`8/9` on anchor `arxiv:2502.08474v1` TeX primary; `0` ambiguous).
- **Where:** `tab:param:ResNet34:ImageNet-p0` (Table `A5`), cell `r3c1`.
- **Structurally extracted correctly** (`number="A5"`, `row=["10%"]`, `col=["L2-norm", "OURS", "λ_1 / λ_2"]`).
- **Why it failed:**
  - Column header: gold normalized `['l2-norm', 'ours', 'λ1/λ2']` vs cell normalized `['l2-norm', 'ours', 'λ1 / λ2']` (spaces around `/`).
  - Value: gold normalized `'7×10−5/0.05'` (Unicode minus + superscript from PDF) vs cell normalized `'7×10^-5 / 0.05'` (`pylatexenc` caret notation + spaces around `/`).
- **Classification:** Parser rendering + `normalize()` representation gap (not a missing table or misparsed header hierarchy).

## 2. `pdfplumber` fallback — `0/9` on anchor multi-level tables
- **Status:** Known limitation (not worked on in M1).
- On `arxiv:2502.08474v1`, `pdfplumber` (`0.11.11`, MIT) dropped row headers and merged group headers, and could not populate `panel_title`, scoring `0/9`.
- `pdf_fallback.py` explicitly emits `pdf_heuristic_headers` stating headers are unreliable, plus `pdf_missing_row_headers` and `pdf_missing_columns` where detected.

## 3. Amazon Bedrock `cacheWriteInputTokens` cost gap
- **Status:** Logged in `reproagent/models.py`, not yet tracked or billed.
- Per AWS Bedrock Converse API `TokenUsage` docs, `inputTokens` excludes both `cacheReadInputTokens` and `cacheWriteInputTokens`. `cacheReadInputTokens` is now billed correctly (`e3ed46d`); `cacheWriteInputTokens` is not yet captured on `ModelResponse`.

## 4. Non-commented row-header boundary warnings on anchor
- `experiments.tex:371`: Column 1 mixes text and numeric values (20% non-numeric).
- `appendix.tex:248`: Column 1 mixes text and numeric values (25% non-numeric).
