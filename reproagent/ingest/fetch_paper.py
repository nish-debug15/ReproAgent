"""arXiv / local PDF fetcher with version pinning, SHA-256 caching, and safe tar extraction."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from reproagent.ingest.models import IngestWarning, PaperDoc
from reproagent.ingest.pdf_fallback import parse_pdf
from reproagent.ingest.tex_parser import parse_tex_project

DEFAULT_CACHE_DIR = Path(".cache/reproagent/papers")
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024      # 50 MB
MAX_EXTRACTED_BYTES = 100 * 1024 * 1024    # 100 MB
DEFAULT_TIMEOUT_S = 30
DEFAULT_RETRIES = 3

_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(v\d+)?$", re.IGNORECASE)
_ATOM_ID_RE = re.compile(r"<id>https?://arxiv\.org/abs/([^<]+)</id>")


class UnsafeArchiveError(ValueError):
    """Raised when an archive contains path traversal, links, or exceeds size caps."""


def parse_arxiv_id(raw: str) -> tuple[str, str | None] | None:
    """Return (base_id, version_or_none) if `raw` is an arXiv ID, else None."""
    m = _ARXIV_ID_RE.match(raw.strip())
    if not m:
        return None
    return m.group(1), (m.group(2).lower() if m.group(2) else None)


def _download_bytes(
    url: str,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ReproAgent/0.1 (paper-reproduction research tool)"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UnsafeArchiveError(
                            f"Download from {url} exceeded max size ({max_bytes} bytes)."
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except UnsafeArchiveError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(2.0 ** attempt, 4.0))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def resolve_arxiv_version(
    base_id: str,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
) -> str:
    """Resolve an unversioned arXiv ID to its latest pinned version (e.g. '2502.08474v1')."""
    url = f"https://export.arxiv.org/api/query?id_list={base_id}"
    data = _download_bytes(url, timeout_s=timeout_s, retries=retries, max_bytes=1_048_576)
    text = data.decode("utf-8", errors="ignore")
    m = _ATOM_ID_RE.search(text)
    if not m:
        raise RuntimeError(f"Could not resolve latest version for arXiv:{base_id}")
    return m.group(1).strip()


def safe_extract_tar(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
) -> None:
    """Safely extract a tar archive using filter='data' plus explicit size/path checks."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    total_size = 0

    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise UnsafeArchiveError(f"Unsafe tar member path: {member.name}")
            if member.issym() or member.islnk():
                raise UnsafeArchiveError(f"Link tar member rejected: {member.name}")
            if member.isdev():
                raise UnsafeArchiveError(f"Device tar member rejected: {member.name}")
            total_size += member.size
            if total_size > max_extracted_bytes:
                raise UnsafeArchiveError(
                    f"Archive extraction exceeds max size ({max_extracted_bytes} bytes)."
                )
        tf.extractall(path=dest, members=members, filter="data")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _index_path(cache_dir: Path) -> Path:
    return cache_dir / "index.json"


def _load_index(cache_dir: Path) -> dict[str, dict]:
    p = _index_path(cache_dir)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _save_index(cache_dir: Path, idx: dict[str, dict]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    _index_path(cache_dir).write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")


def _is_tar_gzip(data: bytes) -> bool:
    return len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B


def _is_pdf(data: bytes) -> bool:
    return data[:4] == b"%PDF"


def fetch_paper(
    source: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    offline: bool = False,
) -> PaperDoc:
    """Fetch and parse an arXiv paper or local PDF deterministically.

    - Caches raw artifacts and parsed `paper.json` by SHA-256 content hash.
    - Second run on the same pinned ID or PDF path reads exclusively from cache.
    - Unversioned arXiv IDs are resolved, recorded with their pinned version, and cached.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    index = _load_index(cache)

    source_str = str(source).strip()
    arxiv_parsed = parse_arxiv_id(source_str)

    # Case 1: Local PDF path
    if arxiv_parsed is None:
        pdf_path = Path(source_str)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Paper source is not a valid arXiv ID or file: {source_str}")
        data = pdf_path.read_bytes()
        sha = _sha256_bytes(data)
        entry_dir = cache / sha
        cached_doc = entry_dir / "paper.json"
        if cached_doc.exists():
            return PaperDoc.model_validate_json(cached_doc.read_text(encoding="utf-8"))

        entry_dir.mkdir(parents=True, exist_ok=True)
        local_pdf = entry_dir / pdf_path.name
        local_pdf.write_bytes(data)
        doc = parse_pdf(local_pdf, paper_id=pdf_path.name, source_sha256=sha)
        cached_doc.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return doc

    # Case 2: arXiv ID (pinned or unversioned)
    base_id, ver = arxiv_parsed
    if ver is None:
        key_unver = f"arxiv:{base_id}"
        if key_unver in index:
            pinned_id = index[key_unver]["pinned_id"]
        elif offline:
            raise RuntimeError(f"Offline mode: unversioned {key_unver} is not cached.")
        else:
            resolved = resolve_arxiv_version(base_id, timeout_s=timeout_s, retries=retries)
            pinned_id = f"arxiv:{resolved}"
    else:
        pinned_id = f"arxiv:{base_id}{ver}"

    # Cache hit: second run is 100% offline.
    if pinned_id in index:
        sha = index[pinned_id]["sha256"]
        cached_doc = cache / sha / "paper.json"
        if cached_doc.exists():
            return PaperDoc.model_validate_json(cached_doc.read_text(encoding="utf-8"))

    if offline:
        raise RuntimeError(f"Offline mode: {pinned_id} is not cached in {cache}")

    bare_id = pinned_id.split(":", 1)[1]
    extra_warnings: list[IngestWarning] = []

    # Try arXiv e-print TeX source first
    data = _download_bytes(
        f"https://arxiv.org/e-print/{bare_id}",
        timeout_s=timeout_s,
        retries=retries,
    )
    sha = _sha256_bytes(data)
    entry_dir = cache / sha
    entry_dir.mkdir(parents=True, exist_ok=True)

    doc: PaperDoc | None = None
    if _is_tar_gzip(data):
        archive_path = entry_dir / "source.tar.gz"
        archive_path.write_bytes(data)
        tex_dir = entry_dir / "tex"
        safe_extract_tar(archive_path, tex_dir)
        try:
            doc = parse_tex_project(tex_dir, paper_id=pinned_id, source_sha256=sha)
        except Exception as exc:
            extra_warnings.append(
                IngestWarning(
                    code="tex_parse_failed_fallback_pdf",
                    message=f"TeX source parsing failed ({exc}); falling back to pdfplumber.",
                )
            )
    elif _is_pdf(data):
        pdf_path = entry_dir / f"{bare_id}.pdf"
        pdf_path.write_bytes(data)
        doc = parse_pdf(pdf_path, paper_id=pinned_id, source_sha256=sha)

    if doc is None:
        pdf_bytes = _download_bytes(
            f"https://arxiv.org/pdf/{bare_id}",
            timeout_s=timeout_s,
            retries=retries,
        )
        sha = _sha256_bytes(pdf_bytes)
        entry_dir = cache / sha
        entry_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = entry_dir / f"{bare_id}.pdf"
        pdf_path.write_bytes(pdf_bytes)
        doc = parse_pdf(pdf_path, paper_id=pinned_id, source_sha256=sha)
        doc.warnings.extend(extra_warnings)
    elif extra_warnings:
        doc.warnings.extend(extra_warnings)

    (entry_dir / "paper.json").write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    index[pinned_id] = {"sha256": sha, "source_kind": doc.source_kind}
    if ver is None:
        index[f"arxiv:{base_id}"] = {"sha256": sha, "pinned_id": pinned_id}
    _save_index(cache, index)
    return doc
