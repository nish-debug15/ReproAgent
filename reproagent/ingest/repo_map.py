"""Deterministic static repository mapper (no execution, no imports, no pip install)."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
from pathlib import Path

from reproagent.ingest.models import (
    EvidenceItem,
    IngestWarning,
    ReadmeCommand,
    RepoFlag,
    RepoMap,
)

DEFAULT_REPO_CACHE_DIR = Path(".cache/reproagent/repos")

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}
_DEP_FILENAMES = re.compile(
    r"^(?:requirements.*\.txt|pyproject\.toml|setup\.py|environment.*\.ya?ml)$",
    re.IGNORECASE,
)
_README_RE = re.compile(r"^readme(?:\.[^.]+)?$", re.IGNORECASE)
_README_DEP_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\d+[\.\)]?\s+)?(?:requirements|dependencies|environment|installation|setup|prerequisites)\b",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_PROSE_DEP_BULLET_RE = re.compile(
    r"^\s*[-*•]\s+`?([A-Za-z][A-Za-z0-9_.\-]*\s*(?:==|>=|<=|~=|!=|>|<|\s)\s*v?\d+(?:\.\d+)*(?:[A-Za-z0-9_.\-]*)?)`?\s*$"
)
_PYTHON_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:CUDA_VISIBLE_DEVICES=\S+\s+)?(?:python3?|torchrun)\s+(.+)$")
_CKPT_RE = re.compile(
    r"(?:\.(?:pth|pt|ckpt|safetensors|bin)\b|load_state_dict\(|pretrained\s*=\s*True|drive\.google\.com|huggingface\.co|dropbox\.com)",
    re.IGNORECASE,
)
_DATASET_RE = re.compile(
    r"\b(?:ImageNet|CIFAR-?100?|CIFAR-?10|COCO(?:201[47])?|FashionMNIST|MNIST|CUB-?200|ImageFolder|torchvision\.datasets)\b",
    re.IGNORECASE,
)
_HARDCODED_PATH_RE = re.compile(
    r"""(?P<quote>['"])(?P<path>(?:/(?:home|root|data|mnt|workspace|scratch|ssd|hdd|dataset|datasets|checkpoint|checkpoints|tmp)/[^'"\n]+|[A-Za-z]:[/\\][^'"\n]+))(?P=quote)"""
)
_CUDA_RE = re.compile(
    r"(?:\.cuda\(|torch\.cuda|['\"]cuda(?::\d+)?['\"]|nn\.DataParallel|DistributedDataParallel|CUDA_VISIBLE_DEVICES|cudnn)"
)
_PY_VER_RE = re.compile(r"python[=\s:<>~'\"]*([23]\.\d+(?:\.\d+)?)", re.IGNORECASE)


def _iter_repo_files(root: Path, *, warnings: list[IngestWarning]) -> list[Path]:
    """Walk repo files without following symlinks."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        base = Path(dirpath)
        for fname in sorted(filenames):
            p = base / fname
            if p.is_symlink():
                rel = str(p.relative_to(root)).replace("\\", "/")
                warnings.append(
                    IngestWarning(
                        code="symlink_skipped",
                        message=f"Skipped symlink: {rel}",
                        location=rel,
                    )
                )
                continue
            files.append(p)
    return files


def _rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def _git_clone_shallow(repo_url: str, dest: Path) -> str:
    """Shallow clone with no submodules and no LFS download; return commit SHA."""
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--no-recurse-submodules",
                repo_url,
                str(dest),
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    res = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.stdout.strip()


def _unparse_safe(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _parse_python_file(
    path: Path,
    rel: str,
    *,
    entry_points: list[EvidenceItem],
    argparse_flags: list[RepoFlag],
    warnings: list[IngestWarning],
) -> None:
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        warnings.append(
            IngestWarning(
                code="file_read_error",
                message=str(exc),
                location=rel,
            )
        )
        return

    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError as exc:
        lineno = exc.lineno or 1
        warnings.append(
            IngestWarning(
                code="python_ast_syntax_error",
                message=f"AST parse failed for {rel}:{lineno}: {exc.msg}",
                location=f"{rel}:{lineno}",
            )
        )
        return

    for node in ast.walk(tree):
        # Entry point check: if __name__ == "__main__":
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = _unparse_safe(node.test.left)
            comps = [_unparse_safe(c) for c in node.test.comparators]
            if left == "__name__" and any(c in ("'__main__'", '"__main__"', "__main__") for c in comps):
                entry_points.append(
                    EvidenceItem(value=rel, file=rel, line=node.lineno)
                )

        # Argparse flag extraction: *.add_argument(...)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                names: list[str] = []
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value.startswith("-"):
                            names.append(arg.value)
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                flag_type = _unparse_safe(kw_map.get("type"))
                default = _unparse_safe(kw_map.get("default"))
                req_val = _unparse_safe(kw_map.get("required"))
                required = req_val == "True"
                for name in names:
                    argparse_flags.append(
                        RepoFlag(
                            script=rel,
                            name=name,
                            flag_type=flag_type,
                            default=default,
                            required=required,
                            file=rel,
                            line=node.lineno,
                        )
                    )


def _scan_text_patterns(
    path: Path,
    rel: str,
    *,
    checkpoints: list[EvidenceItem],
    datasets: list[EvidenceItem],
    hardcoded_paths: list[EvidenceItem],
    cuda_assumptions: list[EvidenceItem],
) -> None:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if _CKPT_RE.search(line):
            checkpoints.append(EvidenceItem(value=stripped[:140], file=rel, line=lineno))
        if _DATASET_RE.search(line):
            datasets.append(EvidenceItem(value=stripped[:140], file=rel, line=lineno))
        for m in _HARDCODED_PATH_RE.finditer(line):
            hardcoded_paths.append(EvidenceItem(value=m.group("path"), file=rel, line=lineno))
        if _CUDA_RE.search(line):
            cuda_assumptions.append(EvidenceItem(value=stripped[:140], file=rel, line=lineno))


def _scan_dependencies(
    path: Path,
    rel: str,
    *,
    dependencies: list[EvidenceItem],
    python_version: EvidenceItem | None,
) -> EvidenceItem | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return python_version

    lower_name = path.name.lower()
    for lineno, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if python_version is None and ("python" in s.lower() or "requires-python" in s.lower()):
            m = _PY_VER_RE.search(s)
            if m:
                python_version = EvidenceItem(value=m.group(1), file=rel, line=lineno)
        if lower_name.startswith("requirements") and lower_name.endswith(".txt"):
            dependencies.append(EvidenceItem(value=s, file=rel, line=lineno))
        elif lower_name.endswith((".yml", ".yaml")):
            if s.startswith("- ") and not s.startswith("- -"):
                dependencies.append(EvidenceItem(value=s[2:].strip(), file=rel, line=lineno))
        elif lower_name == "pyproject.toml":
            if re.search(r'["\'][A-Za-z0-9_.-]+(?:[<>=!~]+[^"\']+)["\']', s):
                dependencies.append(EvidenceItem(value=s, file=rel, line=lineno))
        elif lower_name == "setup.py":
            if "install_requires" in s or re.search(r'["\'][A-Za-z0-9_.-]+[<>=!~]+', s):
                dependencies.append(EvidenceItem(value=s, file=rel, line=lineno))
    return python_version


def _check_pretrained_paths(
    tokens: list[str],
    *,
    rel: str,
    lineno: int,
    existing_files: set[str],
    warnings: list[IngestWarning],
) -> None:
    """Check every --pretrained <path> argument against existing repo files."""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        val: str | None = None
        if tok == "--pretrained" and i + 1 < len(tokens):
            val = tokens[i + 1]
            i += 2
        elif tok.startswith("--pretrained="):
            val = tok.split("=", 1)[1]
            i += 1
        else:
            i += 1
            continue

        if not val or val.lower() in ("true", "false", "none"):
            continue
        if val.startswith(("http://", "https://")):
            continue
        norm = val.strip().lstrip("./").replace("\\", "/")
        if norm not in existing_files:
            warnings.append(
                IngestWarning(
                    code="missing_pretrained_file",
                    message=f"Command references missing --pretrained file '{val}'",
                    location=f"{rel}:{lineno}",
                )
            )


def _extract_command_info(
    cmd: str,
    *,
    rel: str,
    lineno: int,
    existing_files: set[str],
    flags_by_script: dict[str, set[str]],
    warnings: list[IngestWarning] | None = None,
) -> ReadmeCommand | None:
    m = _PYTHON_CMD_RE.search(cmd)
    if not m:
        return None
    tail = m.group(1).strip()
    try:
        tokens = shlex.split(tail, posix=True)
    except ValueError:
        tokens = tail.split()
    if not tokens:
        return None

    # Find first .py script token
    script: str | None = None
    script_idx = -1
    for i, tok in enumerate(tokens):
        if tok == "-m":
            return ReadmeCommand(raw_command=cmd.strip(), file=rel, line=lineno)
        if tok.endswith(".py"):
            script = tok.lstrip("./").replace("\\", "/")
            script_idx = i
            break

    if script is None:
        return ReadmeCommand(raw_command=cmd.strip(), file=rel, line=lineno)

    missing_file = script not in existing_files
    unknown_flags: list[str] = []
    if not missing_file:
        known = flags_by_script.get(script, set())
        for tok in tokens[script_idx + 1 :]:
            if tok.startswith("-") and tok != "-":
                flag = tok.split("=", 1)[0]
                if flag in ("-h", "--help"):
                    continue
                if flag not in known:
                    unknown_flags.append(flag)

    if warnings is not None:
        _check_pretrained_paths(
            tokens[script_idx + 1 :],
            rel=rel,
            lineno=lineno,
            existing_files=existing_files,
            warnings=warnings,
        )

    return ReadmeCommand(
        raw_command=cmd.strip(),
        file=rel,
        line=lineno,
        referenced_script=script,
        missing_file=missing_file,
        unknown_flags=unknown_flags,
    )


def _scan_readme_prose_deps(
    path: Path,
    rel: str,
    *,
    dependencies: list[EvidenceItem],
    python_version: EvidenceItem | None,
) -> EvidenceItem | None:
    """Extract Python/library versions from README requirement/setup sections."""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return python_version

    in_dep_section = False
    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if _MD_HEADING_RE.match(raw_line):
            in_dep_section = bool(_README_DEP_HEADING_RE.match(raw_line))
            continue
        if not in_dep_section:
            if _README_DEP_HEADING_RE.match(raw_line):
                in_dep_section = True
            continue
        if not stripped:
            continue
        m = _PROSE_DEP_BULLET_RE.match(raw_line)
        if not m:
            continue
        entry = re.sub(r"\s+", " ", m.group(1)).strip()
        if entry.lower().startswith("python"):
            if python_version is None:
                m_ver = _PY_VER_RE.search(entry)
                if m_ver:
                    python_version = EvidenceItem(
                        value=m_ver.group(1),
                        file=rel,
                        line=lineno,
                        source="readme",
                    )
        else:
            dependencies.append(
                EvidenceItem(value=entry, file=rel, line=lineno, source="readme")
            )
    return python_version


def _scan_readme_or_shell(
    path: Path,
    rel: str,
    *,
    is_shell: bool,
    existing_files: set[str],
    flags_by_script: dict[str, set[str]],
    readme_commands: list[ReadmeCommand],
    warnings: list[IngestWarning],
) -> None:
    """Extract run commands from README (fenced OR unfenced/indented) or *.sh scripts."""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        lineno = i + 1

        if not is_shell and stripped.startswith("```"):
            i += 1
            continue

        if stripped and not stripped.startswith("#"):
            # Unwrap simple inline-code single-line commands like `python main.py ...`
            candidate = stripped
            if not is_shell and candidate.startswith("`") and candidate.endswith("`") and len(candidate) > 2:
                candidate = candidate[1:-1].strip()
            parts = [candidate]
            while parts[-1].endswith("\\") and i + 1 < len(lines):
                parts[-1] = parts[-1][:-1].rstrip()
                i += 1
                parts.append(lines[i].strip())
            joined = " ".join(p for p in parts if p)
            rc = _extract_command_info(
                joined,
                rel=rel,
                lineno=lineno,
                existing_files=existing_files,
                flags_by_script=flags_by_script,
                warnings=warnings,
            )
            if rc is not None:
                readme_commands.append(rc)
                if rc.missing_file:
                    warnings.append(
                        IngestWarning(
                            code="readme_missing_file",
                            message=f"Command references missing file '{rc.referenced_script}'",
                            location=f"{rel}:{lineno}",
                        )
                    )
                if rc.unknown_flags:
                    warnings.append(
                        IngestWarning(
                            code="readme_unknown_flags",
                            message=(
                                f"Command for '{rc.referenced_script}' uses unknown flag(s): "
                                f"{', '.join(rc.unknown_flags)}"
                            ),
                            location=f"{rel}:{lineno}",
                        )
                    )
        i += 1


def map_local_repo(
    repo_dir: str | Path,
    *,
    repo_url: str,
    commit_sha: str,
) -> RepoMap:
    """Statically inspect a local repo directory into a RepoMap."""
    root = Path(repo_dir).resolve()
    warnings: list[IngestWarning] = []
    files = _iter_repo_files(root, warnings=warnings)
    existing_files = {_rel(p, root) for p in files}

    entry_points: list[EvidenceItem] = []
    argparse_flags: list[RepoFlag] = []
    dependencies: list[EvidenceItem] = []
    python_version: EvidenceItem | None = None
    checkpoints: list[EvidenceItem] = []
    datasets: list[EvidenceItem] = []
    hardcoded_paths: list[EvidenceItem] = []
    cuda_assumptions: list[EvidenceItem] = []
    readme_commands: list[ReadmeCommand] = []

    # Pass 1: Python AST, dependencies, static text scans
    for p in files:
        rel = _rel(p, root)
        if p.suffix == ".py":
            _parse_python_file(
                p,
                rel,
                entry_points=entry_points,
                argparse_flags=argparse_flags,
                warnings=warnings,
            )
            _scan_text_patterns(
                p,
                rel,
                checkpoints=checkpoints,
                datasets=datasets,
                hardcoded_paths=hardcoded_paths,
                cuda_assumptions=cuda_assumptions,
            )
        elif p.suffix == ".sh":
            entry_points.append(EvidenceItem(value=rel, file=rel, line=1))
            _scan_text_patterns(
                p,
                rel,
                checkpoints=checkpoints,
                datasets=datasets,
                hardcoded_paths=hardcoded_paths,
                cuda_assumptions=cuda_assumptions,
            )
        if _DEP_FILENAMES.match(p.name):
            python_version = _scan_dependencies(
                p,
                rel,
                dependencies=dependencies,
                python_version=python_version,
            )

    # Index parsed argparse flags by script path
    flags_by_script: dict[str, set[str]] = {}
    for f in argparse_flags:
        flags_by_script.setdefault(f.script, set()).add(f.name)

    # Pass 2: README* (any extension) and *.sh commands + README prose deps when no manifest
    has_manifest_deps = bool(dependencies)
    for p in files:
        rel = _rel(p, root)
        if _README_RE.match(p.name):
            _scan_readme_or_shell(
                p,
                rel,
                is_shell=False,
                existing_files=existing_files,
                flags_by_script=flags_by_script,
                readme_commands=readme_commands,
                warnings=warnings,
            )
            if not has_manifest_deps:
                python_version = _scan_readme_prose_deps(
                    p,
                    rel,
                    dependencies=dependencies,
                    python_version=python_version,
                )
        elif p.suffix == ".sh":
            _scan_readme_or_shell(
                p,
                rel,
                is_shell=True,
                existing_files=existing_files,
                flags_by_script=flags_by_script,
                readme_commands=readme_commands,
                warnings=warnings,
            )

    # Never emit silent empty lists for critical reproduction fields.
    if not readme_commands:
        warnings.append(
            IngestWarning(
                code="no_run_commands_found",
                message="No python/torchrun run commands found in README or *.sh files.",
                location=None,
            )
        )
    if not dependencies:
        warnings.append(
            IngestWarning(
                code="no_dependencies_found",
                message="No dependencies found in manifests or README prose.",
                location=None,
            )
        )
    if python_version is None:
        warnings.append(
            IngestWarning(
                code="no_python_version_found",
                message="No Python version requirement found in manifests or README prose.",
                location=None,
            )
        )

    return RepoMap(
        repo_url=repo_url,
        commit_sha=commit_sha,
        entry_points=entry_points,
        argparse_flags=argparse_flags,
        readme_commands=readme_commands,
        dependencies=dependencies,
        python_version=python_version,
        checkpoint_requirements=checkpoints,
        dataset_requirements=datasets,
        hardcoded_paths=hardcoded_paths,
        cuda_assumptions=cuda_assumptions,
        warnings=warnings,
    )


def repo_map(
    repo: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_REPO_CACHE_DIR,
) -> RepoMap:
    """Clone (if URL) or open (if local path) a repo and statically produce a RepoMap."""
    repo_str = str(repo).strip()
    local_candidate = Path(repo_str)
    if local_candidate.is_dir():
        sha = "local"
        if (local_candidate / ".git").exists():
            try:
                res = subprocess.run(
                    ["git", "-C", str(local_candidate), "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                sha = res.stdout.strip()
            except Exception:
                sha = "local"
        return map_local_repo(local_candidate, repo_url=repo_str, commit_sha=sha)

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", repo_str.rstrip("/").split("/")[-1].removesuffix(".git"))
    dest = Path(cache_dir) / slug
    commit_sha = _git_clone_shallow(repo_str, dest)
    return map_local_repo(dest, repo_url=repo_str, commit_sha=commit_sha)
