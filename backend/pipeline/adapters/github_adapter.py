"""Tree-sitter AST GitHub companion adapter with treeless partial clone."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from backend.config import Settings
from backend.pipeline.adapters.base import (
    CompanionExtractionResult,
    CompanionIngestionError,
    CompanionLimitExceededError,
    NormalizedCompanionChunk,
)
from backend.storage.s3 import S3ObjectStorage

SUPPORTED_EXTENSIONS = frozenset(
    {".py", ".ts", ".tsx", ".js", ".java", ".go", ".rs", ".sql", ".md"}
)

IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "vendor",
        "dist",
        "build",
        ".next",
        "out",
        "target",
        "__pycache__",
        ".venv",
        "venv",
        "coverage",
    }
)

_MAX_FILE_BYTES = 512 * 1024
_MAX_CHUNK_CHARS = 4500

_SQL_STMT_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?"
    r"(?:UNIQUE\s+)?(TABLE|INDEX|VIEW|FUNCTION|PROCEDURE|TRIGGER|TYPE|SCHEMA)"
    r"\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"`]+)",
    re.IGNORECASE,
)

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")

_CONTENT_TYPES: dict[str, str] = {
    ".py": "text/x-python; charset=utf-8",
    ".ts": "text/plain; charset=utf-8",
    ".tsx": "text/plain; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".java": "text/x-java-source; charset=utf-8",
    ".go": "text/plain; charset=utf-8",
    ".rs": "text/plain; charset=utf-8",
    ".sql": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}

_LANGUAGE_MAP: dict[str, tuple[str, Callable[[], Any]]] = {
    ".py": ("python", tree_sitter_python.language),
    ".js": ("javascript", tree_sitter_javascript.language),
    ".ts": ("typescript", tree_sitter_typescript.language_typescript),
    ".tsx": ("tsx", tree_sitter_typescript.language_tsx),
    ".java": ("java", tree_sitter_java.language),
    ".go": ("go", tree_sitter_go.language),
    ".rs": ("rust", tree_sitter_rust.language),
}

_FUNCTION_NODES = frozenset(
    {
        "function_definition",
        "function_declaration",
        "method_declaration",
        "method_definition",
        "function_item",
    }
)
_CLASS_NODES = frozenset(
    {
        "class_definition",
        "class_declaration",
        "interface_declaration",
        "struct_item",
        "enum_item",
        "trait_item",
        "type_alias_declaration",
        "type_spec",
    }
)
_CONTAINER_NODES = frozenset({"class_body", "declaration_list", "impl_item"})


def _build_parser(ext: str) -> tuple[str, Parser] | None:
    entry = _LANGUAGE_MAP.get(ext)
    if entry is None:
        return None
    lang_name, lang_fn = entry
    lang = Language(lang_fn())
    parser = Parser(lang)
    return lang_name, parser


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_signature(text: str) -> str:
    """Extract the first declaration line(s) up to '{' or ':' for drift comparison."""
    compact_lines: list[str] = []
    for raw in text.splitlines()[:5]:
        stripped = raw.strip()
        if not stripped:
            continue
        compact_lines.append(stripped)
        if stripped.endswith("{") or stripped.endswith(":") or "=>" in stripped:
            break
    sig = " ".join(compact_lines)
    return sig[:240]


def _extract_identifier(node: Node, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, source_bytes).strip()
    if node.type == "type_declaration":
        for child in node.children:
            if child.type == "type_spec":
                spec_name = child.child_by_field_name("name")
                if spec_name is not None:
                    return _node_text(spec_name, source_bytes).strip()
    if node.type == "impl_item":
        type_node = node.child_by_field_name("type")
        if type_node is not None:
            return _node_text(type_node, source_bytes).strip()
    return None


def _extract_ast_chunks(
    *,
    locator: str,
    content: str,
    ext: str,
    commit_sha: str,
) -> list[NormalizedCompanionChunk]:
    built = _build_parser(ext)
    if built is None:
        return []
    lang_name, parser = built
    source_bytes = content.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node
    chunks: list[NormalizedCompanionChunk] = []

    def _add_chunk(
        node: Node,
        symbol: str,
        short_symbol: str,
        chunk_type: str,
    ) -> None:
        snippet = _node_text(node, source_bytes)
        if not snippet.strip():
            return
        start_line = int(node.start_point.row) + 1
        end_line = max(start_line, int(node.end_point.row) + 1)
        chunks.append(
            NormalizedCompanionChunk(
                source_type="github",
                locator=locator,
                title_or_symbol=symbol,
                chunk_type=chunk_type,
                start_pos=start_line,
                end_pos=end_line,
                content=snippet[:_MAX_CHUNK_CHARS],
                metadata={
                    "language": lang_name,
                    "symbol_short": short_symbol,
                    "signature": _extract_signature(snippet),
                    "commit_sha": commit_sha,
                },
            )
        )

    def _walk(node: Node, parent_class: str | None = None) -> None:
        for child in node.children:
            ctype = child.type

            if ctype in {"export_statement", "decorated_definition"}:
                _walk(child, parent_class=parent_class)
                continue

            if ctype == "lexical_declaration" or ctype == "variable_declaration":
                for decl in child.children:
                    if decl.type == "variable_declarator":
                        val = decl.child_by_field_name("value")
                        name = _extract_identifier(decl, source_bytes)
                        if (
                            name
                            and val is not None
                            and val.type in {"arrow_function", "function_expression"}
                        ):
                            qualified = f"{parent_class}.{name}" if parent_class else name
                            _add_chunk(child, qualified, name, "function")
                continue

            if ctype == "impl_item":
                impl_name = _extract_identifier(child, source_bytes)
                body = child.child_by_field_name("body")
                if body is not None:
                    _walk(body, parent_class=impl_name or parent_class)
                continue

            if ctype == "type_declaration":
                for sub in child.children:
                    if sub.type == "type_spec":
                        sym = _extract_identifier(sub, source_bytes)
                        if sym:
                            _add_chunk(sub, sym, sym, "type")
                continue

            if ctype in _CLASS_NODES:
                sym = _extract_identifier(child, source_bytes)
                if sym:
                    kind = "type" if "type" in ctype else "class"
                    _add_chunk(child, sym, sym, kind)
                    body = child.child_by_field_name("body")
                    if body is not None:
                        _walk(body, parent_class=sym)
                continue

            if ctype in _FUNCTION_NODES:
                sym = _extract_identifier(child, source_bytes)
                if sym:
                    qualified = f"{parent_class}.{sym}" if parent_class else sym
                    kind = "method" if parent_class else "function"
                    _add_chunk(child, qualified, sym, kind)
                continue

            if ctype in _CONTAINER_NODES:
                _walk(child, parent_class=parent_class)

    _walk(root)
    return chunks


def _extract_sql_chunks(
    *,
    locator: str,
    content: str,
    commit_sha: str,
) -> list[NormalizedCompanionChunk]:
    lines = content.splitlines()
    chunks: list[NormalizedCompanionChunk] = []
    start_line = 1
    buf: list[str] = []

    def _flush(end_line: int) -> None:
        text = "\n".join(buf).strip()
        if not text:
            return
        match = _SQL_STMT_RE.search(text)
        symbol = match.group(2).strip('"`') if match else None
        chunks.append(
            NormalizedCompanionChunk(
                source_type="github",
                locator=locator,
                title_or_symbol=symbol,
                chunk_type="sql_statement",
                start_pos=start_line,
                end_pos=max(start_line, end_line),
                content=text[:_MAX_CHUNK_CHARS],
                metadata={
                    "language": "sql",
                    "symbol_short": symbol,
                    "signature": text.splitlines()[0][:240],
                    "commit_sha": commit_sha,
                },
            )
        )

    for idx, line in enumerate(lines, start=1):
        if not buf and not line.strip():
            start_line = idx + 1
            continue
        buf.append(line)
        if line.rstrip().endswith(";"):
            _flush(idx)
            buf = []
            start_line = idx + 1

    if buf:
        _flush(len(lines))
    return chunks


def _extract_markdown_chunks(
    *,
    locator: str,
    content: str,
    commit_sha: str,
) -> list[NormalizedCompanionChunk]:
    lines = content.splitlines()
    chunks: list[NormalizedCompanionChunk] = []
    in_fence = False
    sec_title: str | None = Path(locator).stem
    sec_start = 1
    buf: list[str] = []

    def _flush(end_line: int) -> None:
        text = "\n".join(buf).strip()
        if not text:
            return
        chunks.append(
            NormalizedCompanionChunk(
                source_type="github",
                locator=locator,
                title_or_symbol=sec_title,
                chunk_type="doc_section",
                start_pos=sec_start,
                end_pos=max(sec_start, end_line),
                content=text[:_MAX_CHUNK_CHARS],
                metadata={"language": "markdown", "commit_sha": commit_sha},
            )
        )

    for idx, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence:
            h_match = _MD_HEADING_RE.match(line)
            if h_match:
                if buf:
                    _flush(idx - 1)
                sec_title = h_match.group(2).strip()[:120]
                sec_start = idx
                buf = [line]
                continue
        buf.append(line)

    if buf:
        _flush(len(lines))
    return chunks


def _dir_size_bytes(root: Path, *, exclude_git: bool = False) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        if exclude_git and ".git" in dirnames:
            dirnames.remove(".git")
        for fname in filenames:
            fp = Path(dirpath) / fname
            try:
                total += fp.stat().st_size
            except OSError:
                continue
    return total


def _git_output(repo_dir: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


class GitHubASTAdapter:
    """Clones a GitHub repo (treeless partial clone) and chunks AST declarations."""

    def __init__(self, settings: Settings, storage: S3ObjectStorage) -> None:
        self._settings = settings
        self._storage = storage

    def _clone_repo(self, source_url: str, clone_dir: Path) -> None:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        is_local = Path(source_url).exists()
        cmd = ["git", "clone"]
        if not is_local:
            cmd.extend(["--filter=blob:none", "--single-branch"])
        cmd.extend([source_url, str(clone_dir)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[-400:]
            raise CompanionIngestionError(f"git clone failed for '{source_url}': {err}")

    def extract(
        self,
        *,
        workspace_id: UUID,
        source_id: UUID,
        source_url: str,
        work_dir: Path,
    ) -> CompanionExtractionResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        clone_dir = work_dir / "repo"
        self._clone_repo(source_url, clone_dir)

        total_bytes = _dir_size_bytes(clone_dir, exclude_git=True)
        if total_bytes > self._settings.max_github_repo_bytes:
            raise CompanionLimitExceededError(
                f"Repository working tree ({total_bytes} bytes) exceeds the "
                f"{self._settings.max_github_repo_bytes}-byte limit."
            )

        head_sha = _git_output(clone_dir, "rev-parse", "HEAD")
        head_date = _git_output(clone_dir, "log", "-1", "--format=%cI")
        branch = _git_output(clone_dir, "rev-parse", "--abbrev-ref", "HEAD")

        chunks: list[NormalizedCompanionChunk] = []
        full_files: dict[str, str] = {}
        files_indexed = 0

        for dirpath, dirnames, filenames in os.walk(clone_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                ext = fp.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    if fp.stat().st_size > _MAX_FILE_BYTES:
                        continue
                    content = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if not content.strip():
                    continue

                rel_locator = fp.relative_to(clone_dir).as_posix()
                full_files[rel_locator] = content
                files_indexed += 1

                if self._settings.storage_configured:
                    key = f"workspaces/{workspace_id}/companions/{source_id}/files/{rel_locator}"
                    try:
                        self._storage.upload_file(
                            fp,
                            key,
                            content_type=_CONTENT_TYPES.get(ext, "text/plain; charset=utf-8"),
                        )
                    except Exception:
                        pass

                file_chunks: list[NormalizedCompanionChunk]
                if ext == ".sql":
                    file_chunks = _extract_sql_chunks(
                        locator=rel_locator,
                        content=content,
                        commit_sha=head_sha,
                    )
                elif ext == ".md":
                    file_chunks = _extract_markdown_chunks(
                        locator=rel_locator,
                        content=content,
                        commit_sha=head_sha,
                    )
                else:
                    file_chunks = _extract_ast_chunks(
                        locator=rel_locator,
                        content=content,
                        ext=ext,
                        commit_sha=head_sha,
                    )

                if not file_chunks:
                    line_count = max(1, len(content.splitlines()))
                    file_chunks = [
                        NormalizedCompanionChunk(
                            source_type="github",
                            locator=rel_locator,
                            title_or_symbol=Path(rel_locator).name,
                            chunk_type="module",
                            start_pos=1,
                            end_pos=line_count,
                            content=content[:_MAX_CHUNK_CHARS],
                            metadata={
                                "language": ext.lstrip("."),
                                "commit_sha": head_sha,
                            },
                        )
                    ]

                chunks.extend(file_chunks)

        return CompanionExtractionResult(
            source_type="github",
            chunks=chunks,
            source_metadata={
                "commit_sha": head_sha,
                "commit_date": head_date,
                "branch": branch,
                "files_indexed": files_indexed,
                "working_tree_bytes": total_bytes,
            },
            full_files=full_files,
            repo_dir=clone_dir,
        )
