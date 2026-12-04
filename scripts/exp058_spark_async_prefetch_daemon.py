#!/usr/bin/env python3
"""
EXP-058 Reference Prototype: Spark-2 Async Speculative Read-Only Tool Prefetcher
================================================================================
Standalone Python 3.10+ (stdlib-only) runnable prototype for Wave-8 EXP-058.

Architecture
------------
Designed to run on a helper machine (e.g., 2x DGX Spark) alongside a high-speed
decode rig (e.g., 2x RTX PRO 6000) serving coding-agent sessions:

  1. `RepoStateKey`:
       Computes a deterministic cryptographic snapshot key:
           (git_head_sha, dirty_files_sha256)
       Works natively inside any Git repository (resolving HEAD SHA from `.git`
       with `git rev-parse` fallback + SHA-256 over working-tree state) and
       falls back cleanly outside Git to a deterministic directory tree
       (path + size + mtime_ns + SHA-256 content) digest.

  2. `CommittedTokenStreamWatcher` (Wave-6 Red-Team Commit-Only Rule):
       Strictly ignores unverified speculative draft tokens (`committed=False`).
       ONLY inspects committed tokens (`committed=True`) to extract candidate
       read-only tool intents (`read_file`, `rg_search` / `search_text`,
       `list_dir`). Mutating or shell tools are rejected immediately.

  3. `AsyncSpeculativeToolCache`:
       Executes strictly whitelisted read-only lookups in a background
       `ThreadPoolExecutor` with strict repository-root path-traversal protection.
       Every cache entry is keyed by `(RepoStateKey.fingerprint(), normalized_call)`
       and verified against torn reads (state before == state after). Any file
       edit changes `RepoStateKey` and instantaneously invalidates stale entries
       with zero stale-state injections.

Usage:
  python scripts/exp058_spark_async_prefetch_daemon.py --self-test
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any


# ---------------------------------------------------------------------------
# Security & Whitelist Constants
# ---------------------------------------------------------------------------

ALLOWED_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "rg_search", "search_text", "list_dir"}
)
TOOL_ALIASES: dict[str, str] = {
    "search_text": "rg_search",
}
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".pytest_cache"}
)
MAX_HASH_FILE_BYTES: int = 8 * 1024 * 1024  # 8 MiB safety cap per hashed file
MAX_READ_FILE_BYTES: int = 512 * 1024  # 512 KiB read cap per prefetched file


class PrefetchSecurityError(Exception):
    """Base exception for read-only prefetcher security violations."""


class PathTraversalError(PrefetchSecurityError):
    """Raised when a requested path escapes the repository root."""


class DisallowedToolError(PrefetchSecurityError):
    """Raised when a non-whitelisted (potentially mutating) tool is requested."""


# ---------------------------------------------------------------------------
# 1. RepoStateKey: Deterministic Cryptographic State Fingerprint
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, max_bytes: int = MAX_HASH_FILE_BYTES) -> str:
    """Compute SHA-256 hex digest of a file's bytes (streaming, bounded)."""
    h = hashlib.sha256()
    remaining = max_bytes
    with path.open("rb") as fh:
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def _run_git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[bytes] | None:
    """Run a read-only git command inside `repo_root`, returning None if unavailable."""
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5.0,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None


def _resolve_git_dir(root: Path) -> Path | None:
    """Locate `.git` directory for `root` (supports standard dirs and gitdir files)."""
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.startswith("gitdir:"):
                raw_target = first_line[len("gitdir:") :].strip()
                target = (root / raw_target).resolve()
                if target.is_dir():
                    return target
        except (OSError, IndexError):
            return None
    return None


def _read_git_head_fast(root: Path, git_dir: Path) -> str:
    """
    Resolve Git HEAD commit SHA in pure Python (~0.1 ms, zero subprocess spawn),
    falling back to `git rev-parse HEAD` for exotic ref backends.
    """
    head_file = git_dir / "HEAD"
    if head_file.is_file():
        try:
            content = head_file.read_text(encoding="utf-8", errors="replace").strip()
            if content.startswith("ref:"):
                ref_name = content[4:].strip()
                ref_path = git_dir / ref_name
                if ref_path.is_file():
                    sha = ref_path.read_text(encoding="utf-8", errors="replace").strip()
                    if sha:
                        return sha
                packed_refs = git_dir / "packed-refs"
                if packed_refs.is_file():
                    for line in packed_refs.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        if not line or line.startswith(("#", "^")):
                            continue
                        parts = line.split(" ", 1)
                        if len(parts) == 2 and parts[1].strip() == ref_name:
                            return parts[0].strip()
                return "unborn-head"
            if re.fullmatch(r"[0-9a-fA-F]{40,64}", content):
                return content.lower()
        except OSError:
            pass

    proc = _run_git(root, ["rev-parse", "HEAD"])
    if proc is not None and proc.returncode == 0:
        return proc.stdout.decode("utf-8", errors="replace").strip()
    return "unborn-head"


def _hash_working_tree(root: Path, git_dir: Path | None) -> str:
    """
    Compute deterministic SHA-256 over the repository working tree (relative path,
    size, mtime_ns, and bounded file content SHA-256), plus `.git/index` metadata
    when inside Git so staged/unstaged/untracked edits all invalidate immediately.
    """
    hasher = hashlib.sha256()
    hasher.update(b"git-tree-v1\n" if git_dir is not None else b"nongit-tree-v1\n")

    if git_dir is not None:
        index_path = git_dir / "index"
        if index_path.is_file():
            try:
                st = index_path.stat()
                hasher.update(f"IDX:{st.st_size}:{st.st_mtime_ns}\n".encode("ascii"))
            except OSError:
                pass

    rel_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
        base = Path(dirpath)
        for fname in sorted(filenames):
            rel_files.append((base / fname).relative_to(root))

    rel_files.sort(key=lambda p: p.as_posix())
    for rel in rel_files:
        full_path = root / rel
        hasher.update(rel.as_posix().encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\x00")
        try:
            st = full_path.lstat()
            if full_path.is_symlink():
                target = os.readlink(full_path)
                hasher.update(f"L:{target}".encode("utf-8", errors="surrogateescape"))
            elif full_path.is_file():
                digest = _sha256_file(full_path)
                hasher.update(
                    f"F:{st.st_size}:{st.st_mtime_ns}:{digest}".encode("ascii")
                )
            else:
                hasher.update(b"OTHER")
        except OSError:
            hasher.update(b"UNREADABLE")
        hasher.update(b"\n")

    return hasher.hexdigest()


@dataclass(frozen=True)
class RepoStateKey:
    """
    Deterministic cryptographic state key for repository-wide cache invalidation.

    Attributes:
        git_head_sha: Current Git HEAD commit SHA, `"unborn-head"` for an empty
            Git repo, or `"non-git-tree"` when outside a Git working tree.
        dirty_files_sha256: SHA-256 digest covering repository file contents and
            working-tree state (Git index + tree in Git mode; tree mtime/size/
            content SHA-256 in non-Git fallback mode).
        is_git_repo: True if computed from a Git working tree.
    """

    git_head_sha: str
    dirty_files_sha256: str
    is_git_repo: bool

    def fingerprint(self) -> str:
        return f"{self.git_head_sha}:{self.dirty_files_sha256}"

    @classmethod
    def from_repo(cls, repo_root: Path | str) -> "RepoStateKey":
        root = Path(repo_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Repository root does not exist: {root}")

        git_dir = _resolve_git_dir(root)
        if git_dir is not None:
            head_sha = _read_git_head_fast(root, git_dir)
            dirty_digest = _hash_working_tree(root, git_dir=git_dir)
            return cls(
                git_head_sha=head_sha,
                dirty_files_sha256=dirty_digest,
                is_git_repo=True,
            )

        dirty_digest = _hash_working_tree(root, git_dir=None)
        return cls(
            git_head_sha="non-git-tree",
            dirty_files_sha256=dirty_digest,
            is_git_repo=False,
        )


# ---------------------------------------------------------------------------
# 2. CommittedTokenStreamWatcher (Wave-6 Commit-Only Rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamToken:
    """Single streamed token emitted by the main GPU decode loop."""

    text: str
    committed: bool
    turn_id: int = 0
    seq_id: int = 0


@dataclass(frozen=True)
class ToolIntent:
    """Candidate read-only tool invocation extracted from committed tokens."""

    tool: str
    args: dict[str, Any]
    raw_json: str
    turn_id: int


def normalize_tool_name(name: str) -> str:
    """Normalize tool aliases (e.g., `search_text` -> `rg_search`)."""
    cleaned = name.strip().lower()
    return TOOL_ALIASES.get(cleaned, cleaned)


class CommittedTokenStreamWatcher:
    """
    Watches a mixed token stream of committed (`committed=True`) and unverified
    speculative draft (`committed=False`) tokens.

    Enforces the Wave-6 red-team commit-only rule:
      - Unverified draft tokens are NEVER appended to the parser buffer and NEVER
        trigger any speculative filesystem or prefetch side effects.
      - Only strictly whitelisted read-only tools (`read_file`, `rg_search` /
        `search_text`, `list_dir`) are emitted once their JSON payload closes in
        the committed token stream.
    """

    def __init__(self) -> None:
        self._committed_buf: str = ""
        self._scan_pos: int = 0
        self.tokens_seen: int = 0
        self.committed_tokens: int = 0
        self.draft_tokens_ignored: int = 0
        self.intents_emitted: int = 0
        self.disallowed_intents_blocked: int = 0

    def reset_turn_buffer(self) -> None:
        """Clear accumulated committed text between independent turns."""
        self._committed_buf = ""
        self._scan_pos = 0

    def feed(self, token: StreamToken) -> list[ToolIntent]:
        """Process one streamed token; return any newly completed read-only intents."""
        self.tokens_seen += 1
        if not token.committed:
            self.draft_tokens_ignored += 1
            return []

        self.committed_tokens += 1
        self._committed_buf += token.text
        return self._extract_new_intents(turn_id=token.turn_id)

    def _extract_new_intents(self, turn_id: int) -> list[ToolIntent]:
        intents: list[ToolIntent] = []
        buf = self._committed_buf
        n = len(buf)
        i = self._scan_pos

        while i < n:
            brace_start = buf.find("{", i)
            if brace_start == -1:
                self._scan_pos = n
                break

            brace_end = self._find_matching_brace(buf, brace_start)
            if brace_end == -1:
                # Incomplete JSON object still streaming in; wait for more committed tokens
                self._scan_pos = brace_start
                break

            candidate_str = buf[brace_start : brace_end + 1]
            i = brace_end + 1
            self._scan_pos = i

            intent = self._parse_candidate_json(candidate_str, turn_id=turn_id)
            if intent is not None:
                intents.append(intent)

        return intents

    @staticmethod
    def _find_matching_brace(text: str, start: int) -> int:
        """Find closing `}` matching `text[start] == '{'`, respecting JSON strings."""
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return idx
        return -1

    def _parse_candidate_json(self, raw_json: str, turn_id: int) -> ToolIntent | None:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None

        raw_tool = payload.get("tool") or payload.get("name")
        if not isinstance(raw_tool, str) or not raw_tool.strip():
            return None

        tool_norm = normalize_tool_name(raw_tool)
        if raw_tool.strip().lower() not in ALLOWED_READ_ONLY_TOOLS:
            self.disallowed_intents_blocked += 1
            return None

        if isinstance(payload.get("arguments"), dict):
            args = dict(payload["arguments"])
        elif isinstance(payload.get("args"), dict):
            args = dict(payload["args"])
        else:
            args = {
                k: v
                for k, v in payload.items()
                if k not in ("tool", "name", "arguments", "args")
            }

        self.intents_emitted += 1
        return ToolIntent(tool=tool_norm, args=args, raw_json=raw_json, turn_id=turn_id)


# ---------------------------------------------------------------------------
# 3. Safe Read-Only Path Resolution & Canonicalization
# ---------------------------------------------------------------------------


def resolve_safe_path(repo_root: Path, requested_path: str) -> Path:
    """
    Resolve `requested_path` strictly inside `repo_root`.

    Blocks:
      - Null bytes
      - Absolute paths (POSIX `/...`, Windows `C:\\...`, UNC `\\\\...`)
      - Parent traversal (`..`) escaping `repo_root`
      - Symlinks resolving outside `repo_root`
    """
    if not isinstance(requested_path, str):
        raise PathTraversalError("Path must be a string.")
    if "\x00" in requested_path:
        raise PathTraversalError("Null byte in path is forbidden.")

    cleaned = requested_path.strip()
    if not cleaned:
        raise PathTraversalError("Empty path is forbidden.")

    # Reject Windows drive letters, UNC paths, and POSIX root paths explicitly
    if cleaned.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", cleaned):
        raise PathTraversalError(f"Absolute path outside repo root rejected: {requested_path!r}")

    normalized_rel = cleaned.replace("\\", "/")
    root_resolved = repo_root.resolve()
    candidate = (root_resolved / normalized_rel).resolve(strict=False)

    try:
        is_inside = candidate.is_relative_to(root_resolved)
    except ValueError:
        is_inside = False

    if not is_inside:
        raise PathTraversalError(
            f"Path traversal outside repository root rejected: {requested_path!r}"
        )

    return candidate


def canonicalize_call(tool: str, args: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    """
    Validate whitelist membership and produce a canonical `(tool, args, call_key)`
    so logically identical calls hit the exact same cache slot.
    """
    raw_lower = tool.strip().lower()
    if raw_lower not in ALLOWED_READ_ONLY_TOOLS:
        raise DisallowedToolError(f"Tool {tool!r} is not in the read-only whitelist.")

    tool_norm = normalize_tool_name(raw_lower)
    canon_args: dict[str, Any] = {}

    if tool_norm == "read_file":
        path_val = str(args.get("path", "")).strip().replace("\\", "/")
        start_line = max(1, int(args.get("start_line", 1)))
        end_line_raw = args.get("end_line")
        end_line = int(end_line_raw) if end_line_raw is not None else None
        canon_args = {
            "path": path_val,
            "start_line": start_line,
            "end_line": end_line,
        }
    elif tool_norm == "rg_search":
        pattern = str(args.get("pattern", ""))
        path_val = str(args.get("path", ".")).strip().replace("\\", "/") or "."
        max_matches = max(1, int(args.get("max_matches", 50)))
        canon_args = {
            "pattern": pattern,
            "path": path_val,
            "max_matches": max_matches,
        }
    elif tool_norm == "list_dir":
        path_val = str(args.get("path", ".")).strip().replace("\\", "/") or "."
        canon_args = {"path": path_val}

    call_key = json.dumps(
        {"tool": tool_norm, "args": canon_args}, sort_keys=True, separators=(",", ":")
    )
    return tool_norm, canon_args, call_key


# ---------------------------------------------------------------------------
# 4. AsyncSpeculativeToolCache: Read-Only Worker Pool + State-Keyed Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheEntry:
    state_key: RepoStateKey
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    computed_at: float
    exec_ms: float


@dataclass(frozen=True)
class LookupOutcome:
    result: dict[str, Any]
    cache_hit: bool
    stale_bypassed: bool
    state_key: RepoStateKey
    latency_ms: float


@dataclass
class PrefetchMetrics:
    prefetches_submitted: int = 0
    prefetches_deduped: int = 0
    prefetches_completed: int = 0
    prefetches_discarded_torn_state: int = 0
    lookups_total: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    stale_entries_bypassed: int = 0
    stale_hits: int = 0
    path_traversal_blocked: int = 0
    disallowed_tools_blocked: int = 0
    saved_ms_est: float = 0.0

    @property
    def hit_rate(self) -> float:
        return (self.cache_hits / self.lookups_total) if self.lookups_total else 0.0


class AsyncSpeculativeToolCache:
    """
    Asynchronous read-only speculative tool prefetcher backed by a cryptographic
    `RepoStateKey` cache.

    Every entry is stored under `(state_key.fingerprint(), canonical_call_key)`.
    Any file edit changes `RepoStateKey`, guaranteeing 0 stale-state injections.
    """

    def __init__(
        self,
        repo_root: Path | str,
        max_workers: int = 4,
        simulated_io_delay_ms: float = 0.0,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.simulated_io_delay_ms = max(0.0, float(simulated_io_delay_ms))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="spark-prefetch"
        )
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], CacheEntry] = {}
        self._inflight: dict[str, Future[CacheEntry | None]] = {}
        self._latest_state_by_call: dict[str, str] = {}
        self.metrics = PrefetchMetrics()

    def __enter__(self) -> "AsyncSpeculativeToolCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown(wait=True)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    # -- Strictly Whitelisted Read-Only Tool Implementations -----------------

    def _exec_read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None
    ) -> dict[str, Any]:
        safe_path = resolve_safe_path(self.repo_root, path)
        if not safe_path.is_file():
            return {"ok": False, "error": f"File not found: {path}"}

        raw_bytes = safe_path.read_bytes()[:MAX_READ_FILE_BYTES]
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        s_idx = max(0, start_line - 1)
        e_idx = len(lines) if end_line is None else min(len(lines), end_line)
        snippet = "\n".join(lines[s_idx:e_idx])
        return {
            "ok": True,
            "path": safe_path.relative_to(self.repo_root).as_posix(),
            "start_line": s_idx + 1,
            "end_line": e_idx,
            "total_lines": len(lines),
            "content": snippet,
            "content_sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
        }

    def _exec_rg_search(
        self, pattern: str, path: str = ".", max_matches: int = 50
    ) -> dict[str, Any]:
        safe_target = resolve_safe_path(self.repo_root, path)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return {"ok": False, "error": f"Invalid regex: {exc}"}

        files_to_scan: list[Path] = []
        if safe_target.is_file():
            files_to_scan.append(safe_target)
        elif safe_target.is_dir():
            for dirpath, dirnames, filenames in os.walk(safe_target):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
                base = Path(dirpath)
                for fname in sorted(filenames):
                    files_to_scan.append(base / fname)
        else:
            return {"ok": False, "error": f"Path not found: {path}"}

        matches: list[dict[str, Any]] = []
        for fpath in files_to_scan:
            if len(matches) >= max_matches:
                break
            try:
                raw = fpath.read_bytes()[:MAX_READ_FILE_BYTES]
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue  # skip binary files
            rel = fpath.relative_to(self.repo_root).as_posix()
            for lineno, line in enumerate(
                raw.decode("utf-8", errors="replace").splitlines(), start=1
            ):
                if regex.search(line):
                    matches.append({"file": rel, "line": lineno, "text": line.strip()})
                    if len(matches) >= max_matches:
                        break

        return {"ok": True, "pattern": pattern, "match_count": len(matches), "matches": matches}

    def _exec_list_dir(self, path: str = ".") -> dict[str, Any]:
        safe_dir = resolve_safe_path(self.repo_root, path)
        if not safe_dir.is_dir():
            return {"ok": False, "error": f"Directory not found: {path}"}
        entries = []
        for child in sorted(safe_dir.iterdir(), key=lambda p: p.name):
            if child.name in SKIP_DIR_NAMES:
                continue
            entries.append(
                {
                    "name": child.name,
                    "type": "dir" if child.is_dir() else "file",
                }
            )
        return {
            "ok": True,
            "path": safe_dir.relative_to(self.repo_root).as_posix(),
            "entries": entries,
        }

    def _execute_tool(
        self, tool_norm: str, canon_args: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        if self.simulated_io_delay_ms > 0.0:
            time.sleep(self.simulated_io_delay_ms / 1000.0)

        if tool_norm == "read_file":
            res = self._exec_read_file(
                path=canon_args["path"],
                start_line=canon_args["start_line"],
                end_line=canon_args["end_line"],
            )
        elif tool_norm == "rg_search":
            res = self._exec_rg_search(
                pattern=canon_args["pattern"],
                path=canon_args["path"],
                max_matches=canon_args["max_matches"],
            )
        elif tool_norm == "list_dir":
            res = self._exec_list_dir(path=canon_args["path"])
        else:
            raise DisallowedToolError(f"Unsupported read-only tool: {tool_norm}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, elapsed_ms

    # -- Speculative Prefetch & Verified Lookup ------------------------------

    def prefetch(self, intent: ToolIntent) -> Future[CacheEntry | None] | None:
        """
        Non-blocking enqueue of an asynchronous read-only prefetch for a
        committed `ToolIntent`. Returns None if blocked by security policy.
        """
        try:
            tool_norm, canon_args, call_key = canonicalize_call(intent.tool, intent.args)
            resolve_safe_path(self.repo_root, canon_args.get("path", "."))
        except PathTraversalError:
            with self._lock:
                self.metrics.path_traversal_blocked += 1
            return None
        except DisallowedToolError:
            with self._lock:
                self.metrics.disallowed_tools_blocked += 1
            return None

        with self._lock:
            existing = self._inflight.get(call_key)
            if existing is not None and not existing.done():
                self.metrics.prefetches_deduped += 1
                return existing
            self.metrics.prefetches_submitted += 1
            fut = self._executor.submit(
                self._prefetch_worker, tool_norm, canon_args, call_key
            )
            self._inflight[call_key] = fut
            return fut

    def _prefetch_worker(
        self,
        tool_norm: str,
        canon_args: dict[str, Any],
        call_key: str,
    ) -> CacheEntry | None:
        try:
            state_before = RepoStateKey.from_repo(self.repo_root)
            cache_key = (state_before.fingerprint(), call_key)
            with self._lock:
                if cache_key in self._cache:
                    self.metrics.prefetches_deduped += 1
                    return self._cache[cache_key]

            result, exec_ms = self._execute_tool(tool_norm, canon_args)
            state_after = RepoStateKey.from_repo(self.repo_root)
            if state_after != state_before:
                # Repository mutated mid-prefetch; discard to prevent torn reads.
                with self._lock:
                    self.metrics.prefetches_discarded_torn_state += 1
                return None

            entry = CacheEntry(
                state_key=state_before,
                tool=tool_norm,
                args=canon_args,
                result=result,
                computed_at=time.perf_counter(),
                exec_ms=exec_ms,
            )
            with self._lock:
                self._cache[cache_key] = entry
                self._latest_state_by_call[call_key] = state_before.fingerprint()
                self.metrics.prefetches_completed += 1
            return entry
        except PathTraversalError:
            with self._lock:
                self.metrics.path_traversal_blocked += 1
            return None
        finally:
            with self._lock:
                cur = self._inflight.get(call_key)
                if cur is not None and cur.done():
                    self._inflight.pop(call_key, None)

    def lookup(
        self,
        tool: str,
        args: dict[str, Any],
        wait_timeout_s: float = 5.0,
    ) -> LookupOutcome:
        """
        Execute or retrieve a read-only tool call against the LIVE `RepoStateKey`.

        Raises:
            PathTraversalError: If `args["path"]` escapes `repo_root`.
            DisallowedToolError: If `tool` is not strictly read-only.
        """
        t0 = time.perf_counter()
        try:
            tool_norm, canon_args, call_key = canonicalize_call(tool, args)
        except DisallowedToolError:
            with self._lock:
                self.metrics.disallowed_tools_blocked += 1
            raise

        try:
            resolve_safe_path(self.repo_root, canon_args.get("path", "."))
        except PathTraversalError:
            with self._lock:
                self.metrics.path_traversal_blocked += 1
            raise

        current_state = RepoStateKey.from_repo(self.repo_root)
        current_fp = current_state.fingerprint()
        cache_key = (current_fp, call_key)

        stale_bypassed = False
        inflight_fut: Future[CacheEntry | None] | None = None

        with self._lock:
            self.metrics.lookups_total += 1
            cached = self._cache.get(cache_key)
            if cached is not None:
                if cached.state_key != current_state:
                    self.metrics.stale_hits += 1
                self.metrics.cache_hits += 1
                self.metrics.saved_ms_est += cached.exec_ms
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return LookupOutcome(
                    result=cached.result,
                    cache_hit=True,
                    stale_bypassed=False,
                    state_key=current_state,
                    latency_ms=latency_ms,
                )

            inflight_fut = self._inflight.get(call_key)
            prev_fp = self._latest_state_by_call.get(call_key)
            if prev_fp is not None and prev_fp != current_fp:
                stale_bypassed = True
                self.metrics.stale_entries_bypassed += 1

        if inflight_fut is not None:
            entry = inflight_fut.result(timeout=wait_timeout_s)
            if entry is not None and entry.state_key == current_state:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self.metrics.cache_hits += 1
                    self.metrics.saved_ms_est += max(0.0, entry.exec_ms - latency_ms)
                return LookupOutcome(
                    result=entry.result,
                    cache_hit=True,
                    stale_bypassed=False,
                    state_key=current_state,
                    latency_ms=latency_ms,
                )

        # Cache miss (or stale entry bypassed): execute synchronously on live state
        result, exec_ms = self._execute_tool(tool_norm, canon_args)
        live_entry = CacheEntry(
            state_key=current_state,
            tool=tool_norm,
            args=canon_args,
            result=result,
            computed_at=time.perf_counter(),
            exec_ms=exec_ms,
        )
        with self._lock:
            self.metrics.cache_misses += 1
            self._cache[cache_key] = live_entry
            self._latest_state_by_call[call_key] = current_fp

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LookupOutcome(
            result=result,
            cache_hit=False,
            stale_bypassed=stale_bypassed,
            state_key=current_state,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# 5. Self-Test Suite (10-Turn Coding Session + Stale Invalidation + Security)
# ---------------------------------------------------------------------------


def _build_mock_repo(root: Path, init_git: bool = True) -> bool:
    """Create a realistic multi-file Python repository inside `root`."""
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    (root / "README.md").write_text(
        "# Mock Sparse-MoE Engine\n\nLocal prototype repo for EXP-058 self-test.\n",
        encoding="utf-8",
    )
    (root / "src" / "router.py").write_text(
        "TOP_K = 8\n"
        "NUM_EXPERTS = 384\n\n"
        "def select_experts(logits: list[float], top_k: int = TOP_K) -> list[int]:\n"
        "    # Version 1: baseline top-k selection\n"
        "    ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)\n"
        "    return ranked[:top_k]\n",
        encoding="utf-8",
    )
    (root / "src" / "kv_cache.py").write_text(
        "class PagedKVCache:\n"
        "    def __init__(self, page_size: int = 16) -> None:\n"
        "        self.page_size = page_size\n"
        "        self.pages: dict[int, list[float]] = {}\n\n"
        "    def allocate(self, page_id: int) -> None:\n"
        "        self.pages[page_id] = []\n",
        encoding="utf-8",
    )
    (root / "src" / "tokenizer.py").write_text(
        "def encode_utf8(text: str) -> list[int]:\n"
        "    return list(text.encode('utf-8'))\n\n"
        "def decode_utf8(tokens: list[int]) -> str:\n"
        "    return bytes(tokens).decode('utf-8', errors='replace')\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_router.py").write_text(
        "from src.router import select_experts, TOP_K\n\n"
        "def test_top_k_count() -> None:\n"
        "    assert len(select_experts([0.1] * 16)) == TOP_K\n",
        encoding="utf-8",
    )

    if not init_git:
        return False

    init_proc = _run_git(root, ["init", "-q"])
    if init_proc is None or init_proc.returncode != 0:
        return False
    _run_git(root, ["config", "user.email", "selftest@example.invalid"])
    _run_git(root, ["config", "user.name", "EXP058 SelfTest"])
    _run_git(root, ["add", "."])
    commit_proc = _run_git(root, ["commit", "-q", "-m", "initial mock repo"])
    return commit_proc is not None and commit_proc.returncode == 0


def _chunk_text(text: str, chunk_size: int = 9) -> list[str]:
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def run_self_test() -> int:
    """
    Execute the complete EXP-058 self-test suite:
      1. Realistic 10-turn coding session with mixed committed + uncommitted draft tokens.
      2. Mid-session file edit proving 100% stale-cache invalidation (0 stale hits).
      3. Non-Git fallback RepoStateKey verification (including 1-byte same-length edit).
      4. Path-traversal & mutating-tool security rejection tests.
      5. Apples-to-apples async overlap vs sequential wall-clock timing & 1.85x model.
    """
    # Calibrated mock timings matching EXP-058 tool/decode ratio: (41 + 35) / 41 = 1.85x
    sim_io_ms = 35.0
    sim_post_intent_decode_ms = 41.0

    session_turns: list[dict[str, Any]] = [
        {
            "turn": 1,
            "tool": "list_dir",
            "args": {"path": "."},
            "decoy_draft": '{"tool": "read_file", "path": "src/nonexistent_draft_only.py"}',
        },
        {
            "turn": 2,
            "tool": "read_file",
            "args": {"path": "src/router.py", "start_line": 1, "end_line": 10},
            "decoy_draft": '{"tool": "run_command", "cmd": "rm -rf /tmp/fake"}',
        },
        {
            "turn": 3,
            "tool": "rg_search",
            "args": {"pattern": "select_experts", "path": "."},
            "decoy_draft": '{"tool": "write_file", "path": "src/router.py", "content": "bad"}',
        },
        {
            "turn": 4,
            "tool": "read_file",
            "args": {"path": "src/kv_cache.py", "start_line": 1, "end_line": 20},
            "decoy_draft": '{"tool": "read_file", "path": "../outside_draft.txt"}',
        },
        {
            "turn": 5,
            "tool": "read_file",
            "args": {"path": "tests/test_router.py", "start_line": 1, "end_line": 10},
            "decoy_draft": '{"tool": "edit_file", "path": "tests/test_router.py"}',
        },
        # Mid-session edit occurs immediately before Turn 6:
        # Turn 6 re-reads src/router.py — MUST bypass stale Turn-2 cache entry!
        {
            "turn": 6,
            "tool": "read_file",
            "args": {"path": "src/router.py", "start_line": 1, "end_line": 10},
            "edit_before_turn": True,
            "decoy_draft": '{"tool": "delete_file", "path": "README.md"}',
        },
        {
            "turn": 7,
            "tool": "rg_search",
            "args": {"pattern": "Version 2", "path": "src"},
            "decoy_draft": '{"tool": "read_file", "path": "src/draft_hallucination.py"}',
        },
        {
            "turn": 8,
            "tool": "read_file",
            "args": {"path": "src/tokenizer.py", "start_line": 1, "end_line": 15},
            "decoy_draft": '{"tool": "shell", "cmd": "echo draft"}',
        },
        {
            "turn": 9,
            "tool": "list_dir",
            "args": {"path": "src"},
            "decoy_draft": '{"tool": "read_file", "path": "../../etc/passwd"}',
        },
        {
            "turn": 10,
            "tool": "read_file",
            "args": {"path": "README.md", "start_line": 1, "end_line": 10},
            "decoy_draft": '{"tool": "write_file", "path": "README.md"}',
        },
    ]

    with tempfile.TemporaryDirectory(prefix="exp058_git_") as tmp_dir:
        repo_root = Path(tmp_dir)
        git_initialized = _build_mock_repo(repo_root, init_git=True)
        initial_state = RepoStateKey.from_repo(repo_root)
        assert initial_state.is_git_repo == git_initialized

        watcher = CommittedTokenStreamWatcher()
        turn_logs: list[dict[str, Any]] = []
        async_turn_elapsed_ms = 0.0

        with AsyncSpeculativeToolCache(
            repo_root, max_workers=4, simulated_io_delay_ms=sim_io_ms
        ) as cache:
            seq_id = 0
            for spec in session_turns:
                turn_id = spec["turn"]
                watcher.reset_turn_buffer()

                if spec.get("edit_before_turn"):
                    # Verify stale-cache invalidation on mid-session edit (excluded from steady-state timer)
                    state_before_edit = RepoStateKey.from_repo(repo_root)
                    router_file = repo_root / "src" / "router.py"
                    updated_text = router_file.read_text(encoding="utf-8").replace(
                        "Version 1: baseline top-k selection",
                        "Version 2: causal suffix-ROI trimmed selection",
                    )
                    router_file.write_text(updated_text, encoding="utf-8")
                    state_after_edit = RepoStateKey.from_repo(repo_root)
                    assert state_after_edit != state_before_edit, (
                        "RepoStateKey MUST change immediately after file edit!"
                    )

                    # Probe lookup BEFORE new Turn-6 prefetch: MUST bypass Turn-2 stale entry!
                    probe_outcome = cache.lookup(spec["tool"], spec["args"])
                    assert not probe_outcome.cache_hit, "Stale cache entry must NOT hit!"
                    assert probe_outcome.stale_bypassed, "Stale cache bypass must be recorded!"
                    assert "Version 2" in probe_outcome.result["content"], (
                        "Lookup after edit must return fresh Version 2 content!"
                    )

                # --- Timed 10-turn async overlap step ---
                t_turn = time.perf_counter()

                # 1. Stream unverified speculative draft tokens (committed=False)
                for piece in _chunk_text(spec["decoy_draft"], chunk_size=7):
                    seq_id += 1
                    emitted = watcher.feed(
                        StreamToken(text=piece, committed=False, turn_id=turn_id, seq_id=seq_id)
                    )
                    assert emitted == [], "Uncommitted draft tokens must NEVER emit intents!"

                # 2. Stream a committed mutating tool call in Turn 5 to test whitelist block
                if turn_id == 5:
                    blocked_payload = '{"tool": "edit_file", "path": "src/router.py"}'
                    for piece in _chunk_text(blocked_payload, chunk_size=10):
                        seq_id += 1
                        emitted = watcher.feed(
                            StreamToken(text=piece, committed=True, turn_id=turn_id, seq_id=seq_id)
                        )
                        assert emitted == [], "Mutating tools must NEVER pass read-only whitelist!"

                # 3. Stream committed read-only tool call JSON token-by-token
                call_json = json.dumps({"tool": spec["tool"], "arguments": spec["args"]})
                emitted_intents: list[ToolIntent] = []
                for piece in _chunk_text(call_json, chunk_size=8):
                    seq_id += 1
                    emitted_intents.extend(
                        watcher.feed(
                            StreamToken(text=piece, committed=True, turn_id=turn_id, seq_id=seq_id)
                        )
                    )

                assert len(emitted_intents) == 1, f"Turn {turn_id}: expected 1 intent, got {emitted_intents}"

                # 4. Trigger non-blocking Spark async prefetch as soon as intent is committed
                cache.prefetch(emitted_intents[0])

                # 5. Simulate main GPU finishing trailing tokens concurrently with Spark prefetch
                time.sleep(sim_post_intent_decode_ms / 1000.0)

                # 6. Runtime executes tool call -> hits cryptographic state cache!
                outcome = cache.lookup(spec["tool"], spec["args"])
                async_turn_elapsed_ms += (time.perf_counter() - t_turn) * 1000.0

                assert outcome.result.get("ok") is True, f"Turn {turn_id} failed: {outcome.result}"
                if turn_id == 6:
                    assert "Version 2" in outcome.result["content"]

                turn_logs.append(
                    {
                        "turn": turn_id,
                        "tool": spec["tool"],
                        "hit": outcome.cache_hit,
                        "latency_ms": outcome.latency_ms,
                    }
                )

            # --- Path-Traversal & Security Rejection Suite ---
            traversal_payloads = [
                "../secret.txt",
                "../../etc/passwd",
                "src/../../escape.py",
                "/etc/passwd",
                "C:\\Windows\\System32\\drivers\\etc\\hosts",
                "src\\..\\..\\escape.txt",
                "src/router.py\x00.txt",
            ]
            traversal_rejected = 0
            for bad_path in traversal_payloads:
                try:
                    cache.lookup("read_file", {"path": bad_path})
                except PathTraversalError:
                    traversal_rejected += 1
                else:
                    raise AssertionError(f"Path traversal was NOT blocked: {bad_path!r}")

            bad_intent = ToolIntent(
                tool="read_file",
                args={"path": "../../outside.txt"},
                raw_json='{"tool":"read_file","path":"../../outside.txt"}',
                turn_id=99,
            )
            assert cache.prefetch(bad_intent) is None

            try:
                cache.lookup("write_file", {"path": "README.md", "content": "pwn"})
            except DisallowedToolError:
                pass
            else:
                raise AssertionError("Mutating tool write_file was NOT blocked!")

            async_metrics = cache.metrics

        # --- Measure Apples-to-Apples Sequential Baseline (No Prefetch Overlap) ---
        seq_turn_elapsed_ms = 0.0
        with AsyncSpeculativeToolCache(
            repo_root, max_workers=1, simulated_io_delay_ms=sim_io_ms
        ) as seq_cache:
            for spec in session_turns:
                t_seq = time.perf_counter()
                time.sleep(sim_post_intent_decode_ms / 1000.0)
                seq_cache._cache.clear()
                res = seq_cache.lookup(spec["tool"], spec["args"])
                seq_turn_elapsed_ms += (time.perf_counter() - t_seq) * 1000.0
                assert res.result.get("ok") is True

    # --- Non-Git Directory Fallback Verification (1-Byte Same-Length Edit) ---
    with tempfile.TemporaryDirectory(prefix="exp058_nongit_") as tmp_nongit:
        ng_root = Path(tmp_nongit)
        _build_mock_repo(ng_root, init_git=False)
        k1 = RepoStateKey.from_repo(ng_root)
        assert not k1.is_git_repo and k1.git_head_sha == "non-git-tree"
        f = ng_root / "src" / "router.py"
        orig = f.read_text(encoding="utf-8")
        f.write_text(orig.replace("TOP_K = 8", "TOP_K = 9"), encoding="utf-8")
        k2 = RepoStateKey.from_repo(ng_root)
        assert k2 != k1, "Non-Git RepoStateKey MUST detect 1-byte same-length edit!"

    # --- Assertions on Key Invariants ---
    assert async_metrics.stale_hits == 0, f"Expected 0 stale hits, got {async_metrics.stale_hits}"
    assert async_metrics.stale_entries_bypassed >= 1, "Expected >=1 stale cache bypass on edit!"
    assert watcher.draft_tokens_ignored > 0, "Expected uncommitted draft tokens to be ignored!"
    assert watcher.disallowed_intents_blocked >= 1, "Expected mutating tool intent to be blocked!"
    assert traversal_rejected == len(traversal_payloads)
    assert sum(1 for t in turn_logs if t["hit"]) == 10, "Expected 10/10 steady-state turn cache hits!"

    measured_speedup = seq_turn_elapsed_ms / max(async_turn_elapsed_ms, 1e-6)
    analytical_model_speedup = (sim_post_intent_decode_ms + sim_io_ms) / sim_post_intent_decode_ms

    # --- Crisp Markdown Summary ---
    print("# EXP-058 Spark-2 Async Speculative Read-Only Tool Prefetcher — Self-Test\n")
    print("## Security & Commit-Only Invariants\n")
    print("| Check | Measured | Requirement | Status |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Git State Tracking Mode | `{'git' if git_initialized else 'non-git'}` | Deterministic SHA-256 | PASS |")
    print(f"| Non-Git 1-Byte Fallback Invalidation | `changed` | Must invalidate | PASS |")
    print(f"| Uncommitted Draft Tokens Ignored | `{watcher.draft_tokens_ignored}` | 100% ignored | PASS |")
    print(f"| Disallowed Mutating Tools Blocked | `{watcher.disallowed_intents_blocked + async_metrics.disallowed_tools_blocked}` | 0 executed | PASS |")
    print(f"| Path-Traversal Attacks Blocked | `{traversal_rejected}/{len(traversal_payloads)}` (`+{async_metrics.path_traversal_blocked - traversal_rejected}` async) | 100% blocked | PASS |")
    print(f"| Stale Cache Entries Bypassed (Post-Edit) | `{async_metrics.stale_entries_bypassed}` | `>= 1` | PASS |")
    print(f"| Stale-State Injections (`stale_hits`) | `{async_metrics.stale_hits}` | `0` | PASS |")
    print()

    print("## 10-Turn Coding Session Performance\n")
    print("| Metric | Value |")
    print("| :--- | :--- |")
    print(f"| Total Turns Simulated | `10` (+ 1 post-edit invalidation probe) |")
    print(f"| Committed / Draft Tokens Seen | `{watcher.committed_tokens}` committed / `{watcher.draft_tokens_ignored}` draft |")
    print(f"| Steady-State Turn Cache Hit Rate | `{sum(1 for t in turn_logs if t['hit'])}/10` (`{sum(1 for t in turn_logs if t['hit']) * 10:.0f}%`) |")
    print(f"| Total Lookups Hit Rate (incl. edit probe) | `{async_metrics.hit_rate * 100:.1f}%` (`{async_metrics.cache_hits}/{async_metrics.lookups_total}`) |")
    print(f"| Sequential Baseline Wall-Clock (`{sim_io_ms:.0f} ms` tool I/O) | `{seq_turn_elapsed_ms:.1f} ms` |")
    print(f"| Async Spark Prefetch Wall-Clock | `{async_turn_elapsed_ms:.1f} ms` |")
    print(f"| Measured Mock Overlap Speedup | `{measured_speedup:.2f}x` |")
    print(f"| EXP-058 Analytical Target Model | `{analytical_model_speedup:.2f}x` (`1.85x` nominal overlap) |")
    print()
    print("ALL TESTS PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="EXP-058: Spark-2 Async Speculative Read-Only Tool Prefetcher"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the 10-turn mock repo self-test, invalidation proof, and security suite.",
    )
    parser.add_argument(
        "--fingerprint",
        type=str,
        default=None,
        help="Compute and print the deterministic RepoStateKey for a local repository path.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.fingerprint is not None:
        key = RepoStateKey.from_repo(Path(args.fingerprint))
        print(
            json.dumps(
                {
                    "is_git_repo": key.is_git_repo,
                    "git_head_sha": key.git_head_sha,
                    "dirty_files_sha256": key.dirty_files_sha256,
                    "fingerprint": key.fingerprint(),
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
