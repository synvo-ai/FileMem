"""Application-owned, bounded live filesystem observations, never shell execution."""

import hashlib
import fnmatch
import json
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from filemem.errors import FileMemError
from filemem.ingestion import TEXT_SUFFIXES
from filemem.knowledge.policy.contracts import Evidence
from filemem.core.security import AccessScan, MAX_FILE_BYTES, open_directory, read_text, within

# Discovery visits at most this many entries across all directories per call.
FIND_VISITED = 1000


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _timestamp_ns(value):
    text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1_000_000_000)


def identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def safe_stat(path):
    with open_directory(path.parent) as fd:
        return os.stat(path.name, dir_fd=fd, follow_symlinks=False)


def directory_identity(info):
    # Ancestor membership/mtime is not an observation of the requested file.
    # Mode is retained so permission/type changes still invalidate the pass.
    return info.st_dev, info.st_ino, info.st_mode


@contextmanager
def validation_stats():
    """Share pinned parents only within a pass, rechecking their live identities."""
    pins = {}
    with ExitStack() as stack:

        def current(path):
            if path.parent not in pins:
                fd = stack.enter_context(open_directory(path.parent))
                pins[path.parent] = (fd, directory_identity(os.fstat(fd)))
            return os.stat(
                path.name, dir_fd=pins[path.parent][0], follow_symlinks=False
            )

        yield current
        # Reopen by live path, not just the pinned FD: detect renames/replacements
        # or symlinks introduced while entries were validated through that FD.
        for parent, (_, expected) in pins.items():
            with open_directory(parent) as fd:
                if directory_identity(os.fstat(fd)) != expected:
                    raise FileMemError(
                        "Observed parent directory changed during validation; start a new chat and retry. This is a freshness check, not a permission request.",
                        "stale_evidence",
                        4,
                    )


@dataclass(frozen=True)
class Observation:
    source_id: str
    path: str
    signature: tuple
    version: str | None = None


class FilesystemTools:
    """Owned by one run. Successful history retains all observations, even misses."""

    def __init__(self, run, previous):
        self.run, self.app = run, run.app
        self.observations = dict(previous.get("filesystem", {}))
        self.cwd = previous.get("cwd")

    def allowed(self, path, source):
        root = Path(source["root"])
        if not within(path, root):
            return False
        # Excluded directory names/globs must also exclude their descendants.
        return all(
            self.app._allowed(p, source)
            for p in (path, *path.parents)
            if within(p, root)
        )

    def check(self, rehash=False):
        try:
            access = AccessScan(self.app) if self.observations else None
            with validation_stats() as current_stat:
                for item in self.observations.values():
                    path = Path(item.path)
                    if (
                        not access.allowed(path, item.source_id, ancestors=True)
                        or not os.access(path, os.R_OK, effective_ids=True)
                        or identity(current_stat(path)) != item.signature
                    ):
                        raise FileMemError(
                            "Filesystem observation changed or access was revoked; start a new chat.",
                            "stale_evidence",
                            4,
                        )
                    if (
                        rehash
                        and item.version is not None
                        and digest(read_text(path)) != item.version
                    ):
                        raise FileMemError(
                            "Observed file content changed; start a new chat.",
                            "stale_evidence",
                            4,
                        )
        except (OSError, UnicodeError) as exc:
            raise FileMemError(
                "Observed filesystem data is unavailable.", "stale_evidence", 4
            ) from exc

    def observe(self, source, path, info, version=None):
        key = (source["id"], str(path))
        old = self.observations.get(key)
        signature = identity(info)
        if old and old.signature != signature:
            raise FileMemError(
                "Filesystem changed during tool execution.", "stale_evidence", 4
            )
        self.observations[key] = Observation(
            source["id"],
            str(path),
            signature,
            version or (old.version if old else None),
        )
        if len(self.observations) > 1024:
            raise FileMemError(
                "Filesystem lineage budget exhausted; start a new chat.",
                "budget_exhausted",
                1,
            )

    def resolve(self, args):
        source_id = args.get("source_id") or (self.cwd[0] if self.cwd else None)
        if not source_id:
            raise FileMemError("Select a source_id from ls first.", "invalid_tool", 2)
        source = next(
            (s for s in self.app.sources() if s["id"] == source_id),
            None,
        )
        if source is None:
            raise FileMemError(
                "Unknown source ID. Do not guess IDs. Call ls without source_id to inspect the current location or available sources, then reuse an ID returned by a tool.",
                "invalid_tool",
                2,
            )
        if not source["active"]:
            raise FileMemError("Source is unavailable.", "permission_denied", 4)
        root = Path(source["root"])
        base = root if "source_id" in args else root / self.cwd[1]
        # Resolve lexical .. only; never resolve symlinks into apparently safe paths.
        path = Path(os.path.abspath(base / args["path"]))
        if not self.allowed(path, source):
            raise FileMemError(
                "Path is outside permitted source access.", "permission_denied", 4
            )
        try:
            info = safe_stat(path)
        except FileNotFoundError as exc:
            # Only an authorized child miss is recoverable. An unavailable root
            # remains terminal. Record source metadata before exposing the miss.
            root_info = safe_stat(root)
            if path == root or not stat.S_ISDIR(root_info.st_mode):
                raise
            self.observe(source, root, root_info)
            raise FileMemError(
                "Path not found within this source. Do not repeat the source name; use find or ls on the parent to discover the exact source-relative path, then retry with that path.",
                "invalid_tool",
                2,
                details={
                    "reason": "path_not_found",
                    "action": "list the authorized parent and retry with its source-relative child path",
                },
            ) from exc
        if not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        ):
            raise FileMemError(
                "Only directories and non-hard-linked regular files are accessible.",
                "permission_denied",
                4,
            )
        self.observe(source, path, info)
        return source, path, info

    def evidence(self, source, path, text, start=0, end=0, version=None):
        item = Evidence(
            digest("filesystem:" + source["id"] + str(path) + str(start) + text),
            source["id"],
            digest(source["id"] + str(path)),
            version or digest(text),
            str(path),
            start,
            end,
            text,
        )
        self.run.ledger.select([item])
        self.run.filesystem_evidence.add(item.id)
        return self.run.ledger.wire_evidence(item)

    def entries(self, source, path):
        """Bound enumeration including excluded entries; don't follow links on stat."""
        results, truncated = [], False
        with open_directory(path) as fd:
            self.observe(source, path, os.fstat(fd))
            with os.scandir(fd) as scan:
                for index, entry in enumerate(scan):
                    self.run.check(filesystem=False)
                    if index >= 1000:
                        truncated = True
                        break
                    child = path / entry.name
                    if not self.allowed(child, source):
                        continue
                    info = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                    if not (
                        stat.S_ISDIR(info.st_mode)
                        or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
                    ):
                        continue
                    if not os.access(child, os.R_OK, effective_ids=True):
                        continue
                    self.observe(source, child, info)
                    results.append((child, info))
        return sorted(results, key=lambda item: item[0].name), truncated

    def execute(self, name, args):
        try:
            if name == "ls" and not args.get("source_id") and not self.cwd:
                if args["path"] != ".":
                    raise FileMemError(
                        "Select a source_id from ls first.", "invalid_tool", 2
                    )
                results = []
                truncated = False
                for source in self.app.sources():
                    self.run.check(filesystem=False)
                    root = Path(source["root"])
                    if not source["active"] or not self.allowed(root, source):
                        continue
                    if len(results) >= 20:
                        truncated = True
                        break
                    info = safe_stat(root)
                    if not (
                        stat.S_ISDIR(info.st_mode)
                        or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
                    ):
                        continue
                    self.observe(source, root, info)
                    results.append(
                        {
                            "source_id": source["id"],
                            "name": root.name,
                            "kind": (
                                "directory" if stat.S_ISDIR(info.st_mode) else "file"
                            ),
                        }
                    )
                return {"sources": results, "truncated": truncated}
            source, path, info = self.resolve(args)
            relative = path.relative_to(Path(source["root"])).as_posix()
            if name == "read_file":
                if not stat.S_ISREG(info.st_mode):
                    raise FileMemError(
                        "read_file requires a regular text file.", "invalid_tool", 2
                    )
                text = read_text(path)
                version = digest(text)
                self.observe(source, path, safe_stat(path), version)
                lines = text.splitlines()
                start = args.get("start_line", 1)
                selected = lines[start - 1 : start - 1 + args.get("limit", 100)]
                # A huge line must not escape the tool-result budget.
                content = "\n".join(selected)
                clipped = len(content) > 12000
                content = content[:12000]
                count = content.count("\n") + 1 if clipped else len(selected)
                end = start + count - 1
                return {
                    "source_id": source["id"],
                    "path": relative,
                    "total_lines": len(lines),
                    "truncated": clipped or end < len(lines),
                    "line_truncated": clipped,
                    "next_line": (
                        end if clipped else (end + 1 if end < len(lines) else None)
                    ),
                    "evidence": (
                        [self.evidence(source, path, content, start, end, version)]
                        if selected
                        else []
                    ),
                    "coverage": "Live UTF-8 text, bounded line range; not PDF/OCR. A clipped long line may need grep to narrow the question.",
                }
            if name == "cd":
                if not stat.S_ISDIR(info.st_mode):
                    raise FileMemError("cd requires a directory.", "invalid_tool", 2)
                with open_directory(path) as fd:
                    self.observe(source, path, os.fstat(fd))
                self.cwd = (source["id"], relative)
                return {
                    "source_id": source["id"],
                    "path": relative,
                    "scope": "session only",
                }
            if name == "ls":
                entries, truncated = (
                    self.entries(source, path)
                    if stat.S_ISDIR(info.st_mode)
                    else ([(path, info)], False)
                )
                rows, size = [], 0
                for child, child_info in entries:
                    row = {
                        "path": child.relative_to(Path(source["root"])).as_posix(),
                        "kind": (
                            "directory" if stat.S_ISDIR(child_info.st_mode) else "file"
                        ),
                        "size_bytes": child_info.st_size,
                        "mtime_ns": child_info.st_mtime_ns,
                    }
                    size += len(json.dumps(row))
                    if len(rows) >= 200 or size > 40000:
                        truncated = True
                        break
                    rows.append(row)
                payload = {
                    "source_id": source["id"],
                    "path": relative,
                    "entries": rows,
                    "truncated": truncated,
                    "coverage": "Permitted immediate children only; mtime_ns is Unix modification time, not creation time.",
                }
                payload["evidence"] = [
                    self.evidence(source, path, json.dumps(payload, ensure_ascii=False))
                ]
                return payload
            if name == "find":
                return self.find(source, path, info, args)
            return self.grep(source, path, info, args)
        except (OSError, UnicodeError) as exc:
            # Never forward an OS exception containing an absolute private path.
            raise FileMemError(
                "Filesystem tool could not safely access the requested data.",
                "filesystem_unavailable",
                1,
            ) from exc

    @staticmethod
    def _extracted_text_pattern(pattern, ignore_case):
        """Literal match over extracted text, tolerant of extraction typography.

        Extracted PDF/Office text carries no-break spaces, line wraps and
        typographic quotes that the caller cannot see. Words still
        match literally; only whitespace runs and quote style are relaxed, like the quote check in observations.
        """
        tokens = pattern.split()
        if not tokens:
            return None
        classes = {**dict.fromkeys('"\u201c\u201d\u201e\u201f', '["\u201c\u201d\u201e\u201f]'),
                   **dict.fromkeys("'\u2018\u2019\u201a\u201b", "['\u2018\u2019\u201a\u201b]")}
        regex = r"\s+".join("".join(classes.get(ch) or re.escape(ch) for ch in token) for token in tokens)
        return re.compile(regex, re.IGNORECASE if ignore_case else 0)

    def grep(self, source, path, info, args):
        pending, matches = [(path, info, 0)], []
        limit = args.get("limit", 20)
        offset = args.get("offset", 0)
        scanned = total_bytes = visited = matched = output_chars = indexed = 0
        reasons = set()
        skipped = 0
        pattern = (
            args["pattern"].casefold()
            if args.get("ignore_case", False)
            else args["pattern"]
        )
        extracted_pattern = self._extracted_text_pattern(
            args["pattern"], args.get("ignore_case", False))
        while pending:
            self.run.check(filesystem=False)
            current, current_info, depth = pending.pop()
            visited += 1
            if visited > 1000:
                reasons.add("node_limit")
                break
            if stat.S_ISDIR(current_info.st_mode):
                if depth and not args.get("recursive", True):
                    continue
                if depth >= 8:
                    reasons.add("depth_limit")
                    continue
                entries, partial = self.entries(source, current)
                if partial:
                    reasons.add("directory_limit")
                pending.extend((p, s, depth + 1) for p, s in reversed(entries))
                continue
            relative = current.relative_to(Path(source["root"])).as_posix()
            filter_path = current.name if relative == "." else relative
            if not fnmatch.fnmatchcase(filter_path, args.get("glob", "*")):
                continue
            chunks = (
                None
                if current.suffix.lower() in TEXT_SUFFIXES
                else self.app.indexed_chunks(source["id"], current, current_info)
            )
            if chunks is not None:
                size = sum(len(chunk.text) for chunk in chunks)
                if scanned >= 128 or total_bytes + size > 16 * 1024 * 1024:
                    reasons.add("file_limit" if scanned >= 128 else "byte_limit")
                    break
                scanned += 1
                indexed += 1
                total_bytes += size
                self.observe(source, current, current_info)
                found = []
                for number, chunk in enumerate(chunks):
                    if number % 64 == 0:
                        self.run.check(filesystem=False)
                    hit = extracted_pattern.search(chunk.text) if extracted_pattern else None
                    if hit is None:
                        continue
                    position = hit.start()
                    matched += 1
                    if matched <= offset:
                        continue
                    if len(matches) + len(found) >= limit:
                        reasons.add("result_limit")
                        break
                    if output_chars + len(chunk.text) > 80000:
                        reasons.add("output_limit")
                        break
                    output_chars += len(chunk.text)
                    line_start = chunk.text.rfind("\n", 0, position) + 1
                    line_end = chunk.text.find("\n", hit.end())
                    line = chunk.text[line_start : len(chunk.text) if line_end < 0 else line_end]
                    column = max(0, position - line_start - 100)
                    found.append((chunk, line[column : column + 300]))
                if found:
                    items = [chunk for chunk, _ in found]
                    self.run.ledger.record(items)
                    self.run.ledger.select(items)
                    for chunk, excerpt in found:
                        match = self.run.ledger.wire_evidence(chunk)
                        match.update(
                            {
                                "path": relative,
                                "match_excerpt": excerpt,
                                "text": chunk.text,
                                "indexed": True,
                            }
                        )
                        matches.append(match)
                if reasons & {"result_limit", "output_limit"}:
                    break
                continue
            if current_info.st_size > MAX_FILE_BYTES:
                skipped += 1
                continue
            if scanned >= 128 or total_bytes + current_info.st_size > 16 * 1024 * 1024:
                reasons.add("file_limit" if scanned >= 128 else "byte_limit")
                break
            scanned += 1
            total_bytes += current_info.st_size
            self.observe(source, current, current_info)
            try:
                text = read_text(current)
            except UnicodeError:
                skipped += 1
                continue
            except FileMemError:
                # Binary/unsupported files fail closed rather than inventing coverage.
                raise FileMemError(
                    "grep encountered unsupported or changing file content; narrow its path.",
                    "filesystem_unavailable",
                    1,
                    details={
                        "reason": "unsupported_or_changing_content",
                        "action": "narrow the path or glob and retry; do not infer absence from this scan",
                    },
                )
            version = digest(text)
            self.observe(source, current, safe_stat(current), version)
            lines = text.splitlines()
            page_full = False
            for number, line in enumerate(lines, 1):
                if number % 128 == 0:
                    self.run.check(filesystem=False)
                haystack = line.casefold() if args.get("ignore_case", False) else line
                position = haystack.find(pattern)
                if position < 0:
                    continue
                matched += 1
                if matched <= offset:
                    continue
                if len(matches) >= limit:
                    reasons.add("result_limit")
                    page_full = True
                    break
                start_column, end_column = position, position + len(pattern)
                if args.get("ignore_case", False):
                    # Map folded positions back to original Unicode codepoints
                    # without allocating an index entry for every character.
                    folded = 0
                    for index, char in enumerate(line):
                        if index % 4096 == 0:
                            self.run.check(filesystem=False)
                        next_folded = folded + len(char.casefold())
                        if folded <= position < next_folded:
                            start_column = index
                        if next_folded >= position + len(pattern):
                            end_column = index + 1
                            break
                        folded = next_folded
                start = max(1, number - args.get("before", 0))
                end = min(len(lines), number + args.get("after", 0))
                snippets, slices = [], []
                for line_number in range(start, end + 1):
                    value = lines[line_number - 1]
                    column_offset = (
                        max(0, start_column - 100)
                        if line_number == number and len(value) > 1000
                        else 0
                    )
                    snippet = value[column_offset : column_offset + 1000]
                    snippets.append(snippet)
                    slices.append(
                        {
                            "line": line_number,
                            "column_offset": column_offset,
                            "characters": len(snippet),
                            "truncated": column_offset > 0 or len(value) > len(snippet),
                        }
                    )
                snippet = "\n".join(snippets)
                if output_chars + len(snippet) > 80000:
                    reasons.add("output_limit")
                    page_full = True
                    break
                output_chars += len(snippet)
                match = self.evidence(source, current, snippet, start, end, version)
                match.update(
                    {
                        "path": relative,
                        "text": snippet,
                        "match_line": number,
                        "match_start_column": start_column + 1,
                        "match_end_column": end_column,
                        "line_slices": slices,
                        "line_truncated": any(s["truncated"] for s in slices),
                    }
                )
                matches.append(match)
            if page_full:
                break
        next_offset = (
            offset + len(matches)
            if reasons & {"result_limit", "output_limit"}
            else None
        )
        if next_offset is not None and next_offset > 10000:
            reasons.add("offset_limit")
            next_offset = None
        result = {
            "source_id": source["id"],
            "matches": matches,
            "files_scanned": scanned,
            "indexed_files_scanned": indexed,
            "skipped_files": skipped,
            "offset": offset,
            "next_offset": next_offset,
            "truncated": bool(reasons),
            "truncation_reasons": sorted(reasons),
            "scan_complete": not reasons and not skipped,
            "coverage": "Literal search within permitted scope and fixed scan budgets. Plain-text files are read live; PDF, DOCX, PPTX, XLSX, EML, image and audio files are searched in their current indexed extracted text, where each match returns its whole extracted chunk (indexed true) plus match_excerpt. Unindexed or stale binary files are skipped. Offset pages rescan with the same pattern/path/glob/options; changing files can shift results. next_offset continues result/output-limited pages only; narrow path/glob at scan limits. Clipped lines are excerpts, not complete lines; line_slices gives zero-based column offsets.",
        }
        if not matches and any(
            token in args["pattern"] for token in ("|", ".*", "\\", "[", "^", "$")
        ):
            result["hint"] = (
                "grep is literal: | .* \\ [ ^ $ are matched as characters, not operators. "
                "Retry with one short literal per call (a name, number or ID), or use search."
            )
        return result

    @staticmethod
    def _find_match(
        relative, is_directory, info, kind_filter, glob, min_size, threshold
    ):
        if is_directory:
            return kind_filter != "file" and fnmatch.fnmatchcase(relative, glob)
        if kind_filter == "dir" or not fnmatch.fnmatchcase(relative, glob):
            return False
        if min_size is not None and info.st_size < min_size:
            return False
        if threshold is not None and info.st_mtime_ns < threshold:
            return False
        return True

    def find(self, source, path, info, args):
        """Bounded metadata-only discovery; never reads file bodies or follows links."""
        root = Path(source["root"])
        relative_start = path.relative_to(root).as_posix()
        depth_limit = args.get("max_depth", 3)
        kind_filter = args.get("type", "file")
        glob = args.get("glob", "*")
        min_size = args.get("min_size")
        limit = args.get("limit", 200)
        offset = args.get("offset", 0)
        modified_after = args.get("modified_after")
        try:
            threshold = _timestamp_ns(modified_after) if modified_after else None
        except ValueError as exc:
            raise FileMemError(
                "modified_after must be an ISO-8601 timestamp.", "invalid_tool", 2
            ) from exc
        reasons, candidates, visited = set(), [], 0
        if stat.S_ISDIR(info.st_mode):
            pending = [(path, 0)]
            while pending and "node_limit" not in reasons:
                self.run.check(filesystem=False)
                current, edges = pending.pop()
                children, partial = self.entries(source, current)
                if partial:
                    reasons.add("directory_limit")
                descend = []
                for child, child_info in children:
                    visited += 1
                    if visited > FIND_VISITED:
                        reasons.add("node_limit")
                        break
                    is_directory = stat.S_ISDIR(child_info.st_mode)
                    relative = child.relative_to(root).as_posix()
                    if self._find_match(
                        relative,
                        is_directory,
                        child_info,
                        kind_filter,
                        glob,
                        min_size,
                        threshold,
                    ):
                        candidates.append(
                            (
                                relative,
                                "directory" if is_directory else "file",
                                child_info.st_size,
                                child_info.st_mtime_ns,
                                edges,
                            )
                        )
                    if is_directory:
                        if edges < depth_limit:
                            descend.append((child, edges + 1))
                        else:
                            reasons.add("depth_limit")
                pending.extend(reversed(descend))
        else:
            visited = 1
            relative = path.relative_to(root).as_posix()
            filter_path = path.name if relative == "." else relative
            if self._find_match(
                filter_path, False, info, kind_filter, glob, min_size, threshold
            ):
                candidates.append(
                    (relative, "file", info.st_size, info.st_mtime_ns, 0)
                )
        candidates.sort(key=lambda item: item[0])
        rows, size, index = [], 0, offset
        while index < len(candidates) and len(rows) < limit:
            relative, kind, size_bytes, mtime_ns, depth = candidates[index]
            row = {
                "path": relative,
                "kind": kind,
                "size_bytes": size_bytes,
                "mtime_ns": mtime_ns,
                "depth": depth,
            }
            encoded = len(json.dumps(row))
            if rows and size + encoded > 80000:
                reasons.add("output_limit")
                break
            rows.append(row)
            size += encoded
            index += 1
        else:
            if index < len(candidates):
                reasons.add("result_limit")
        scan_limited = bool(
            reasons & {"node_limit", "directory_limit", "depth_limit"}
        )
        next_offset = index if index < len(candidates) and not scan_limited else None
        if next_offset is not None and next_offset > 10000:
            reasons.add("offset_limit")
            next_offset = None
        payload = {
            "source_id": source["id"],
            "path": relative_start,
            "entries": rows,
            "truncated": bool(reasons),
            "truncation_reasons": sorted(reasons),
            "offset": offset,
            "next_offset": next_offset,
            "coverage": "Live permitted filesystem metadata only (names, kinds, sizes, mtime_ns); no file contents or citations. depth is directory edges below path. Results are bounded and name-sorted and may be incomplete; never a total or proof of absence. next_offset continues result/output-limited pages only; narrow path/glob/depth at scan limits. Excluded, symlinked, hard-linked and special entries are not matched.",
        }
        payload["evidence"] = [
            self.evidence(source, path, json.dumps(payload, ensure_ascii=False))
        ]
        return payload
