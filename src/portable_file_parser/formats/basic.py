from __future__ import annotations

import ast
import csv
import io
import json
import math
import pickletools
import sqlite3
import tokenize
import zipfile
from pathlib import Path
from typing import Any

from portable_file_parser.models import Limits
from portable_file_parser.utils import fingerprint_file, html_table, json_safe, read_text


def _fingerprint(path: Path, limits: Limits) -> dict[str, Any]:
    return fingerprint_file(path, limits.max_full_hash_bytes, limits.fingerprint_sample_bytes)


def parse_text(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    text, encoding, truncated = read_text(path, limits.max_text_chars)
    warnings = ["Text was truncated by configured limits."] if truncated else []
    return {"text": text, "encoding": encoding, "line_count": len(text.splitlines())}, warnings


def parse_binary(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    with path.open("rb") as stream:
        prefix = stream.read(256)
    return {
        "fingerprint": _fingerprint(path, limits),
        "prefix_hex": prefix.hex(),
        "inspection": "metadata_and_bounded_prefix_only",
    }, ["BIN has no inherent schema; payload was not interpreted."]


def parse_csv(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    text, encoding, truncated = read_text(path, limits.max_text_chars)
    warnings: list[str] = []
    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        dialect_name = "sniffed"
    except csv.Error:
        dialect = csv.excel
        dialect_name = "excel_fallback"
        warnings.append("CSV dialect detection failed; used Excel defaults.")
    rows: list[list[str]] = []
    stream = io.StringIO(text)
    reader = csv.reader(stream, dialect, strict=True)
    cells = 0
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error:
            if not truncated:
                raise
            warnings.append("Incomplete CSV record at the truncated input boundary was omitted.")
            break
        # A bounded prefix cannot establish that its final record was complete,
        # even when the cut happens to follow a quote or delimiter.
        if truncated and stream.tell() == len(text) and not text.endswith(("\n", "\r")):
            warnings.append("Final CSV record was omitted at the truncated input boundary.")
            break
        if len(rows) >= limits.max_rows or cells + len(row) > limits.max_cells:
            warnings.append("CSV rows were truncated by configured row/cell limits; additional records omitted.")
            break
        rows.append(row)
        cells += len(row)
    if truncated:
        warnings.append("Input text was truncated before CSV parsing.")
    return {
        "encoding": encoding,
        "dialect": dialect_name,
        "delimiter": dialect.delimiter,
        "rows": rows,
        "html": html_table(rows),
    }, warnings


def parse_json(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    text, encoding, truncated = read_text(path, limits.max_text_chars)
    if truncated:
        return {"text": text, "encoding": encoding}, ["JSON exceeded limits and was not decoded completely."]
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Nonfinite JSON number")
        return number

    def invalid_constant(value):
        raise ValueError("Nonstandard JSON constant")

    def decode(source: str):
        return json.loads(source, object_pairs_hook=object_pairs,
                          parse_float=finite_float, parse_constant=invalid_constant)

    try:
        return {"value": decode(text), "encoding": encoding}, []
    except json.JSONDecodeError as strict_error:
        relaxed, comments = _relax_json(text)
        try:
            value = decode(relaxed)
        except json.JSONDecodeError:
            # Malformed under every accepted dialect remains a parse error.
            raise strict_error from None
        content: dict[str, Any] = {"value": value, "encoding": encoding, "dialect": "jsonc"}
        if comments:
            content["comments"] = comments
        return content, ["JSON contains comments or trailing commas; decoded as relaxed JSON (JSONC)."]


def _relax_json(text: str) -> tuple[str, list[str]]:
    """Drop // and /* */ comments and trailing commas that lie outside string literals."""
    out: list[str] = []
    comments: list[str] = []
    index, length = 0, len(text)
    pending_comma = False
    while index < length:
        char = text[index]
        if char == '"':
            end = index + 1
            while end < length and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            if pending_comma:
                out.append(",")
                pending_comma = False
            out.append(text[index:end + 1])
            index = end + 1
            continue
        if text.startswith("//", index):
            end = text.find("\n", index)
            end = length if end < 0 else end
            comments.append(text[index + 2:end].strip())
            index = end
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            stop = length if end < 0 else end + 2
            comments.append(text[index + 2:end if end >= 0 else length].strip())
            index = stop
            continue
        if char in " \t\r\n":
            out.append(char)
            index += 1
            continue
        if pending_comma and char not in "}]":
            out.append(",")
        pending_comma = char == ","
        if not pending_comma:
            out.append(char)
        index += 1
    if pending_comma:
        out.append(",")
    return "".join(out), [comment for comment in comments if comment]


def parse_markdown(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    base, warnings = parse_text(path, limits)
    text = base["text"]
    headings = []
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            if 1 <= level <= 6 and stripped[level:level + 1] in ("", " "):
                headings.append({"line": line_number, "level": level, "text": stripped[level:].strip()})
    content: dict[str, Any] = {**base, "headings": headings}
    try:
        from markdown_it import MarkdownIt

        parser = MarkdownIt("commonmark", {"html": False})
        content["html"] = parser.render(text)
        content["parser"] = "markdown-it-py/commonmark"
    except ImportError:
        warnings.append("markdown-it-py is unavailable; HTML rendering was skipped.")
    return content, warnings


def parse_python(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    base, warnings = parse_text(path, limits)
    source = base["text"]
    content: dict[str, Any] = {**base, "executed": False}
    try:
        tree = ast.parse(source, filename=path.name)
        content["symbols"] = [
            {"kind": type(node).__name__, "name": node.name, "line": node.lineno}
            for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        content["imports"] = [
            {"line": node.lineno, "source": ast.get_source_segment(source, node)}
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
    except SyntaxError as exc:
        warnings.append(f"Python syntax error at line {exc.lineno}: {exc.msg}")
    try:
        with tokenize.open(path) as stream:
            content["declared_encoding"] = stream.encoding
    except (OSError, SyntaxError):
        pass
    return content, warnings


def _pickle_scan(data: bytes, truncated: bool, max_opcodes: int = 5000) -> dict[str, Any]:
    opcodes = []
    error = None
    stop_seen = False
    try:
        for opcode, argument, position in pickletools.genops(data):
            if len(opcodes) >= max_opcodes:
                truncated = True
                break
            opcodes.append({"name": opcode.name, "argument": json_safe(argument), "position": position})
            if opcode.name == "STOP":
                stop_seen = True
    except Exception as exc:  # malformed pickle inspection only
        error = f"{type(exc).__name__}: {exc}"
    return {
        "bytes_scanned": len(data),
        "scan_truncated": truncated,
        "stop_opcode_seen": stop_seen,
        "opcode_count_returned": len(opcodes),
        "opcodes": opcodes,
        "inspection_error": error,
    }


def parse_pickle(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    with path.open("rb") as stream:
        data = stream.read(limits.max_pickle_scan_bytes + 1)
    truncated = len(data) > limits.max_pickle_scan_bytes
    scan = _pickle_scan(data[: limits.max_pickle_scan_bytes], truncated)
    warnings = ["PKL was not unpickled because loading arbitrary pickle data can execute code."]
    if truncated:
        warnings.append("Pickle opcode inspection was truncated to avoid loading a large payload into memory.")
    return {
        "fingerprint": _fingerprint(path, limits),
        "loaded": False,
        **scan,
    }, warnings


def parse_checkpoint(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    content: dict[str, Any] = {"loaded": False, "fingerprint": _fingerprint(path, limits)}
    warnings = ["Checkpoint payload was not loaded; only bounded container and pickle-opcode metadata were inspected."]
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            all_members = archive.infolist()
            members = all_members[: limits.max_archive_members]
            content["container"] = "pytorch_zip" if any(item.filename.endswith("data.pkl") for item in members) else "zip"
            content["members"] = [
                {
                    "name": item.filename,
                    "size": item.file_size,
                    "compressed_size": item.compress_size,
                    "compression_ratio": round(item.file_size / max(1, item.compress_size), 3),
                    "crc": item.CRC,
                }
                for item in members
            ]
            if len(all_members) > len(members):
                warnings.append("Archive member listing was truncated.")
            data_member = next((item for item in members if item.filename.endswith("data.pkl")), None)
            if data_member is not None:
                with archive.open(data_member) as stream:
                    data = stream.read(limits.max_pickle_scan_bytes + 1)
                content["pickle_scan"] = _pickle_scan(
                    data[: limits.max_pickle_scan_bytes],
                    len(data) > limits.max_pickle_scan_bytes,
                )
                if len(data) > limits.max_pickle_scan_bytes:
                    warnings.append("Checkpoint data.pkl opcode inspection was truncated.")
            package_metadata = {}
            for item in members:
                if item.filename.endswith(("/version", "/byteorder")) and item.file_size <= 1024:
                    package_metadata[item.filename.rsplit("/", 1)[-1]] = archive.read(item).decode("utf-8", errors="replace").strip()
            if package_metadata:
                content["package_metadata"] = package_metadata
    else:
        content["container"] = "legacy_pickle_or_opaque"
        with path.open("rb") as stream:
            data = stream.read(limits.max_pickle_scan_bytes + 1)
        content["pickle_scan"] = _pickle_scan(
            data[: limits.max_pickle_scan_bytes],
            len(data) > limits.max_pickle_scan_bytes,
        )
        if len(data) > limits.max_pickle_scan_bytes:
            warnings.append("Legacy checkpoint opcode inspection was truncated.")
    return content, warnings


def _numpy_header(stream: Any, np: Any, max_header_size: int) -> dict[str, Any]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=max_header_size)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=max_header_size)
    else:
        shape, fortran_order, dtype = np.lib.format._read_array_header(stream, version, max_header_size=max_header_size)
    dtype = np.dtype(dtype)
    element_count = math.prod(shape) if shape else 1
    return {
        "header_version": list(version),
        "shape": list(shape),
        "dtype": str(dtype),
        "dtype_kind": dtype.kind,
        "itemsize": int(dtype.itemsize),
        "contains_python_objects": bool(dtype.hasobject),
        "fortran_order": bool(fortran_order),
        "element_count": int(element_count),
        "array_bytes": int(element_count * dtype.itemsize),
    }


def _parse_npy(path: Path, limits: Limits, np: Any) -> tuple[dict, list[str]]:
    with path.open("rb") as stream:
        metadata = _numpy_header(stream, np, limits.max_numpy_header_bytes)
        metadata["data_offset"] = stream.tell()
    content: dict[str, Any] = {
        "container": "npy",
        "loaded": False,
        "fingerprint": _fingerprint(path, limits),
        **metadata,
    }
    warnings: list[str] = []
    if metadata["contains_python_objects"]:
        warnings.append("NPY object dtype requires pickle and was not loaded.")
        content["materialization"] = "metadata_only"
        return content, warnings
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    content["loaded"] = True
    content["memory_mapped"] = True
    content["strides"] = list(array.strides)
    if array.size <= limits.max_cells and array.nbytes <= limits.max_array_value_bytes:
        content["values"] = json_safe(array.tolist())
        content["materialization"] = "all_values"
    else:
        sample_count = min(
            100,
            int(array.size),
            max(1, limits.max_array_sample_bytes // max(1, int(array.dtype.itemsize))),
        )
        content["sample"] = json_safe(array.ravel(order="K")[:sample_count].tolist())
        content["sample_count"] = sample_count
        content["materialization"] = "bounded_sample"
        warnings.append("Array values were sampled because materializing all values would exceed configured limits.")
    return content, warnings


def _parse_npz(path: Path, limits: Limits, np: Any) -> tuple[dict, list[str]]:
    arrays = []
    warnings = ["NPZ array payloads were not materialized; only ZIP and embedded NPY header metadata were read."]
    with zipfile.ZipFile(path) as archive:
        all_members = archive.infolist()
        if len(all_members) > limits.max_archive_members:
            raise ValueError("NPZ archive member count exceeds configured limit.")
        for item in all_members:
            if not item.filename.lower().endswith(".npy"):
                continue
            entry: dict[str, Any] = {
                "name": item.filename,
                "size": item.file_size,
                "compressed_size": item.compress_size,
                "compression_ratio": round(item.file_size / max(1, item.compress_size), 3),
                "crc": item.CRC,
            }
            try:
                with archive.open(item) as stream:
                    entry.update(_numpy_header(stream, np, limits.max_numpy_header_bytes))
                entry["materialization"] = "metadata_only"
            except Exception as exc:
                entry["header_error"] = f"{type(exc).__name__}: {exc}"
            arrays.append(entry)
    return {
        "container": "npz",
        "loaded": False,
        "fingerprint": _fingerprint(path, limits),
        "array_count": len(arrays),
        "arrays": arrays,
    }, warnings


def parse_numpy(path: Path, limits: Limits, detected_type: str) -> tuple[dict, list[str]]:
    try:
        import numpy as np
    except ImportError:
        return {"loaded": False, "fingerprint": _fingerprint(path, limits)}, ["NumPy is unavailable; array payload was not inspected."]
    try:
        if detected_type == "npz":
            return _parse_npz(path, limits, np)
        return _parse_npy(path, limits, np)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        return {"loaded": False, "fingerprint": _fingerprint(path, limits)}, [f"NumPy container inspection failed safely: {exc}"]


def parse_sqlite(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    # as_uri escapes filename query/fragment characters rather than interpreting
    # them as SQLite URI parameters (which could select a different database).
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    warnings: list[str] = []
    try:
        connection.enable_load_extension(False)
        # Integrity checks/COUNT would scan the database beyond this sampling
        # contract. One additional row detects omissions without exact totals.
        row_budget = max(0, limits.max_rows)
        cell_budget = max(0, limits.max_cells)
        schema_probe = connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name LIMIT ?",
            (row_budget + 1,),
        ).fetchall()
        schema_truncated = len(schema_probe) > row_budget
        schema_rows = schema_probe[:row_budget]
        if schema_truncated:
            warnings.append("SQLite schema truncated by configured schema-object limit; omitted objects were not sampled.")
        tables = []
        returned_rows = returned_cells = 0
        rows_truncated = False
        for kind, name, table_name, sql in schema_rows:
            item: dict[str, Any] = {"type": kind, "name": name, "table": table_name, "sql": sql}
            if kind == "table" and not str(name).startswith("sqlite_"):
                quoted = '"' + str(name).replace('"', '""') + '"'
                # table_info omits generated columns that SELECT * returns.
                # table_xinfo also lists hidden virtual-table columns (flag1),
                # which SELECT * excludes; generated flags2/3 remain visible.
                columns = [row for row in connection.execute(f"PRAGMA table_xinfo({quoted})").fetchall()
                           if row[6] != 1]
                # Full rows only: do not drop columns to fit a cell budget and
                # silently change row/value binding. Budgets span all tables.
                width = len(columns)
                cap = min(100, row_budget - returned_rows,
                          (cell_budget - returned_cells) // max(1, width))
                probe = connection.execute(f"SELECT * FROM {quoted} LIMIT ?", (cap + 1,)).fetchall()
                sample = probe[:cap]
                has_more = len(probe) > cap
                if has_more:
                    rows_truncated = True
                    warnings.append(f"SQLite table {name!r} sample truncated at {cap} rows by per-table/global row or cell limits; total rows unknown.")
                item["columns"] = [
                    {"cid": row[0], "name": row[1], "type": row[2], "not_null": bool(row[3]), "default": row[4], "primary_key": bool(row[5])}
                    for row in columns
                ]
                item["sample_rows"] = json_safe(sample)
                item["sampling"] = {
                    "returned_rows": len(sample), "row_limit": cap,
                    "has_more_rows": has_more, "total_rows": None,
                    "order": "unspecified",
                }
                returned_rows += len(sample)
                returned_cells += len(sample) * width
            tables.append(item)
        return {
            "quick_check": None,
            "inspection": {"quick_check": "not_performed_bounded_sampling"},
            "schema": tables,
            "sampling": {
                "schema_limit": row_budget, "schema_returned": len(tables),
                "schema_truncated": schema_truncated,
                "table_row_limit": 100, "row_limit": row_budget,
                "cell_limit": cell_budget, "returned_rows": returned_rows,
                "returned_cells": returned_cells, "rows_truncated": rows_truncated,
                "total_rows": None, "order": "unspecified",
            },
        }, warnings
    finally:
        connection.close()
