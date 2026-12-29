from __future__ import annotations

import posixpath
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree


# No workbook applies unless the caller names one: timestamps and places from an
# unrelated corpus must never attach to a file that merely shares its name.
DEFAULT_LOCATION_METADATA_FILES: tuple[str, ...] = ()

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CELL_REF = re.compile(r"([A-Z]+)")
_MAX_XML_MEMBER_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class LocationRecord:
    file_path: str
    basename: str
    creation_date: str | None
    modification_date: str | None
    latitude: float | None
    longitude: float | None
    location: str | None
    source: str


def _normalize_path(value: str) -> str:
    value = unicodedata.normalize("NFC", value.strip()).replace("\\", "/")
    return "/".join(part for part in value.split("/") if part not in {"", "."}).casefold()


def _column_index(cell_reference: str) -> int:
    match = _CELL_REF.match(cell_reference.upper())
    if not match:
        return 0
    value = 0
    for character in match.group(1):
        value = value * 26 + ord(character) - ord("A") + 1
    return value - 1


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > _MAX_XML_MEMBER_BYTES:
        raise ValueError(f"XLSX member exceeds metadata limit: {name}")
    return archive.read(info)


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(_read_member(archive, "xl/sharedStrings.xml"))
    except KeyError:
        return []
    tag = f"{{{_MAIN_NS}}}t"
    return ["".join(node.text or "" for node in item.iter(tag)) for item in root]


def _first_sheet_path(archive: zipfile.ZipFile) -> str:
    workbook = ElementTree.fromstring(_read_member(archive, "xl/workbook.xml"))
    sheet = workbook.find(f".//{{{_MAIN_NS}}}sheet")
    if sheet is None:
        raise ValueError("Location workbook has no worksheet")
    relationship_id = sheet.attrib.get(f"{{{_REL_NS}}}id")
    relationships = ElementTree.fromstring(_read_member(archive, "xl/_rels/workbook.xml.rels"))
    target = None
    for relationship in relationships.findall(f"{{{_PACKAGE_REL_NS}}}Relationship"):
        if relationship.attrib.get("Id") == relationship_id:
            target = relationship.attrib.get("Target")
            break
    if not target:
        raise ValueError("Location worksheet relationship is missing")
    target = posixpath.normpath(target.lstrip("/"))
    if not target.startswith("xl/"):
        target = posixpath.normpath(f"xl/{target}")
    if not target.startswith("xl/") or ".." in target.split("/"):
        raise ValueError("Unsafe location worksheet path")
    return target


def _uses_1904_dates(archive: zipfile.ZipFile) -> bool:
    workbook = ElementTree.fromstring(_read_member(archive, "xl/workbook.xml"))
    properties = workbook.find(f"{{{_MAIN_NS}}}workbookPr")
    return properties is not None and properties.attrib.get("date1904", "").casefold() in {"1", "true"}


def _cell_value(cell: ElementTree.Element, strings: list[str]) -> str | int | float | None:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(node.text or "" for node in cell.iter(f"{{{_MAIN_NS}}}t"))
    value_node = cell.find(f"{{{_MAIN_NS}}}v")
    if value_node is None or value_node.text is None:
        return None
    value = value_node.text
    if cell_type == "s":
        try:
            return strings[int(value)]
        except (IndexError, ValueError):
            return None
    if cell_type in {"str", "e"}:
        return value
    try:
        number = float(value)
        return int(number) if number.is_integer() else number
    except ValueError:
        return value


def _metadata_timestamp(value: str | int | float | None, date_1904: bool) -> str | None:
    if value in {None, ""}:
        return None
    if isinstance(value, (int, float)):
        epoch = datetime(1904, 1, 1) if date_1904 else datetime(1899, 12, 30)
        try:
            return (epoch + timedelta(seconds=round(float(value) * 86_400))).isoformat()
        except (OverflowError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return None
    return parsed.isoformat()


def _workbook_records(path: Path, max_rows: int) -> list[LocationRecord]:
    records: list[LocationRecord] = []
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) > 10_000:
            raise ValueError("Location workbook has too many archive members")
        strings = _shared_strings(archive)
        date_1904 = _uses_1904_dates(archive)
        worksheet = ElementTree.fromstring(_read_member(archive, _first_sheet_path(archive)))
    rows = worksheet.findall(f".//{{{_MAIN_NS}}}row")
    if not rows:
        return records
    if len(rows) - 1 > max_rows:
        raise ValueError("Location workbook exceeds metadata row limit")

    def row_values(row: ElementTree.Element) -> list[str | int | float | None]:
        values: list[str | int | float | None] = []
        for cell in row.findall(f"{{{_MAIN_NS}}}c"):
            index = _column_index(cell.attrib.get("r", "A1"))
            if index >= len(values):
                values.extend([None] * (index + 1 - len(values)))
            values[index] = _cell_value(cell, strings)
        return values

    headers = {str(value).strip().casefold(): index for index, value in enumerate(row_values(rows[0])) if value is not None}
    required = {"filepath"}
    if not required.issubset(headers):
        missing = ", ".join(sorted(required - headers.keys()))
        raise ValueError(f"Location workbook is missing columns: {missing}")

    def value_at(values: list, name: str):
        index = headers[name]
        return values[index] if index < len(values) else None

    def optional_value(values: list, name: str):
        index = headers.get(name)
        return values[index] if index is not None and index < len(values) else None

    for row in rows[1 : max_rows + 1]:
        values = row_values(row)
        raw_path = value_at(values, "filepath")
        if not raw_path:
            continue
        if str(raw_path).replace("\\", "/").endswith("/"):
            continue
        file_type_index = headers.get("filetype")
        if file_type_index is not None and file_type_index < len(values):
            if str(values[file_type_index]).strip().casefold() == "folder":
                continue
        normalized = _normalize_path(str(raw_path))
        if not normalized:
            continue
        latitude = optional_value(values, "latitude")
        longitude = optional_value(values, "longitude")
        location = optional_value(values, "location")
        records.append(
            LocationRecord(
                file_path=normalized,
                basename=normalized.rsplit("/", 1)[-1],
                creation_date=_metadata_timestamp(optional_value(values, "creation_date"), date_1904),
                modification_date=_metadata_timestamp(optional_value(values, "modification_date"), date_1904),
                latitude=float(latitude) if isinstance(latitude, (int, float)) else None,
                longitude=float(longitude) if isinstance(longitude, (int, float)) else None,
                location=str(location).strip() if location not in {None, ""} else None,
                source=path.name,
            )
        )
    return records


@lru_cache(maxsize=16)
def _load_records(
    workbook_specs: tuple[tuple[str, int, int, int, int, int], ...],
    max_rows: int,
) -> tuple[tuple[LocationRecord, ...], tuple[str, ...]]:
    records: list[LocationRecord] = []
    warnings: list[str] = []
    for raw_path, _size, _mtime_ns, _ctime_ns, _device, _inode in workbook_specs:
        path = Path(raw_path)
        try:
            records.extend(_workbook_records(path, max_rows))
        except (OSError, ValueError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
            warnings.append(f"Could not read location metadata workbook {path.name}: {str(exc).replace(str(path), path.name)}")
    return tuple(records), tuple(warnings)


def _resolve_configured_path(value: str | Path) -> Path:
    # Configured paths are relative to the caller's working directory.
    return Path(value).expanduser().resolve()


def lookup_location(
    file_path: Path,
    configured_files: tuple[str | Path, ...],
    max_rows: int,
) -> tuple[LocationRecord | None, list[str]]:
    resolved = [_resolve_configured_path(value) for value in configured_files]
    existing: list[tuple[str, int, int, int, int, int]] = []
    missing: list[Path] = []
    for path in resolved:
        try:
            stat = path.stat()
        except OSError:
            missing.append(path)
            continue
        if path.is_file():
            existing.append((str(path), stat.st_size, stat.st_mtime_ns,
                             stat.st_ctime_ns, stat.st_dev, stat.st_ino))

    warnings: list[str] = []
    if missing:
        from portable_file_parser.utils import relative_path
        warnings.append("Location metadata workbook not found: " + ", ".join(relative_path(path) for path in missing))
    if not existing:
        return None, warnings

    records, load_warnings = _load_records(tuple(existing), max_rows)
    warnings.extend(load_warnings)
    target = _normalize_path(file_path.resolve().as_posix())

    suffix_matches = [
        record
        for record in records
        if "/" in record.file_path and (target == record.file_path or target.endswith(f"/{record.file_path}"))
    ]
    if suffix_matches:
        longest = max(record.file_path.count("/") for record in suffix_matches)
        return _select_match(
            [record for record in suffix_matches if record.file_path.count("/") == longest],
            file_path,
            warnings,
            allow_equivalent_duplicates=True,
        )

    basename = file_path.name.casefold()
    basename_matches = [record for record in records if record.basename == basename]
    if basename_matches:
        return _select_match(basename_matches, file_path, warnings, allow_equivalent_duplicates=False)
    return None, warnings


def _select_match(
    matches: list[LocationRecord],
    file_path: Path,
    warnings: list[str],
    allow_equivalent_duplicates: bool,
) -> tuple[LocationRecord | None, list[str]]:
    if len(matches) == 1:
        return matches[0], warnings
    unique_values = {
        (
            record.creation_date,
            record.modification_date,
            record.latitude,
            record.longitude,
            record.location,
        )
        for record in matches
    }
    if allow_equivalent_duplicates and len(unique_values) == 1:
        return matches[0], warnings
    candidates = ", ".join(sorted({record.file_path for record in matches})[:5])
    warnings.append(f"Location metadata is ambiguous for {file_path.name}; candidates: {candidates}")
    return None, warnings
