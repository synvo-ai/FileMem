"""Transactional publication of one indexing layer."""

import json
from pathlib import Path
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import chunks, unit_boundaries, locator_for_line, native_fields
from filemem.core.security import within
from filemem.app.support import digest


def remove_documents(db, document_ids):
    """Delete documents with their chunks and search rows.

    The full-text tables have no index on the ids, so each statement reads the
    whole table: documents are removed in batches, not one by one.
    """
    for start in range(0, len(document_ids), 500):
        batch = document_ids[start:start + 500]
        marks = ",".join("?" * len(batch))
        for statement in (
            f"DELETE FROM path_fts WHERE document_id IN ({marks})",
            f"DELETE FROM chunk_fts WHERE id IN (SELECT id FROM chunks WHERE document_id IN ({marks}))",
            f"DELETE FROM chunks WHERE document_id IN ({marks})",
            f"DELETE FROM documents WHERE id IN ({marks})",
        ):
            db.execute(statement, batch)


def make_publisher(app, *, _promotion, allowed, check, issues, promotion_view, scoped, source, state):
    """Return the publication step; each call returns the number of documents it removed."""
    def publish(entries, documents, *, full_replace):
        removed = 0
        with app.lock:
            check()
            valid = set()
            metadata_validated = {}
            for entry in entries:
                try:
                    unchanged = allowed(Path(entry[2])) and identity(
                        safe_stat(Path(entry[2]))
                    ) == tuple(entry[3]["signature"]) and app._source_metadata_current(
                        entry[3], validated=metadata_validated)
                except OSError:
                    unchanged = False
                if unchanged:
                    valid.add(entry[2])
                else:
                    entry[4:] = ["failed", "changed_before_publication"]
                    issues.append({"path": entry[2], "reason": entry[5]})
            published = [d for d in documents if d[0] in valid]
            with (app._representation_write(*_promotion) if _promotion else app.store.db):
                if full_replace:
                    if scoped is None:
                        app.store.db.execute(
                            "DELETE FROM file_catalog WHERE source_id=?",
                            (source["id"],),
                        )
                        old = [
                            r[0]
                            for r in app.store.db.execute(
                                "SELECT id FROM documents WHERE source_id=?",
                                (source["id"],),
                            )
                        ]
                        app.store.db.execute(
                            "DELETE FROM observation_manifests WHERE source_id=?",
                            (source["id"],),
                        )
                        remove_documents(app.store.db, old)
                    else:
                        keep, replaced = set(valid), []
                        existing = app.store.db.execute(
                            "SELECT path FROM file_catalog WHERE source_id=?",
                            (source["id"],),
                        ).fetchall()
                        for row in existing:
                            existing_path = Path(row["path"])
                            if not any(
                                within(existing_path, target)
                                for target in scoped
                            ):
                                continue
                            app.store.db.execute(
                                "DELETE FROM file_catalog WHERE source_id=? AND path=?",
                                (source["id"], row["path"]),
                            )
                            document = app.store.db.execute(
                                "SELECT id FROM documents WHERE source_id=? AND path=?",
                                (source["id"], row["path"]),
                            ).fetchone()
                            if document is not None:
                                app.store.db.execute(
                                    "DELETE FROM observation_manifests WHERE source_id=? AND path=?",
                                    (source["id"], row["path"]),
                                )
                                replaced.append(document["id"])
                            if row["path"] not in keep:
                                removed += 1
                        remove_documents(app.store.db, replaced)
                else:
                    replaced = []
                    for entry in entries:
                        document = app.store.db.execute(
                            "SELECT id FROM documents WHERE source_id=? AND path=?",
                            (source["id"], entry[2]),
                        ).fetchone()
                        if document is None:
                            continue
                        app.store.db.execute(
                            "DELETE FROM observation_manifests WHERE source_id=? AND path=?",
                            (source["id"], entry[2]),
                        )
                        replaced.append(document["id"])
                    remove_documents(app.store.db, replaced)
                app.store.db.executemany(
                    "INSERT OR REPLACE INTO file_catalog VALUES(?, ?, ?, ?, ?, ?)",
                    [
                        (e[0], e[1], e[2], json.dumps(e[3]), e[4], e[5])
                        for e in entries
                    ],
                )
                for path, version, extraction, level in published:
                    document_id = digest(source["id"] + path)
                    app.store.db.execute(
                        "INSERT INTO documents VALUES(?, ?, ?, ?, ?)",
                        (document_id, source["id"], path, version, level),
                    )
                    path_value, basename, components = app._path_fts_fields(path)
                    app.store.db.execute(
                        "INSERT INTO path_fts(document_id, path, basename, components) VALUES(?,?,?,?)",
                        (document_id, path_value, basename, components),
                    )
                    app.store.db.execute(
                        "INSERT INTO extracted_text VALUES(?, ?, ?, ?, ?, ?, ?)",
                        (
                            document_id,
                            version,
                            extraction.extractor,
                            extraction.extractor_version,
                            extraction.media_type,
                            extraction.locator_kind,
                            extraction.text,
                        ),
                    )
                    native_segments = extraction.segments
                    if (
                        not native_segments
                        and extraction.extractor != "builtin.metadata"
                        and extraction.text.strip()
                    ):
                        line_count = len(extraction.text.splitlines())
                        native_segments = (
                            {
                                "locator": f"line:1-{line_count}",
                                "text": extraction.text,
                            },
                        )
                    app.store.db.executemany(
                        "INSERT INTO evidence_units VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (
                                digest(f"{document_id}:{version}:{ordinal}:{segment.get('locator', '')}"),
                                document_id,
                                version,
                                ordinal,
                                extraction.locator_kind,
                                str(segment.get("locator") or f"unit:{ordinal}"),
                                str(segment.get("text") or ""),
                                json.dumps(
                                    {
                                        **native_fields(
                                            str(segment.get("locator") or f"unit:{ordinal}")
                                        ),
                                        **{
                                            key: value
                                            for key, value in segment.items()
                                            if key not in {"locator", "text"}
                                        },
                                    },
                                    ensure_ascii=False,
                                ),
                                extraction.extractor,
                                extraction.extractor_version,
                                json.dumps(list(extraction.warnings), ensure_ascii=False),
                            )
                            for ordinal, segment in enumerate(native_segments)
                        ],
                    )
                    for offset, piece, start, end, chunk in chunks(
                        extraction.text, unit_boundaries(extraction.segments)
                    ):
                        chunk_id = digest(
                            f"{document_id}:{version}:{offset}:{piece}"
                        )
                        app.store.db.execute(
                            "INSERT INTO chunks VALUES(?, ?, ?, ?, ?, ?)",
                            (
                                chunk_id,
                                document_id,
                                start,
                                end,
                                chunk,
                                locator_for_line(
                                    extraction.segments, start
                                ),
                            ),
                        )
                        app.store.db.execute(
                            "INSERT INTO chunk_fts VALUES(?, ?)",
                            (chunk_id, chunk),
                        )
                    app.store.db.execute(
                        "INSERT INTO extraction_details VALUES(?, ?)",
                        (
                            document_id,
                            json.dumps(
                                {
                                    "segments": extraction.segments,
                                    "annotations": extraction.annotations,
                                    "warnings": extraction.warnings,
                                    "notices": extraction.notices,
                                    "level": level,
                                }
                            ),
                        ),
                    )
                if _promotion is None:
                    app._changed()
            state["revision"] = app.store.revision()
            if promotion_view is not None:
                promotion_view.accept_own_publication()
        return removed

    return publish
