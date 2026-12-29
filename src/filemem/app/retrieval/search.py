"""Lexical search, evidence validation and retrieval."""

import os
import re
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.core.security import PREHASH_FAILED
from filemem.knowledge.policy.contracts import Evidence
from filemem.app.support import SearchView


class SearchUseCases:
    """Lexical search, evidence validation and retrieval."""

    def _validate_evidence(self, item: Evidence, *, validated=None, prehashed=None):
        """Validate every binding; optionally share hashes within one locked pass.

        The caller owns/discards the dictionary. Never retain it across policy
        execution, requests, output events or disclosure/publication gates.
        Only file signatures are retained, not contents or permissions.
        ``prehashed`` maps a path to ``(identity, digest)`` computed for this one
        pass just before the lock; an entry is consumed by one item and used only
        when the identity observed here is identical (requires ``validated``),
        never as a permission input. A recorded prehash failure fails closed.
        """
        source = self._source(item.source_id)
        if not self._allowed(Path(item.path), source):
            raise FileMemError("Evidence access was revoked.", "permission_denied", 4)
        self._validate_metadata_binding(item, validated=validated)
        if isinstance(item.locator, str) and item.locator.startswith("catalog:"):
            catalog_id = item.locator.removeprefix("catalog:")
            row = self.store.db.execute(
                "SELECT id, source_id, path FROM file_catalog WHERE id=?",
                (catalog_id,),
            ).fetchone()
            if row is None or row["source_id"] != item.source_id or row["path"] != item.path:
                raise FileMemError("Catalog evidence changed; search catalog again.", "stale_evidence", 1)
            try:
                current_path = Path(item.path)
                if self._signature_version(current_path) != item.version:
                    raise FileMemError("Catalog evidence changed on disk.", "stale_evidence", 1)
            except (OSError, UnicodeError, FileMemError) as exc:
                raise FileMemError("Catalog evidence is unavailable; re-index its source.", "stale_evidence", 1) from exc
            return
        row = self.store.db.execute(
            "SELECT c.text, d.version, d.path, c.start_line, c.end_line, c.locator FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id=? AND d.id=? AND d.source_id=?",
            (item.id, item.document_id, item.source_id),
        ).fetchone()
        if row is None or tuple(row) != (
            item.text,
            item.version,
            item.path,
            item.start_line,
            item.end_line,
            item.locator,
        ):
            raise FileMemError(
                f"Evidence for {Path(item.path).name} changed; search again.",
                "stale_evidence",
                1,
            )
        try:
            path = Path(item.path)
            key = (item.source_id, item.document_id, item.path, item.version)
            before = identity(safe_stat(path)) if validated is not None else None
            if validated is not None and key in validated:
                if before != validated[key] or not os.access(
                    path, os.R_OK, effective_ids=True
                ):
                    raise FileMemError("Evidence changed during validation.")
                return
            early = prehashed.pop(str(path), None) if prehashed and before is not None else None
            if early is not None and early[1] is PREHASH_FAILED:
                raise FileMemError("Evidence prehash failed.")
            current = early[1] if early is not None and early[0] == before else self._content_hash(path)
            if validated is not None and identity(safe_stat(path)) != before:
                raise FileMemError("Evidence changed during validation.")
        except (OSError, UnicodeError, FileMemError) as exc:
            raise FileMemError(
                f"Evidence for {Path(item.path).name} is unavailable; re-index its source.",
                "stale_evidence",
                1,
            ) from exc
        if current != item.version and self._signature_version(path) != item.version:
            raise FileMemError(
                f"Evidence for {Path(item.path).name} changed on disk; run filemem index.",
                "stale_evidence",
                1,
            )
        if validated is not None:
            validated[key] = before

    @staticmethod
    def _path_fts_fields(path):
        """Expand a source-relative path into stable discovery-only FTS fields."""
        value = str(path).replace("\\", "/")
        parts = [part for part in re.split(r"[/._-]+", value) if part]
        expanded = []
        for part in parts:
            expanded.extend(re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", part))
        for run in [token for token in expanded if len(token) == 8 and token.isdigit()]:
            try:
                if 1900 <= int(run[:4]) <= 2100:
                    date.fromisoformat(f"{run[:4]}-{run[4:6]}-{run[6:]}")
                    expanded.extend((run[:4], run[4:6], run[6:]))
            except ValueError:
                pass
        tokens = " ".join(dict.fromkeys([*parts, *expanded]))
        basename = value.rsplit("/", 1)[-1]
        return value, basename, tokens

    def _lexical(self, query, limit, source_id=None, path=None):
        # Reconcile databases created before the dedicated path lane existed.
        # This is deterministic and bounded by the number of indexed documents.
        missing_paths = self.store.db.execute(
            "SELECT id, path FROM documents "
            "WHERE id NOT IN (SELECT document_id FROM path_fts) LIMIT 10000"
        ).fetchall()
        for row in missing_paths:
            path_value, basename, components = self._path_fts_fields(row["path"])
            self.store.db.execute(
                "INSERT INTO path_fts(document_id, path, basename, components) VALUES(?,?,?,?)",
                (row["id"], path_value, basename, components),
            )
        words = list(dict.fromkeys(re.findall(r"\w+", query, re.UNICODE)))
        if not words:
            return []
        date_terms = set()
        date_phrases = []
        date_phrase_groups = []
        date_term_groups = []
        normalized_days = set()
        full_months = (
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        )
        month_names = {
            alias: index
            for index, month in enumerate(full_months, 1)
            for alias in (month, month[:3])
        }
        month_pattern = "(?:" + "|".join(
            alias for month in full_months for alias in (month, month[:3])
        ) + ")"

        def add_date(year, month, day):
            try:
                value = datetime(int(year), int(month), int(day))
            except (TypeError, ValueError):
                return
            key = value.strftime("%Y-%m-%d")
            if key in normalized_days or len(normalized_days) >= 14:
                return
            normalized_days.add(key)
            date_terms.update({value.strftime("%Y%m%d"), key})
            month_full = value.strftime("%B")
            month_short = value.strftime("%b")
            day_text = str(value.day)
            year_text = value.strftime("%Y")
            variants = (
                f'"{day_text} {month_full} {year_text}"',
                f'"{day_text} {month_short} {year_text}"',
                f'"{month_full} {day_text} {year_text}"',
                f'"{month_short} {day_text} {year_text}"',
            )
            date_phrases.extend(variants)
            date_phrase_groups.append(variants)
            date_term_groups.append((value.strftime("%Y%m%d"), key))

        # Include a bounded range written as two complete dates. Models often
        # restate an interval as "October 20 2025 to October 26 2025" rather
        # than preserving the compact month/day range from the user query.
        full_date_range = re.compile(
            r"\b(" + month_pattern + r")\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(\d{4})"
            r"\s+(?:to|through|until|[-–—])\s+"
            r"(" + month_pattern + r")\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(\d{4})\b",
            re.IGNORECASE,
        )
        for range_index, match in enumerate(full_date_range.finditer(query)):
            if range_index >= 4:
                break
            start_month, start_day, start_year, end_month, end_day, end_year = match.groups()
            try:
                start_date = datetime(
                    int(start_year), month_names[start_month.casefold()], int(start_day)
                )
                end_date = datetime(
                    int(end_year), month_names[end_month.casefold()], int(end_day)
                )
            except ValueError:
                continue
            span = (end_date - start_date).days
            if 0 <= span <= 13:
                for offset in range(span + 1):
                    value = start_date + timedelta(days=offset)
                    add_date(value.year, value.month, value.day)
            elif span > 13:
                add_date(start_date.year, start_date.month, start_date.day)
                add_date(end_date.year, end_date.month, end_date.day)

        # Expand a bounded human month/day range into the date forms commonly
        # present in calendars and dated notes. Without this, a question such
        # as "March 2–8, 2021" contributes isolated numbers to FTS and can
        # miss a record dated March 6 even though a single-day query works.
        for range_index, match in enumerate(re.finditer(
            r"\b(" + month_pattern + ")"
            + r"\s+(\d{1,2})(?:st|nd|rd|th)?\s*[-–—]\s*(\d{1,2})(?:st|nd|rd|th)?"
            + r"(?:,?\s+)(\d{4})\b",
            query,
            re.IGNORECASE,
        )):
            if range_index >= 4:
                break
            month_name, first_day, last_day, year = match.groups()
            month = month_names[month_name.casefold()]
            first_day, last_day = int(first_day), int(last_day)
            if 1 <= first_day <= last_day <= 31 and last_day - first_day <= 13:
                for day in range(first_day, last_day + 1):
                    add_date(year, month, day)
            elif 1 <= first_day <= 31 and 1 <= last_day <= 31:
                for day in (first_day, last_day):
                    add_date(year, month, day)
        # Models often enumerate a week as "Oct 20 21 22 ... 26 2025".
        # Interpret the bounded day list under the shared month/year, using the
        # same capped normalization path as explicit ranges and single dates.
        day_list_pattern = (
            r"\b(" + month_pattern + ")"
            + r"\s+((?:\d{1,2}(?:st|nd|rd|th)?\s+){1,13})"
            + r"(\d{1,2})(?:,?\s+)(\d{4})\b"
        )
        for match in re.finditer(day_list_pattern, query, re.IGNORECASE):
            month_name, earlier_days, last_day, year = match.groups()
            month = month_names[month_name.casefold()]
            for day in re.findall(r"\d{1,2}", earlier_days) + [last_day]:
                add_date(year, month, day)
        # A model may put the shared year before an enumerated day list, e.g.
        # "October 2025 20 21 22 ... 26". Also accept a compact range in that
        # order, optionally separated by the word "week".
        month_year_range_pattern = (
            r"\b(" + month_pattern + r")\s+(\d{4})\s+(?:(?:week|days?)\s+)?"
            r"(\d{1,2})(?:st|nd|rd|th)?\s*[-–—]\s*"
            r"(\d{1,2})(?:st|nd|rd|th)?\b"
        )
        for match in re.finditer(month_year_range_pattern, query, re.IGNORECASE):
            month_name, year, first_day, last_day = match.groups()
            month = month_names[month_name.casefold()]
            first_day, last_day = int(first_day), int(last_day)
            if 1 <= first_day <= last_day <= 31 and last_day - first_day <= 13:
                for day in range(first_day, last_day + 1):
                    add_date(year, month, day)
        month_year_day_list_pattern = (
            r"\b(" + month_pattern + r")\s+(\d{4})\s+"
            r"((?:\d{1,2}(?:st|nd|rd|th)?\s+){1,13})"
            r"(\d{1,2})(?:\b)"
        )
        for match in re.finditer(month_year_day_list_pattern, query, re.IGNORECASE):
            month_name, year, earlier_days, last_day = match.groups()
            month = month_names[month_name.casefold()]
            for day in re.findall(r"\d{1,2}", earlier_days) + [last_day]:
                add_date(year, month, day)
        # Search agents sometimes expand a week into repeated month/day tokens
        # while placing the year once near the start, e.g. "October 2025
        # October 20 21 ... 26". Also accept a query containing several
        # month/day pairs and one unambiguous shared year. Require at least two
        # pairs before inheriting that year so a generic month mention is not
        # silently treated as a dated interval.
        month_day_matches = list(re.finditer(
            r"\b(" + month_pattern + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
            r"(?:,?\s+(\d{4}))?\b",
            query,
            re.IGNORECASE,
        ))
        date_years = {match.group(3) for match in month_day_matches if match.group(3)}
        query_years = set(re.findall(r"\b(20\d{2})\b", query))
        if not date_years and len(query_years) == 1 and len(month_day_matches) >= 2:
            date_years = query_years
        if len(date_years) == 1 and len(month_day_matches) >= 2:
            shared_year = next(iter(date_years))
            for match in month_day_matches:
                month_name, day, year = match.groups()
                add_date(
                    year or shared_year,
                    month_names[month_name.casefold()],
                    day,
                )
        # Numeric dates are common in model-rewritten search queries. Treat
        # them as exact date routes so their month/day/year tokens do not become
        # noisy broad matches against unrelated financial filings.
        for match in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", query):
            month, day, year = match.groups()
            add_date(year, month, day)
        for match in re.finditer(
            r"\b(" + month_pattern + ")"
            + r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+)(\d{4})\b",
            query,
            re.IGNORECASE,
        ):
            month, day, year = match.groups()
            add_date(year, month_names[month.casefold()], day)
        for match in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", query):
            year, month, day = match.groups()
            add_date(year, month, day)
        # Reserve space for normalized dates; the original query can contain
        # enough prose tokens to otherwise crowd the useful date terms out.
        normalized_dates = [term for term in sorted(date_terms) if term not in words]
        if normalized_days:
            # Once a date has been expanded into exact phrases, ISO dates and
            # compact timestamps, bare month/day/year tokens become noisy OR
            # terms. They make long financial filings with incidental dates
            # outrank a short message whose header contains the requested day.
            # Keep those exact date routes, and let the broad fallback rank the
            # remaining semantic words.
            date_components = set()
            for day_key in normalized_days:
                value = datetime.strptime(day_key, "%Y-%m-%d")
                date_components.update({
                    value.strftime("%B").casefold(), value.strftime("%b").casefold(),
                    str(value.day), str(value.year),
                })
            words = [word for word in words if word.casefold() not in date_components]
            normalized_dates = [term for term in sorted(date_terms) if term not in words]
        semantic_words = words[:40]
        if normalized_dates:
            words = words[:max(1, 40 - len(normalized_dates))] + normalized_dates
        else:
            words = words[:40]
        terms = [f'"{word.replace(chr(34), chr(34) * 2)}"' for word in words]
        semantic_terms = [
            f'"{word.replace(chr(34), chr(34) * 2)}"'
            for word in semantic_words
        ]
        # Some calendar extractors retain compact timestamps as a single FTS
        # token (for example ``20251024T090000``). Match only the exact
        # eight-digit date prefix so a normalized day can find these entries.
        terms.extend(
            f'"{term}"*'
            for term in sorted(date_terms)
            if re.fullmatch(r"\d{8}", term)
        )
        # Prefer an exact multi-token phrase, while retaining a broad OR
        # fallback for natural questions whose words are not adjacent in the
        # source.  SQLite FTS ranks the phrase branch ahead of weaker matches.
        phrase = '"' + " ".join(
            word.replace(chr(34), chr(34) * 2) for word in semantic_words
        ) + '"'
        # Preserve consecutive title-case names as a separate exact phrase.
        # Natural-language questions rarely contain such runs except for
        # entities/document names; keeping this route separate prevents their
        # signal from being diluted by generic question words.
        named_phrases = re.findall(
            r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)+", query, re.UNICODE
        )
        named_terms = [
            '"' + " ".join(part.replace(chr(34), chr(34) * 2) for part in name.split()) + '"'
            for name in named_phrases[:4]
        ]
        phrase_routes = [phrase, *named_terms]
        if normalized_days and semantic_words:
            # Date-only discovery has its own bounded per-day lane below.
            # Let this broad lane rank by the query's non-date meaning so a
            # message that merely mentions a date cannot crowd calendars,
            # notes or task records out of a small top-k result.
            match = " OR ".join(f"({route})" for route in phrase_routes)
            if len(semantic_words) > 1:
                match += f" OR ({' OR '.join(semantic_terms)})"
        else:
            phrase_routes.extend(date_phrases)
            match = " OR ".join(f"({route})" for route in phrase_routes)
            if len(words) > 1:
                match += f" OR ({' OR '.join(terms)})"
        source_clause = " AND d.source_id=?" if source_id is not None else ""
        file_clause = " AND d.path=?" if path is not None else ""
        # A distinctive entity/document name is a strong discovery signal. Keep
        # it in a separate FTS lane so path matches are observable metadata, not
        # content support and not a second content index.
        # Uppercase acronyms can be highly discriminative identifiers even
        # when they are shorter than ordinary path tokens (for example NDA).
        # Keep that route separate from broad topical words such as "report"
        # and "project", whose path matches should remain a weaker boost.
        identifier_words = [
            word for word in semantic_words if re.fullmatch(r"[A-Z]{3,}", word)
        ][:8]
        identifier_path_query = " OR ".join(
            '"' + word.replace('"', '""') + '"' for word in identifier_words
        )
        path_words = [word.casefold() for word in semantic_words if len(word) >= 4][:8]
        path_query = " OR ".join('"' + word.replace('"', '""') + '"' for word in path_words)
        # Membership is a non-correlated IN so SQLite evaluates the path-FTS
        # match once per query, not once per matching content chunk. A
        # per-row EXISTS made every broad query scale with the full match
        # count while the application lock was held.
        path_order = ""
        if identifier_path_query:
            path_order += (
                "CASE WHEN d.id IN (SELECT document_id FROM path_fts "
                "WHERE path_fts MATCH ?) THEN -2000 ELSE 0 END,"
            )
        if path_query:
            path_order += (
                "CASE WHEN d.id IN (SELECT document_id FROM path_fts "
                "WHERE path_fts MATCH ?) THEN -1000 ELSE 0 END,"
            )
        sql = f"""
            SELECT c.id, d.source_id, c.document_id, d.version, d.path,
                   c.start_line, c.end_line, c.text, c.locator,
                   et.extractor AS extractor, bm25(chunk_fts) AS score
            FROM chunk_fts JOIN chunks c ON c.id=chunk_fts.id
            JOIN documents d ON d.id=c.document_id JOIN sources s ON s.id=d.source_id
            LEFT JOIN extracted_text et ON et.document_id=c.document_id
            WHERE chunk_fts MATCH ? AND s.active=1{source_clause}{file_clause}
              AND NOT EXISTS (
                  SELECT 1 FROM observations query_obs
                  WHERE query_obs.evidence_id=c.id AND query_obs.query_hash IS NOT NULL
              )
              ORDER BY {path_order} score, d.path, c.start_line, c.end_line, c.text, c.id LIMIT ?
        """
        path_params = tuple(
            query for query in (identifier_path_query, path_query) if query
        )
        scope_params = tuple(value for value in (source_id, path) if value is not None)
        params = (match, *scope_params, *path_params, 200)
        rows = []
        # A multi-day interval often makes one dense calendar file match every
        # date, pushing a one-day email or note outside the general BM25 pool.
        # Retrieve a small distinct-document lane per normalized day before
        # filling from the broad query. This remains lexical discovery: each hit
        # still passes the normal live-evidence checks and is not a completeness
        # certificate.
        date_lane_documents = set()
        # Date-only hits are useful coverage candidates but often include
        # incidental emails and long reports. Keep them as a minority of a
        # top-k result so the broad lexical route can contribute semantic and
        # structurally relevant documents too.
        # Keep at least two distinct documents from exact-date discovery even
        # for small top-k calls. A single multi-day calendar can match every
        # requested date and otherwise consume the whole date lane, hiding a
        # dated email or task record from the semantic fallback.
        date_lane_budget = max(2, min(8, (limit + 2) // 3))
        for day_index, variants in enumerate(date_phrase_groups[:14]):
            if len(date_lane_documents) >= date_lane_budget:
                break
            compact_day, iso_day = date_term_groups[day_index]
            day_routes = [*variants, f'"{compact_day}"*', f'"{iso_day}"']
            date_match = " OR ".join(f"({route})" for route in day_routes)
            date_params = (date_match, *scope_params, *path_params, 200)
            date_rows = self.store.db.execute(sql, date_params).fetchall()
            day_documents = set()
            for row in date_rows:
                if row["document_id"] in day_documents:
                    continue
                day_documents.add(row["document_id"])
                if row["document_id"] not in date_lane_documents:
                    rows.append(row)
                    date_lane_documents.add(row["document_id"])
                    # Interleave dates before taking another result from this
                    # day: otherwise an email plus an incidental dated file
                    # can consume a small lane before a calendar or later-day
                    # activity source is considered.
                    break
                if len(day_documents) >= 8:
                    break
        rows.extend(self.store.db.execute(sql, params).fetchall())
        results = []
        seen_evidence_ids = set()
        validated = {}
        base_memo = {}  # pass-local per-document producer lookup
        for row in rows:
            if row["id"] in seen_evidence_ids:
                continue
            seen_evidence_ids.add(row["id"])
            raw = dict(row)
            raw.pop("extractor", None)
            item = Evidence(**raw)
            producer = self.observation_memory.provenance(item, memo=base_memo)
            if producer is None or not producer["query_agnostic"]:
                continue
            item = replace(item, certifies=self.certification_for(item, producer["extractor"]))
            try:
                self._validate_evidence(item, validated=validated)
            except FileMemError:
                continue
            results.append(item)
            if len(results) == limit:
                break
        return results

    def search(self, query: str, limit: int = 5):
        with self.lock:
            trace = self._retrieve(query, limit)
            results = trace.hits
            return {
                "hits": [asdict(item) for item in results],
                "policy": getattr(
                    self.knowledge.retrieval,
                    "id",
                    type(self.knowledge.retrieval).__name__,
                ),
                "coverage": "Up to 200 lexical candidates, live-valid evidence only; layered indexing makes metadata searchable before text extraction.",
                "retrieval": {
                    "calls": trace.calls,
                    "candidate_budget_used": trace.candidates,
                    "observed_evidence": len(trace.lineage),
                },
            }

    def _retrieve(self, query, limit, knowledge=None, source_id=None, path=None):
        """Shared scoped retrieval boundary for search and agent tools; caller holds lock."""
        trace = (knowledge or self.knowledge).retrieve_with_trace(
            query, limit, SearchView(self, source_id, path)
        )
        # A fresh pass after policy execution: never reuse the lexical pass's
        # hashes across trusted extension code that may take time or mutate state.
        self._validate_evidence_batch(trace.lineage)
        # Pass-local: one provenance resolution per evidence id and one base
        # extractor lookup per document version, discarded on return.
        base_memo, resolved = {}, {}

        def producer_of(item):
            if item.id not in resolved:
                resolved[item.id] = self.observation_memory.provenance(item, memo=base_memo)
            return resolved[item.id]

        def attach(item):
            producer = producer_of(item)
            return replace(item, certifies=self.certification_for(
                item, producer["extractor"] if producer else "unknown",
                query_agnostic=producer["query_agnostic"] if producer else False))
        return replace(
            trace,
            hits=tuple(attach(item) for item in trace.hits
                       if (producer := producer_of(item)) is not None
                       and producer["query_agnostic"]),
            lineage=tuple(attach(item) for item in trace.lineage),
        )

    def _validate_evidence_batch(self, items):
        """Caller holds the policy lock; cache lifetime is only this call."""
        validated = {}
        for item in items:
            self._validate_evidence(item, validated=validated)
