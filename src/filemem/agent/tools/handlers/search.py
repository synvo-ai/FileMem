"""Ranked text search, with navigation to sources that text cannot reach."""

import json
import re
from dataclasses import dataclass, replace

from filemem.agent.retrieval.catalog_probes import catalog_discovery_queries, catalog_discovery_terms
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.knowledge.evidence.query_preview import lexical_candidate_map, literal_match_candidates

_SEARCH_FIELDS = {"query", "source_id", "limit", "media_type", "candidate_type", "offset"}
_MAX_RESULTS = 20
_MAX_RESULTS_ON_PLANNED_TASKS = 8
_MAX_AGGREGATE_SEARCHES = 3
_GENERIC_TERMS = {
    "a", "an", "and", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "my", "of", "on", "or",
    "the", "to", "what", "when", "where", "which", "with",
    "you", "your", "usually",
}


def _words(text):
    return {token.casefold() for token in re.findall(r"[\w-]+", text, re.UNICODE)}


def _word_list(text):
    return [token.casefold() for token in re.findall(r"[^\W_]+", text, re.UNICODE)]


@dataclass
class SearchQuery:
    """The checked arguments of one search."""

    text: str
    source_id: str | None
    requested_limit: int
    limit: int
    media_type: str | None
    candidate_type: str | None
    offset: int

    @property
    def is_text_search(self):
        """False when the call pages media or document candidates instead."""
        return self.media_type is None and self.candidate_type is None


class SearchHandlers(RunService):
    """Ranked text search, with navigation to sources that text cannot reach."""

    def search(self, request):
        """Search indexed text and add bounded navigation hints to the hits."""
        query = self._parse(request)
        if self._should_inspect_candidates_first(query, request):
            return self._replay_navigation(query, request)
        self._account(query, request)
        trace = self.run.app._retrieve(query.text, query.limit, self.run.knowledge, query.source_id)
        self.run.ledger.record(trace.lineage)
        self._note_pattern_sources(query, trace)
        anchor_queries, anchor_hits = self._search_anchors(query)
        bundle = self.run.knowledge.assemble_context(
            query.text, self._fuse(anchor_hits, trace.hits, query.limit), [], [])
        self.run.ledger.select(bundle.evidence)
        wire_evidence = [self.run.ledger.wire_evidence(item) for item in bundle.evidence]
        result = {
            "candidate_map": lexical_candidate_map(trace.lineage, bundle.evidence, self.run._relative),
            "literal_match_candidates": literal_match_candidates(query.text, wire_evidence),
            "evidence": wire_evidence,
            "limit": query.limit,
            "requested_limit": query.requested_limit,
            "question_anchor_queries": anchor_queries,
            "omitted": bundle.omitted_evidence,
            "bundle_id": bundle.bundle_id,
            "bundle_coverage": bundle.coverage,
            "coverage_status": "partial",
            "coverage_scope": "bounded_top_k_lexical_hits",
            "coverage": (
                "Partial, bounded top-k lexical retrieval over currently indexed, "
                "live-valid text, scoped to the requested source when provided. "
                "This does not scan every source file or prove that all file "
                "contents are indexed. Empty results do not prove absence. "
                "Literal candidate previews are navigation only; inspect source "
                "evidence before making a claim."
            ),
        }
        self._add_dated_media(query, result)
        self._add_media_recovery(query, trace, anchor_queries, result)
        self._follow_related_names(query, bundle.evidence)
        candidates = self._add_catalog_candidates(query, anchor_queries, result)
        self._add_requested_page(query, result)
        self._add_artifact_families(bundle.evidence, candidates, result)
        self._note_named_source(result)
        return result

    def search_indexed_text(self, request):
        """The plain search of the older tool surface."""
        args = request.args
        if self.run.aggregate_question:
            if self.run.aggregate_search_calls >= _MAX_AGGREGATE_SEARCHES:
                self.run.aggregate_search_exhausted = True
                raise FileMemError(
                    "Aggregate search budget exhausted after three bounded searches; "
                    "use the current candidate evidence, deduplicate the entity set, "
                    "and answer with an explicit coverage limitation.",
                    "aggregate_search_budget",
                    1,
                )
            self.run.aggregate_search_calls += 1
        trace = self.run.app._retrieve(args["query"], args["limit"], self.run.knowledge)
        self.run.ledger.record(trace.lineage)
        bundle = self.run.knowledge.assemble_context(args["query"], list(trace.hits), [], [])
        self.run.ledger.select(bundle.evidence)
        return {
            "evidence": [self.run.ledger.wire_evidence(item) for item in bundle.evidence],
            "omitted": bundle.omitted_evidence,
            "bundle_id": bundle.bundle_id,
            "bundle_coverage": bundle.coverage,
            "coverage_status": "partial",
            "coverage_scope": "bounded_top_k_lexical_hits",
            "coverage": (
                "Partial, bounded top-k lexical retrieval over currently indexed, "
                "live-valid text only. This does not scan every source file or prove "
                "that all file contents are indexed. Empty results do not prove a "
                "file does not exist."
            ),
        }

    def _parse(self, request):
        try:
            args = json.loads(request.call.arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            raise FileMemError("search arguments must be a JSON object.", "invalid_tool", 2) from exc
        if isinstance(args, dict) and isinstance(args.get("question"), str):
            # `question` belongs to read, not search. The mistake is unambiguous,
            # so drop it and say so instead of spending a turn on a rejection.
            args.pop("question")
            request.call = replace(request.call, arguments=json.dumps(args, ensure_ascii=False))
            request.argument_notice = "search ignores `question`; only query ranks results."
        request.args = args
        unsupported = sorted(set(args) - _SEARCH_FIELDS) if isinstance(args, dict) else []
        if unsupported or not isinstance(args, dict):
            raise FileMemError(
                "search does not accept unsupported field(s): "
                + (", ".join(unsupported) if unsupported else "arguments must be an object")
                + ". Allowed fields are query, source_id, limit, media_type, candidate_type, offset; "
                "use analyze_set for path_prefix/extension filters.",
                "invalid_tool", 2,
            )
        text, source_id, limit = args.get("query"), args.get("source_id"), args.get("limit", 5)
        if (not isinstance(text, str) or not text.strip() or len(text) > 4000
                or (source_id is not None and not isinstance(source_id, str))
                or type(limit) is not int or limit < 1):
            raise FileMemError(
                "Use a query of 1–4000 characters, optional source_id, and limit 1–20.", "invalid_tool", 2)
        media_type, candidate_type = args.get("media_type"), args.get("candidate_type")
        offset = args.get("offset", 0)
        if (media_type not in (None, "image", "audio", "video")
                or candidate_type not in (None, "document")
                or (candidate_type is not None and media_type is not None)
                or type(offset) is not int or not 0 <= offset <= 20000
                or ("offset" in args and media_type is None and candidate_type is None)):
            raise FileMemError(
                "Candidate discovery accepts media_type image/audio/video or "
                "candidate_type=document, with offset 0–20000.",
                "invalid_tool", 2,
            )
        return SearchQuery(text, source_id, limit, limit, media_type, candidate_type, offset)

    def _should_inspect_candidates_first(self, query, request):
        """Whether repeated misses should send the model to non-text candidates."""
        if (not self.run.media_recovery_surfaced or self.run.question_anchor_content_read
                or not query.is_text_search
                or self.run.media_recovery.recovery_search_makes_progress(query.text)):
            return False
        if not self.run._advisory_gates_active():
            return True
        request.controller_notices.append(
            "Text searches have not matched the question's distinctive wording. "
            "If the answer may be in an image, audio, video or a long document, "
            "page candidates with media_type=image/audio/video or "
            "candidate_type=document and inspect one."
        )
        return False

    def _replay_navigation(self, query, request):
        """Return the candidate pages once more; refuse any search after that."""
        if self.run.media_recovery_replayed:
            raise FileMemError(
                "Repeated text searches did not match the question's distinctive wording. "
                "Use the metadata-only document/media candidate pages already returned, or "
                "request a specific image/audio/video page with media_type or a "
                "PDF/Office page with candidate_type=document and offset. "
                "Candidates are navigation hints; inspect the selected source before claims.",
                "media_discovery_required", 1,
            )
        pages = self.run.media_recovery.navigation_pages(query.source_id)
        self.run.media_recovery_replayed = True
        self.run.media_recovery.note_recovery_page(pages["modalities"], pages["documents"])
        request.deliver_directly = True
        return {
            "media_recovery": {
                "reason": "A text search was requested after two searches found no distinctive question anchor.",
                "instruction": (
                    "This text search was not run. Review the bounded document and "
                    "media candidates, then inspect a relevant source with its "
                    "recommended action. Page media with media_type or visual "
                    "documents with candidate_type=document and offset. Metadata "
                    "is navigation only, not content evidence."
                ),
                **pages,
            },
            "coverage": (
                "Compact metadata-only document/media navigation page; no candidate "
                "content was processed. Choose an inspectable candidate before further "
                "text search."
            ),
        }

    def _account(self, query, request):
        """Count this search and lower a limit that would crowd out other evidence."""
        if query.is_text_search:
            self.run.facade_text_search_count += 1
            self.run.facade_searched_tokens |= self.run.media_recovery.search_tokens(query.text)
        maximum = _MAX_RESULTS_ON_PLANNED_TASKS if self.run.plan.is_required() else _MAX_RESULTS
        query.limit = min(query.requested_limit, maximum)
        if not self.run.aggregate_question:
            return
        if self.run.aggregate_search_calls >= _MAX_AGGREGATE_SEARCHES:
            if not self.run._advisory_gates_active():
                self.run.aggregate_search_exhausted = True
                raise FileMemError("Aggregate search budget exhausted after three bounded searches; use current evidence.", "aggregate_search_budget", 1)
            request.controller_notices.append(
                "Several searches have run for this aggregate question; prefer "
                "analyze_set or reading the candidates already found."
            )
        self.run.aggregate_search_calls += 1

    def _note_pattern_sources(self, query, trace):
        """Remember hits that belong to a question about a recurring pattern."""
        if not self.run.profile.is_required():
            return
        if (_words(query.text) & _words(self.run.question)) - _GENERIC_TERMS:
            self.run.profile_search_refs.update(
                (item.source_id, relative) for item in trace.hits
                if (relative := self.run._relative(item))
            )

    def _search_anchors(self, query):
        """Search again for names and literals of the question that the query dropped.

        Only names and literals the user wrote create a duty to read an anchored
        source. The broader question probe is a recall aid: treating each of its
        hits as a named source would let an unrelated file block publication.
        """
        anchors = self.run.question_anchors
        literal_queries = anchors.literal_queries(query.text)
        name_queries = anchors.profile_queries(query.text)
        required_tokens = set().union(*(_words(phrase) for phrase in anchors.mandatory_name_phrases()))
        required = set(literal_queries) | {
            name for name in name_queries if _words(name) & required_tokens
        }
        queries = [*literal_queries, *name_queries]
        question_query = anchors.lexical_query(query.text)
        if question_query:
            queries.append(question_query)
        queries = list(dict.fromkeys(queries))[:2]
        ranked = []
        for anchor_query in queries:
            scored = self._score_anchor_hits(query, anchor_query)
            if scored and scored[0][0] >= 1 and anchor_query in required and self.run.profile.is_required():
                best = scored[0][2]
                relative = self.run._relative(best)
                if relative:
                    self.run.profile_question_anchor_refs.add((best.source_id, relative))
            ranked.extend(scored[:3])
        ranked.sort(key=lambda row: (-row[0], row[1], row[2].id))
        return queries, [item for _, _, item in ranked]

    def _score_anchor_hits(self, query, anchor_query):
        """Return (term overlap, rank, hit) for hits that contain an anchor term."""
        trace = self.run.app._retrieve(
            f"{anchor_query} {query.text}"[:4000],
            min(5, query.limit), self.run.knowledge, query.source_id,
        )
        self.run.ledger.record(trace.lineage)
        query_terms = {term for term in _words(query.text) if len(term) >= 4}
        anchor_terms = {term for term in _words(anchor_query) if len(term) >= 4}
        scored = []
        for rank, item in enumerate(trace.hits):
            text = str(item.text).casefold()
            searchable = self.run._relative(item).casefold() + " " + text
            if any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", searchable)
                   for term in anchor_terms):
                overlap = sum(term in text for term in query_terms | anchor_terms)
                scored.append((overlap, rank, item))
        return sorted(scored, key=lambda row: (-row[0], row[1]))

    @staticmethod
    def _fuse(anchor_hits, hits, limit):
        """Keep the primary ranking, reserving at most two places for anchors."""
        fused = {}
        for item in [*anchor_hits[:2], *hits]:
            if len(fused) >= limit:
                break
            fused.setdefault(item.id, item)
        return list(fused.values())

    def _add_dated_media(self, query, result):
        """List media recorded near a date in the query.

        A dated commitment is often kept in a photo or recording even when the
        text index has plausible calendar hits. Timestamps only navigate.
        """
        if not query.is_text_search or not self.run.app._candidate_query_dates(query.text):
            return
        dated = {}
        for modality in ("image", "audio", "video"):
            inventory = self.run.app.list_media_candidates(
                modality, query.source_id, 2, 0, query=query.text)
            if inventory.get("ranking") == "source_timestamp_proximity" and inventory["items"]:
                dated[modality] = self.run.media_recovery.candidate_page(inventory)
        if dated:
            result["date_ranked_media_candidates"] = dated
            result["date_media_instruction"] = (
                "This query names an explicit date. A small page of media files with "
                "nearby source timestamps is included as navigation because relevant "
                "commitments can be stored outside text documents. Inspect a plausible "
                "candidate with its recommended action before concluding from text alone. "
                "Timestamps and filenames are not evidence of media content, and this "
                "page is not exhaustive."
            )

    def _add_media_recovery(self, query, trace, anchor_queries, result):
        """After a second miss, list sources whose text may never have been indexed.

        Another paraphrase rarely helps once two searches found none of the
        question's distinctive terms.
        """
        if (not query.is_text_search or self.run.media_recovery_surfaced
                or self.run.question_anchor_content_read
                or self.run.facade_text_search_count < 2):
            return
        phrases = self.run.question_anchors.name_phrases(self.run.question) or anchor_queries
        # Anchor probes can pull a phrase from an otherwise irrelevant file, so
        # only the first two hits of the main ranking count as a match.
        found = _word_list(" ".join(
            self.run._relative(item) + " " + str(item.text) for item in trace.hits[:2]))
        sequences = [sequence for phrase in phrases if (sequence := _word_list(phrase))]
        matched = any(
            found[index:index + len(sequence)] == sequence
            for sequence in sequences
            for index in range(len(found) - len(sequence) + 1)
        )
        if not sequences or matched:
            return
        result["media_recovery"] = {
            "reason": "Two text searches returned no live evidence containing a distinctive original-question term.",
            "instruction": (
                "Review these bounded PDF/Office and media metadata candidates. "
                "Inspect a relevant candidate with its recommended_action; page "
                "documents with candidate_type=document and offset, or media with "
                "media_type and offset. Metadata alone cannot support content claims."
            ),
            **self.run.media_recovery.navigation_pages(query.source_id),
        }
        self.run.media_recovery_surfaced = True
        self.run.media_recovery.note_recovery_page(result["media_recovery"])

    def _follow_related_names(self, query, evidence):
        """Record which suggested related names this search followed, and where to."""
        query_tokens = _words(query.text)
        for term, origin in self.run.profile_navigation_candidates.items():
            tokens = {token for token in _words(term) if len(token) >= 4}
            if not query_tokens & tokens:
                continue
            self.run.profile_navigation_attempted_terms.add(term)
            matched = self.run.profile_navigation_search_refs.setdefault(term, set())
            for item in evidence:
                relative = self.run._relative(item)
                if not relative or (item.source_id, relative) == origin:
                    continue
                searchable = (str(item.text) + " " + relative).casefold()
                if any(token in searchable for token in tokens):
                    matched.add((item.source_id, relative))

    def _add_catalog_candidates(self, query, anchor_queries, result):
        """Offer files whose names match, including files without indexed text.

        An exact name lookup is followed by a few distinctive terms, because the
        words of a natural query need not be adjacent in a filename.
        """
        found = {}
        for catalog_query in catalog_discovery_queries(query.text, anchor_queries, limit=3):
            catalog = self.run.app.search_catalog(catalog_query, query.source_id, query.limit, 0)
            for item in catalog.get("items", []):
                found.setdefault((item["source_id"], item["path"]), item)
        terms = set(catalog_discovery_terms(query.text, anchor_queries))
        phrase = query.text.casefold()

        def rank(item):
            path = str(item["path"]).casefold()
            return -sum(term in path for term in terms), phrase not in path, path, item["source_id"]

        candidates = [
            {
                "source_id": item["source_id"],
                "path": item["path"],
                "extension": item.get("extension"),
                "status": item.get("status"),
                "matched_fields": item.get("matched_fields", []),
                "recommended_action": self.run.media_recovery.action_for_path(
                    item["path"], item.get("status")
                ),
            }
            for item in sorted(found.values(), key=rank)[:query.limit]
        ]
        if candidates:
            result["candidates"] = candidates
            result["coverage"] += " Catalog candidates are metadata-only and require read/promotion."
        return candidates

    def _add_requested_page(self, query, result):
        """Add the media or document page the call asked for explicitly."""
        recovery, size = self.run.media_recovery, min(query.limit, 8)
        if query.media_type is not None:
            page = recovery.candidate_page(self.run.app.list_media_candidates(
                query.media_type, query.source_id, size, query.offset, query=query.text))
            result["media_candidates"] = page["candidates"]
            result["media_candidate_coverage"] = page["coverage"]
        if query.candidate_type == "document":
            page = recovery.document_candidate_page(query.source_id, query.offset, size)
            result["document_candidates"] = page["candidates"]
            result["document_candidate_coverage"] = page["coverage"]

    def _add_artifact_families(self, evidence, candidates, result):
        """Group hits with other versions and formats that share a filename pattern."""
        paths_by_source = {}
        for item in evidence:
            relative = self.run._relative(item)
            if relative:
                paths_by_source.setdefault(item.source_id, []).append(relative)
        for item in candidates:
            paths_by_source.setdefault(item["source_id"], []).append(item["path"])
        wanted = self.run.media_recovery.requested_family_extensions(self.run.question)
        families = []
        for source_id, paths in sorted(paths_by_source.items()):
            for family in self.run.app.catalog_artifact_families(
                    source_id, list(dict.fromkeys(paths))[:8], limit=24):
                if wanted:
                    self._keep_requested_formats(family, wanted)
                if not family["members"]:
                    continue
                family["members"] = [
                    {
                        **member,
                        "recommended_action": self.run.media_recovery.action_for_path(
                            member["path"], member.get("status")
                        ),
                    }
                    for member in family["members"]
                ]
                families.append(family)
                if family.get("complete"):
                    self.run.profile_candidate_receipts.append({
                        "set_id": "artifact-family-" + family["family_id"],
                        "complete": True,
                        "exhaustive": True,
                        "profile_candidate_filter": True,
                        "member_refs": [
                            (source_id, member["path"]) for member in family["members"]
                        ],
                    })
        if families:
            result["artifact_families"] = families[:2]
            result["coverage"] += (
                " Structural filename families are complete only for their "
                "normalized path pattern; they are metadata candidates, not "
                "proof of semantic relevance. Read or promote members before use."
            )

    @staticmethod
    def _keep_requested_formats(family, wanted):
        def extension(member):
            return str(member.get("extension", "")).casefold()

        members = [member for member in family["members"] if extension(member) in wanted]
        family["structural_member_count"] = family["member_count"]
        family["excluded_member_count"] = family["member_count"] - len(members)
        family["requested_extensions"] = sorted(wanted)
        family["members"] = members
        family["member_count"] = len(members)
        family["extensions"] = sorted({extension(member) for member in members})
        family["complete"] = bool(family.get("complete") and members)
        family["coverage"] = (
            "Complete indexed filename family within the explicitly "
            "requested formats; other formats in the same structural "
            "family are excluded from this task scope."
            if family["complete"] else
            "No complete family members matched the explicitly requested formats."
        )

    def _note_named_source(self, result):
        """Remember the first hit whose filename contains a name in the question."""
        if self.run.question_anchor_candidate is not None:
            return
        names = [
            tokens for phrase in self.run.question_anchors.mandatory_name_phrases()
            if (tokens := {token.casefold() for token in re.findall(r"\w+", phrase)})
        ]
        for item in result["evidence"]:
            path, source_id = item.get("path"), item.get("source_id")
            if item.get("citable") is not True or not isinstance(path, str) or not isinstance(source_id, str):
                continue
            path_tokens = {
                token.casefold()
                for token in re.findall(r"\w+", path.replace("_", " ").replace("-", " "))
            }
            if any(tokens <= path_tokens for tokens in names):
                self.run.question_anchor_candidate = {"source_id": source_id, "path": path}
                return
