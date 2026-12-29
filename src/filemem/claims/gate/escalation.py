"""One bounded escalation round for unsupported claims."""

import hashlib
import json
import math
import re
from dataclasses import replace
from filemem.errors import FileMemError
from filemem.knowledge.analysis.escalation import MeasuredCost
from filemem.knowledge.calibration.certification import unread_visual_pages
from filemem.agent.planning import task_control
from filemem.claims.types import importance
from filemem.agent.planning.plan_demands import scope_text
from filemem.claims.ledger import locus, scanned_pdf_pages, evidence_extractor


class SupportEscalation:
    """One bounded escalation round for unsupported claims."""

    def _escalate_once(self, claims, result=None, *, acquisition_only=False, after_noop=False):
        """Select one promotion in an existing progress-sensitive continuation.

        Exact producer reliability is only a source-level descriptive proxy.
        Unknown cells/costs use a separately labelled legacy heuristic policy;
        neither path is an action-success or factual-support certificate.
        """
        from filemem.knowledge.analysis.escalation import (
            ActionIdentity, ClaimOpportunity, EmpiricalProbability,
            ObservationAction, REPRESENTATION_RELIABILITY, SOURCE_RELIABILITY, UnmetClaim,
            normalize_bm25, rank_escalations,
        )
        from filemem.knowledge.analysis.task_demands import collect_demands, question_navigation
        from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES
        from filemem.providers.vision_gateway import vision_active

        audio_suffixes = {value[1:] for value in AUDIO_SUFFIXES}
        image_suffixes = {value[1:] for value in IMAGE_SUFFIXES}
        video_suffixes = {value[1:] for value in VIDEO_SUFFIXES}

        run = self.run
        if run.settings.get("harness.escalation_policy", "certified") == "never":
            # Escalation is disabled: offer and dispatch nothing; unmet claims stay unmet.
            return
        prior_mode = run.settings.get("harness.escalation_policy") == "cert_prior"
        remaining = run.budget_status()
        continuation = run.claim_continuations
        review_limit_reached = (run.settings["harness.claim_admissibility"] == "evidence_review"
                                and continuation >= 1)
        progress = frozenset(
            [("task", hashlib.sha256(run.question.encode()).hexdigest())]
            + [(item.id, item.version) for item in run.evidence.values()]
            + [("opened-document", value) for value in run.task_state.get("opened_documents", [])]
            + [("set-page:" + str(receipt.get("set_id")), str(receipt.get("offset")))
               for receipt in run.coverage_receipts if not receipt.get("superseded")]
        )
        if (run.finalizing or remaining.get("finalizing", False)
                or remaining["model_calls_remaining"] < ((2 if result is not None else 1) + int(self.model_review_enabled))
                or remaining["tool_calls_remaining"] < 1 or review_limit_reached
                or (not after_noop and self.escalation_round is not None and (
                    continuation <= self.escalation_round
                    or not progress - self.escalation_progress))):
            return
        milliseconds = max(0., (remaining["seconds_remaining"]
                               - remaining.get("finalization_reserve_seconds", 0)) * 1000)
        groups = {}
        unmet = {}
        pending_ids = {item["id"] for item in run.pending_obligations(
            result.get("answer") if result else None)}
        indexed_claims = [{**claim, "index": claim.get("index", index),
                           "text": claim.get("submitted_text", claim["text"])}
                          for index, claim in enumerate(claims)]
        demands = (*collect_demands(indexed_claims, run.obligations, pending_ids,
                                   result.get("gaps", []) if result else []),
                   *question_navigation(task_control.question_work(run)))
        available = {item.id: item for claim in claims for item in claim.get("items", [])}
        available.update(run.evidence)
        work = []
        for demand in demands:
            if acquisition_only and not demand.obligation_ids and "question_acquisition" not in demand.reasons:
                continue
            scoped = {}
            for obligation_id in demand.obligation_ids:
                obligation = next(o for o in run.obligations if o["id"] == obligation_id)
                scoped.setdefault(scope_text(obligation), []).append(obligation_id)
            # Exact text dedupe cannot erase distinct year/subject constraints.
            # Expand merged plan IDs back to their individual canonical scopes.
            variants = scoped.items() if scoped else [("", [])]
            for scope, obligation_ids in variants:
                bounded = replace(demand, obligation_ids=tuple(obligation_ids),
                    weight=max((importance(o.get("weight", 1.0)) for o in run.obligations
                                if o["id"] in obligation_ids), default=demand.weight))
                if obligation_ids:
                    # Dedupe unions labels; do not lend one scope's proposed
                    # support to a different scope when expanding it again.
                    bounded = replace(bounded, support_labels=tuple(sorted({
                        label for o in run.obligations if o["id"] in obligation_ids
                        for label in o.get("support_labels", [])})))
                if scope:
                    bounded = replace(bounded, id=demand.id + ":scope:" + hashlib.sha256(scope.encode()).hexdigest()[:16])
                self._demand_work(work, bounded, scope, available)

        def offer(item, claim, claim_id, action, target, extractor, representation,
                  tools, fallback_seconds, expected_calls=1, legacy_key=None):
            if action in {"caption_video_sparse", "caption_video_dense", "caption_video_query"}:
                try:
                    run.video_budget.check_pass(item.source_id, item.path, representation)
                except FileMemError as exc:
                    if exc.code == "video_inspection_budget":
                        return
                    raise
            target_locus = (f"attachment:{target['attachment']}" if isinstance(target, dict) and "attachment" in target
                            else f"page:{target}" if action == "inspect_image" and target is not None
                            else f"time:{target[0]:.3f}-{target[1]:.3f}s" if action in {"caption_video_query", "caption_video_dense"}
                            else "pages:" + ",".join(map(str, target[1])) if action == "parse_document" and isinstance(target, tuple)
                            else "document" if action in {"parse_document", "read", "transcribe_audio", "caption_video_sparse"} else locus(item))
            key = (item.source_id, item.version, str(item.path), target_locus, action)
            priority, latency = run.escalation.priority(
                item, claim["text"], tools, fallback_seconds,
                **({"expected_calls": expected_calls} if expected_calls != 1 else {}),
            )
            group = groups.setdefault(key, {
                "item": item, "action": action, "target": target,
                "extractor": extractor, "representation": representation,
                "tools": tools, "fallback_seconds": fallback_seconds,
                "expected_calls": expected_calls, "claims": {}, "legacy_keys": set(),
            })
            if legacy_key is not None:
                group["legacy_keys"].add(legacy_key)
            entry = group["claims"].setdefault(claim_id, {
                "claim": claim, "items": {}, "priority": priority, "latency": latency,
            })
            entry["items"][item.id] = item
            entry["priority"] = max(entry["priority"], priority)

        def offer_discovery(claim, action, arguments, identity):
            """Known scope only; discovery has no empirical support probability."""
            claim_id = claim["demand"].id
            key = (identity.scope, identity.source_id, identity.source_version,
                   identity.path, identity.locus, action, identity.query_hash)
            group = groups.setdefault(key, {
                "item": None, "action": action, "target": None, "identity": identity,
                "arguments": arguments, "extractor": None, "representation": identity.representation_id,
                "tools": set(), "fallback_seconds": .25 if action != "search" else .5,
                "expected_calls": 1, "claims": {}, "legacy_keys": set(),
            })
            group["claims"][claim_id] = {"claim": claim, "items": {},
                                         "priority": 1. / group["fallback_seconds"],
                                         "latency": None, "relevance": 1.}

        for claim in work:
            claim_id = claim["demand"].id
            # Application bounds proposed importance; it never grants support or budget.
            unmet[claim_id] = UnmetClaim(claim_id, claim["claim_type"], claim["demand"].weight)
            reasons = set(claim["demand"].reasons)
            pending_set = run.set_pages.pending_receipt()
            if (run.settings.get("harness.tool_surface") == "facade"
                    and pending_set is not None
                    and claim["demand"].set_id == pending_set.get("set_id")):
                sid = pending_set["set_id"]
                offer_discovery(claim, "analyze_set", {"set_id": sid}, ActionIdentity(
                    pending_set.get("source_id") or "", str(run.revision), sid,
                    f"offset:{pending_set['next_offset']}", "analyze_set", "set_page",
                    "application:existing-set-continuation:v1", scope="set"))
            if ((not claim["items"] and (claim["demand"].obligation_ids or "question_acquisition" in reasons))
                    or (claim["demand"].obligation_ids and not claim["demand"].support_labels)
                    or (not acquisition_only and reasons & {"support", "referent_scope", "coverage"})):
                query = claim["text"]
                offer_discovery(claim, "search", {"query": query, "limit": 5}, ActionIdentity(
                    "", str(run.revision), "", "authorized-index", "search", "indexed_candidates",
                    json.dumps(run.knowledge.describe(), sort_keys=True),
                    hashlib.sha256(query.encode()).hexdigest(), scope="workspace"))
            for item in claim["items"]:
                suffix = str(item.path).casefold().rsplit(".", 1)[-1]
                if (claim["demand"].obligation_ids or "question_acquisition" in reasons
                        or reasons & {"support", "referent_scope"}
                        or ("representation" in reasons and claim["claim_type"] in {"EVENT", "REFERENT"})):
                    opened = json.dumps([item.source_id, item.document_id]) in run.task_state.get("opened_documents", [])
                    if (not opened and suffix not in image_suffixes | video_suffixes | audio_suffixes
                            and item.start_line >= 1):
                        offer(item, claim, claim_id, "read", None, None, "indexed_text",
                              set(), .25, legacy_key=(item.id, "read"))
                if acquisition_only:
                    # Semantic uncertainty cannot authorize repeated perception.
                    # Only unread indexed content is offered in this path.
                    continue
                if (claim["claim_type"] == "SPEECH" and suffix in audio_suffixes
                        and run.settings.get("models.asr.backend") in {"api", "builtin"}
                        and evidence_extractor(run, item) != "builtin.asr.portable"):
                    offer(item, claim, claim_id, "transcribe_audio", None,
                          "builtin.asr.portable", "audio", set(), 30.,
                          legacy_key=(item.id, "transcribe_audio"))
                    continue
                if (claim["claim_type"] == "TEXT-VERBATIM"
                        and str(item.path).casefold().endswith(".pdf")
                        and scanned_pdf_pages(run, item)):
                    if run.settings.get("models.vision.backend") != "mineru":
                        # Native scan locators are safe page targets even when
                        # no embedded-image marker exists in the empty text.
                        for page in scanned_pdf_pages(run, item)[:12]:
                            offer(item, claim, claim_id, "inspect_image", page,
                                  "builtin.vision.inspect", "pdf_page_query",
                                  {"inspect_image", "pdf_visual", "pdf_query_visual"},
                                  3., legacy_key=(item.id, page))
                        continue
                    page_count = run.app.store.db.execute(
                        "SELECT COUNT(*) FROM evidence_units WHERE document_id=?",
                        (item.document_id,),
                    ).fetchone()[0]
                    expected_calls = max(1, min(128, int(page_count)))
                    offer(item, claim, claim_id, "parse_document", "mineru",
                          "builtin.mineru.portable", "document", {"portable_document"},
                          5.0 * expected_calls, expected_calls, (item.id, "mineru"))
                    continue
                office = suffix in {"docx", "pptx", "xlsx"}
                parser = "builtin.office_r2.mineru" if office else "builtin.mineru.portable"
                # PDF parse_document always sends pages to the MinerU endpoint,
                # so a configured endpoint suffices; Office R2 needs the backend.
                mineru_ready = (run.settings.get("models.vision.backend") == "mineru"
                                or (suffix == "pdf" and bool(run.settings.get("models.vision.base_url"))
                                    and vision_active(run.settings)))
                if (claim["claim_type"] == "NUMERIC-TABLE" and suffix in {"pdf", "docx", "pptx", "xlsx"}
                        and mineru_ready and evidence_extractor(run, item) != parser):
                    cited_pages = sorted({int(m[1]) for cited in claim["items"]
                                          if cited.source_id == item.source_id and cited.version == item.version
                                          for m in [re.fullmatch(r"page:(\d+)", locus(cited))] if m})
                    if suffix == "pdf" and cited_pages:
                        # R1 -> R2 on the cited table pages only (application page focus).
                        target = ("mineru", tuple(cited_pages[:8]))
                        expected_calls = len(target[1])
                    else:
                        page_count = run.app.store.db.execute(
                            "SELECT COUNT(*) FROM evidence_units WHERE document_id=?",
                            (item.document_id,),
                        ).fetchone()[0]
                        target, expected_calls = "mineru", max(1, min(128, int(page_count)))
                    offer(item, claim, claim_id, "parse_document", target,
                          parser, "document", {"portable_document"},
                          5.0 * expected_calls, expected_calls, (item.id, "mineru"))
                if claim["claim_type"] not in {"TEXT-VERBATIM", "NUMERIC-TABLE", "VISUAL-ATTR", "VISUAL-COMPARE"}:
                    continue
                if suffix in video_suffixes:
                    match = re.fullmatch(r"(?:time|segment):([0-9.]+)-([0-9.]+)s", locus(item))
                    if not match:
                        if run.settings.get("harness.tool_surface") == "facade":
                            offer(item, claim, claim_id, "caption_video_sparse", None,
                                  "builtin.vision.portable_video", "sparse", {"portable_vision"},
                                  64., legacy_key=(item.source_id, str(item.path), "sparse"))
                        continue
                    start, end = float(match[1]), float(match[2])
                    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                        continue
                    segment_key = f"video:{start:.3f}-{end:.3f}s"
                    if run.settings.get("harness.tool_surface") == "facade":
                        offer(item, claim, claim_id, "caption_video_dense", (start, end, 8, segment_key),
                              "builtin.vision.portable_video.dense", "dense", {"portable_vision"},
                              64., 8, (item.source_id, str(item.path), segment_key + ":dense"))
                    # R4 executor accepts one canonical 60-second segment only.
                    # A longer/cross-segment locus can still offer bounded R3.
                    if (end - start <= 60. + 1e-9
                            and math.floor(start / 60.) == math.floor((end - 1e-9) / 60.)):
                        offer(item, claim, claim_id, "caption_video_query", (start, end, 8, segment_key),
                              "builtin.vision.portable_video.query", "query", {"portable_vision"},
                              64., 8, (item.source_id, str(item.path), segment_key))
                    continue
                if suffix in image_suffixes:
                    offer(item, claim, claim_id, "inspect_image", None,
                          "builtin.vision.inspect", "image_query", {"inspect_image"},
                          4., legacy_key=(item.id, "inspect_image"))
                    continue
                if suffix == "eml" and re.fullmatch(r"mime:(?:\d+\.)*\d+", locus(item)):
                    row = run.app.store.db.execute(
                        "SELECT fields FROM evidence_units WHERE document_id=? AND locator=? LIMIT 1",
                        (item.document_id, locus(item)),
                    ).fetchone()
                    try:
                        fields = json.loads(row[0]) if row else {}
                    except (TypeError, ValueError):
                        fields = {}
                    if (isinstance(fields, dict) and fields.get("kind") == "attachment"
                            and isinstance(fields.get("media_type"), str)
                            and fields["media_type"].startswith("image/")):
                        offer(item, claim, claim_id, "inspect_image", {"attachment": locus(item)},
                              "builtin.vision.inspect", "attachment_query", {"inspect_image"},
                              4., legacy_key=(item.id, "attachment_query"))
                    continue
                pages = unread_visual_pages(item.text)
                native = re.fullmatch(r"page:(\d+)", locus(item))
                if native:
                    page = int(native[1])
                    matching = [candidate for candidate, _ in pages if candidate == page]
                    # Vector charts carry no embedded-image marker: under the
                    # prior policy, an uninspected page is a visual candidate.
                    visual_gap = (prior_mode and claim["claim_type"] in {"VISUAL-ATTR", "VISUAL-COMPARE"}
                                  and str(item.path).casefold().endswith(".pdf")
                                  and page not in run.visual_pages_seen.get(
                                      (item.source_id, str(item.path), item.version), {}).get("pages", ()))
                    if pages and not matching and not visual_gap:
                        continue
                    if visual_gap or (not pages and claim["claim_type"] == "NUMERIC-TABLE"
                            and str(item.path).casefold().endswith(".pdf")):
                        pass
                    elif not matching:
                        continue
                elif len(pages) == 1:
                    page = pages[0][0]
                else:
                    continue
                offer(item, claim, claim_id, "inspect_image", page,
                      "builtin.vision.inspect", "pdf_page_query",
                      {"inspect_image", "pdf_visual", "pdf_query_visual"},
                      3., legacy_key=(item.id, page))
        if acquisition_only:
            run.trace.append({"event": "pending_acquisition_check",
                              "candidate_actions": len(groups),
                              "semantic_support_granted": False})
        if not groups:
            return

        # Include only complete claim texts that fit the existing query bound.
        # A truncated-away claim cannot earn an expected-gain contribution.
        for group in groups.values():
            selected_claims, texts, used = {}, [], 0
            for claim_id, entry in sorted(group["claims"].items()):
                text = entry["claim"]["text"]
                if group["action"] not in {"parse_document", "transcribe_audio", "analyze_set", "caption_video_sparse", "caption_video_dense"} and used + len(text) + bool(texts) > 2000:
                    continue
                selected_claims[claim_id] = entry
                texts.append(text)
                used += len(text) + (1 if len(texts) > 1 else 0)
            group["claims"] = selected_claims
            group["question"] = "\n".join(texts)
            if group["action"] in {"inspect_image", "caption_video_query"}:
                from filemem.knowledge.evidence.observation_queries import query_dependency
                dependency = query_dependency(group["question"])
                group["question"] = dependency["effective_query"]

        # Source retrieval BM25 is lower-is-better; normalize within each claim's
        # candidate batch, then combine with bounded claim-token overlap.
        for claim_id in unmet:
            entries = [group["claims"][claim_id] for group in groups.values()
                       if claim_id in group["claims"] and group["item"] is not None]
            normalized = normalize_bm25(
                min(item.score for item in entry["items"].values()) for entry in entries
            )
            for entry, score in zip(entries, normalized):
                query_terms = {token.casefold() for token in re.findall(r"[\w-]+", entry["claim"]["text"])
                               if len(token) >= 3}
                overlap = max((len(query_terms & {
                    token.casefold() for token in re.findall(r"[\w-]+", f"{item.path} {item.text}")
                    if len(token) >= 3
                }) / len(query_terms) if query_terms else 0.)
                    for item in entry["items"].values())
                entry["relevance"] = (score + overlap) / 2

        actions, by_identity, producer_cache = [], {}, {}
        input_kinds = []
        for key, group in groups.items():
            item = group["item"]
            producer_key = (group["extractor"], group["representation"])
            if group["extractor"] is not None and producer_key not in producer_cache:
                fingerprint = run.observation_identity.run_fingerprint(*producer_key)
                producer_cache[producer_key] = run.observation_identity.producer_identity(*producer_key, fingerprint)
            producer = producer_cache.get(producer_key)
            conditioned = group["action"] not in {"parse_document", "transcribe_audio", "caption_video_sparse", "caption_video_dense"}
            identity = group.get("identity") or ActionIdentity(
                item.source_id, item.version, str(item.path), key[3], group["action"],
                group["representation"], (json.dumps(producer, sort_keys=True, separators=(",", ":"))
                                          if producer is not None else "application:indexed-read:v1"),
                hashlib.sha256(group["question"].encode()).hexdigest() if conditioned else "",
            )
            # Bind attempted actions to the full producer/query/locus identity.
            # A different focused query is a new action, not replay of a failed send.
            action_key = (hashlib.sha256(json.dumps(
                identity.__dict__, sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest(),)
            if action_key in self.escalation_actions:
                continue
            group["action_key"] = action_key
            opportunities = []
            for claim_id, entry in sorted(group["claims"].items()):
                reliability = run.app.certification_reliability_for(
                    item, group["extractor"], entry["claim"]["claim_type"],
                    producer_identity=producer, query_agnostic=not conditioned,
                ) if producer is not None else None
                probability = None
                if prior_mode:
                    probability = self._prior_probability(
                        group["extractor"] or (evidence_extractor(run, item) if item is not None else None),
                        entry["claim"]["claim_type"])
                elif reliability is not None and reliability.meets_sample_floor:
                    probability = EmpiricalProbability(
                        reliability.p_entailed, reliability.estimand,
                        json.dumps(reliability.identity, separators=(",", ":")),
                        reliability.n_independent_sources, reliability.p_entailed_ci,
                    )
                opportunities.append(ClaimOpportunity(claim_id, entry["relevance"], probability))
            group["call"] = self._action_call(group)
            measured_cost = run.action_costs.measure(group["call"])
            if prior_mode:
                measured_cost = self._estimated_cost(group["call"], group, measured_cost)
            # Zero is classified (trace) but, like unknown/proxy, is not a
            # rankable MeasuredCost.
            actions.append(ObservationAction(
                identity, tuple(opportunities),
                measured_cost if isinstance(measured_cost, MeasuredCost) else None))
            input_kinds.append(self._input_kinds(
                run, group, item, producer, conditioned, identity, measured_cost))
            by_identity[identity] = (key, group)
        decision = rank_escalations(
            tuple(unmet.values()), actions, remaining_budget=milliseconds,
            cost_metric="action_wall_ms",
            probability_estimand=REPRESENTATION_RELIABILITY if prior_mode else SOURCE_RELIABILITY,
        )
        run.trace.append({"event": "claim_escalation_ranking", **decision.receipt()})
        run.trace.append({"event": "claim_escalation_inputs", "actions": input_kinds,
                          "selected_count": 1 if decision.selected is not None else 0})
        selected = decision.selected
        if selected is None:
            # This is explicitly the legacy heuristic fallback, not calibrated
            # VOI. Preserve measured-time refusal and existing cost-class hints.
            fallback = []
            rejected = {entry.action.identity: entry for entry in decision.assessments}
            for identity, (key, group) in by_identity.items():
                # Exploration may fill unknown estimates, but cannot overrule
                # a known zero gain, incompatible estimand or exhausted budget.
                if any(reason != "cost_unavailable"
                       and not reason.startswith("probability_unavailable:")
                       for reason in rejected[identity].reasons):
                    continue
                if not any(reason == "cost_unavailable" or reason.startswith("probability_unavailable:")
                           for reason in rejected[identity].reasons):
                    continue
                if not group["claims"]:
                    continue
                candidate = rejected[identity].action
                if candidate.cost is not None and (candidate.cost.metric != "action_wall_ms"
                                                   or candidate.cost.total > milliseconds):
                    continue
                latency = max((entry["latency"] or 0) for entry in group["claims"].values())
                if latency and latency > milliseconds:
                    continue
                if not latency and group["fallback_seconds"] * 1000 > milliseconds:
                    continue
                priority = sum(entry["priority"] * entry["claim"]["demand"].weight
                               for entry in group["claims"].values())
                if not math.isfinite(priority) or priority <= 0:
                    continue
                fallback.append((-priority, identity))
            if not fallback:
                return
            identity = min(fallback)[1]
            selected = next(action for action in actions if action.identity == identity)
            run.trace.append({
                "event": "claim_escalation_fallback", "policy": "legacy_relevance_per_latency_or_cost_class",
                "reason": "no_complete_empirical_proxy_candidate", "selected": selected.identity.__dict__,
            })
        key, group = by_identity[selected.identity]
        # Mark before execution. A failed or interrupted operation is never replayed.
        self.escalation_round = continuation
        self.escalation_progress = progress
        self.escalation_actions.add(group["action_key"])
        if group["legacy_keys"]:
            self.escalated.add(next(iter(sorted(group["legacy_keys"]))))
        run.calls += 1
        call = group["call"]
        action = group["action"]
        before = set(run.evidence)
        if action == "parse_document" and isinstance(group["target"], tuple):
            # Application-owned page focus for this one controlled call; the
            # model-facing parse_document schema is unchanged.
            run.document_page_focus = {(group["item"].source_id, run._relative(group["item"])): list(group["target"][1])}
        run.tracing.event("escalate", "started", "escalate", round=continuation)
        try:
            run.checkpoint_automatic_action(call)
            with run.controller_scope():
                observed = run.execute(call)
            if isinstance(observed, dict) and "error" not in observed:
                self.last_action_completed = True
                bounded = observed
                if len(json.dumps(bounded, ensure_ascii=False)) > 12000:
                    bounded = {key: observed[key] for key in (
                        "result_ref", "next_cursor", "set_id", "offset", "next_offset",
                        "coverage", "coverage_status", "complete", "exhaustive", "count",
                    ) if key in observed}
                    bounded["delivery"] = "Bounded controller result metadata; reopen the stored result for omitted content."
                self.escalation_results.append({"operation": action, "result": bounded})
        except FileMemError as exc:
            if exc.code in {"state_changed", "stale_evidence", "cancelled", "permission_denied"}:
                raise
        finally:
            run.document_page_focus = {}
            run.tracing.event("escalate", "completed" if self.last_action_completed else "failed",
                          "escalate", round=continuation)
        self.escalated_evidence_ids.extend(evidence_id for evidence_id in run.evidence if evidence_id not in before)
        if action == "search":
            self.support_search_attempted = True
            self.support_evidence_ids.extend(eid for eid in run.evidence if eid not in before)
        return action
