"""Adaptive evidence acquisition for claims that lack support."""

import json
from pathlib import Path
import math
import re
from filemem.harness.contracts import ToolCall
from filemem.knowledge.analysis.escalation import MeasuredCost
from filemem.knowledge.evidence.observations import assess
from filemem.knowledge.calibration.certification import CLAIM_TYPES, CERTIFIED, INDICATIVE, levels
from filemem.claims.ledger import (
    MAX_CLAIM_CHARACTERS,
)
from filemem.claims.ledger import conclusion_text, locus, evidence_extractor, canonical_evidence


class AdaptiveSupport:
    """Adaptive evidence acquisition for claims that lack support."""

    def _adapt(self, submission):
        if not isinstance(submission, dict) or not submission:
            raise ValueError()
        if submission == {"outcome": "insufficient"}:
            return []
        if (not {"outcome", "claims"} <= set(submission)
                or set(submission) - {"outcome", "claims", "conclusion"}
                or submission["outcome"] != "answered"
                or conclusion_text(submission.get("conclusion", "")) is None):
            raise ValueError()
        claims = submission["claims"]
        if not isinstance(claims, list) or not 1 <= len(claims) <= 12:
            raise ValueError()
        available = {self.run.labels[e.id]: e for e in self.run.evidence.values()}
        for index, claim in enumerate(claims):
            stripped = self._without_bound_citation_markers(claim)
            if stripped is not None:
                claim["text"] = stripped
                self.ledger_repairs.append({"claim_index": index, "repair": "bound_citation_markers_removed"})
            if (not isinstance(claim, dict) or set(claim) - {"text", "claim_type", "evidence", "quote", "set_id", "basis", "qualification", "referent"}
                    or not {"text", "claim_type", "evidence"} <= set(claim)
                    or not isinstance(claim["text"], str) or not claim["text"].strip()
                    or len(claim["text"]) > MAX_CLAIM_CHARACTERS or "\x00" in claim["text"]
                    or re.search(r"\[\d+\]", claim["text"])
                    or claim["claim_type"] not in CLAIM_TYPES
                    or not isinstance(claim["evidence"], list)):
                raise ValueError()
            if claim["claim_type"] == "WORLD":
                if (self.run.settings["harness.claim_admissibility"] != "strict"
                        or claim.get("basis") != "parametric" or claim["evidence"]
                        or set(claim) & {"quote", "set_id", "qualification", "referent"}):
                    raise ValueError()
                claim.update(items=[], index=index, assessment={
                    "status": "parametric", "claim_type": "WORLD",
                    "semantic_support": "not_corpus_verified", "reasons": [],
                })
                continue
            if "referent" in claim and (claim["claim_type"] != "AGGREGATE"
                    or not isinstance(claim["referent"], str) or not claim["referent"].strip()
                    or len(claim["referent"]) > 200 or "\x00" in claim["referent"]):
                raise ValueError()
            minimum = 0 if claim["claim_type"] == "AGGREGATE" else 1
            if "basis" in claim or not minimum <= len(claim["evidence"]) <= 12:
                raise ValueError()
            qualified = "qualification" in claim
            if qualified and (self.run.settings["harness.claim_admissibility"] != "strict"
                              or claim["qualification"] != "indicative"
                              or claim["claim_type"] == "AGGREGATE"
                              or len(claim["evidence"]) != 1 or "set_id" in claim):
                raise ValueError()
            # Models sometimes serialize the required claim-level quote as a
            # quote-only item inside the evidence array. Normalize one such
            # duplicate into the canonical claim field; it is still checked for
            # exact containment below and never becomes an evidence binding.
            detached_quotes = [ref["quote"] for ref in claim["evidence"]
                               if isinstance(ref, dict) and set(ref) == {"quote"}]
            if detached_quotes:
                if (len(detached_quotes) != 1
                        or not isinstance(detached_quotes[0], str)
                        or not detached_quotes[0].strip()
                        or len(detached_quotes[0]) > 1000
                        or ("quote" in claim and claim["quote"] != detached_quotes[0])):
                    raise ValueError()
                claim.setdefault("quote", detached_quotes[0])
                claim["evidence"] = [ref for ref in claim["evidence"]
                                     if not (isinstance(ref, dict) and set(ref) == {"quote"})]
                if not 1 <= len(claim["evidence"]) <= 12:
                    raise ValueError()
            items, labels, kept = [], set(), []
            for ref_index, ref in enumerate(claim["evidence"]):
                if isinstance(ref, dict) and isinstance(ref.get("label"), str):
                    # A digit-only label ("3" or "[3]") names the same integer
                    # binding; coercion still resolves through run.labels below.
                    spelled = re.fullmatch(r"\s*\[?\s*([1-9][0-9]{0,5})\s*\]?\s*", ref["label"])
                    if spelled:
                        ref["label"] = int(spelled[1])
                        self.ledger_repairs.append(
                            {"claim_index": index, "reference_index": ref_index,
                             "repair": "label_spelling_normalized"})
                # Some models redundantly attach the supporting excerpt to a
                # reference even though the contract carries quote at claim
                # level. These bounded display fields are never used to resolve
                # evidence or assess support; canonical label/locus and the
                # claim-level quote remain authoritative.
                if (not isinstance(ref, dict)
                        or set(ref) - {"label", "locus", "text", "quote"}
                        or "label" not in ref
                        or type(ref["label"]) is not int
                        or any(key in ref and (not isinstance(ref[key], str) or len(ref[key]) > 2000)
                               for key in ("text", "quote"))):
                    raise ValueError()
                item = available.get(ref["label"])
                if (ref["label"] in labels and item is not None and set(ref) <= {"label", "locus"}
                        and ("locus" not in ref or self._locus_matches(ref["locus"], item))):
                    # A repeated plain binding to the same label adds nothing;
                    # drop it. A repeat carrying its own quote/text still fails.
                    self.ledger_repairs.append(
                        {"claim_index": index, "reference_index": ref_index,
                         "repair": "duplicate_label_dropped"})
                    continue
                metadata = (item is not None and item.start_line == item.end_line == 0
                            and claim["claim_type"] in {"META", "EXIST", "LOCATE"})
                if (item is None or (not metadata and (item.start_line < 1 or item.end_line < item.start_line))
                        or ref["label"] in labels
                        or ("locus" in ref and not self._locus_matches(ref["locus"], item))):
                    raise ValueError()
                # A missing locator is resolved from this run's canonical label,
                # and an equivalently spelled one (case/spacing/"line 3-5" vs
                # "lines:3-5") is replaced by the canonical form. A locator that
                # names a different range still fails; no fuzzy or cross-label repair.
                if "locus" in ref and ref["locus"] != locus(item):
                    self.ledger_repairs.append(
                        {"claim_index": index, "reference_index": ref_index,
                         "repair": "locus_spelling_normalized"})
                ref["locus"] = locus(item)
                labels.add(ref["label"])
                kept.append(ref)
                items.append(canonical_evidence(self.run, item))
            claim["evidence"] = kept
            claim["items"] = items
            claim["index"] = index
            if "set_id" in claim and claim["claim_type"] != "AGGREGATE":
                raise ValueError()
            if qualified:
                item = items[0]
                levels = self.run.app.certification_levels_for(
                    item, evidence_extractor(self.run, item),
                    producer_identity=self.run.observation_identities.get(item.id),
                    query_agnostic=self.run.observation_query_hashes.get(item.id) is None,
                )
                quote = claim.get("quote")
                valid = (levels.get(claim["claim_type"]) in {"certified", "indicative"}
                         and isinstance(quote, str) and 1 <= len(quote) <= 1000
                         and quote in item.text)
                claim["assessment"] = {
                    "status": "qualified_observation" if valid else "unmet",
                    "claim_type": claim["claim_type"], "semantic_support": "not_certified",
                    "reasons": [] if valid else ["indicative_observation_not_bound"],
                }
                claim["submitted_text"] = claim["text"]
                # Publish the exact located observation, never the model's
                # speculative assertion dressed in uncertainty words.
                display_quote = str(quote).translate(str.maketrans({"[": "［", "]": "］"}))
                claim["text"] = "Unverified source observation (not a certified finding): " + display_quote
            elif claim["claim_type"] == "AGGREGATE":
                from filemem.claims.set_claims import assess_set_claim
                claim["assessment"] = assess_set_claim(self.run, claim)
                if claim["assessment"]["status"] == "record_scoped":
                    claim["items"] = [canonical_evidence(self.run, self.run.evidence[item_id])
                                      for item_id in claim["assessment"]["operand_evidence_ids"]]
                    claim["submitted_text"] = claim["text"]
                    claim["text"] = claim["assessment"]["canonical_statement"]
            else:
                claim["assessment"] = assess(claim["claim_type"], items, claim.get("quote"))
                # A paraphrase is not a literal quotation. Only this explicitly
                # selected semantic route may defer missing-quote support to a
                # reviewer; capability and an explicitly supplied false quote
                # remain application-owned refusals.
                if (self.run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}
                        and claim["claim_type"] == "TEXT-VERBATIM"
                        and claim.get("quote") is None
                        and claim["assessment"]["reasons"] == ["missing_quote"]):
                    claim["assessment"] = {**claim["assessment"], "status": "representation_ready",
                                           "reasons": [], "quote_verified": False,
                                           "semantic_support": "pending_model_review"}
                if (self.run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}
                        and claim["claim_type"] == "SPEECH" and claim.get("quote") is not None):
                    from filemem.claims.strict_support import literal_quote_items
                    if not literal_quote_items(claim, claim["quote"]):
                        claim["assessment"] = {**claim["assessment"], "status": "unmet",
                                               "reasons": [*claim["assessment"]["reasons"], "quote_not_found"]}
        return claims

    def _demand_work(self, work, demand, scope, available):
        """Resolve demand references against current application-owned state."""
        run = self.run
        text = demand.text + ("\nRequested scope: " + scope if scope else "")
        items = {key: available[key] for key in demand.evidence_ids if key in available}
        items.update({item.id: item for item in run.evidence.values()
                      if run.labels.get(item.id) in demand.support_labels})
        # A demand that names a document keeps its acquisition on that document:
        # token overlap must not route it to another file's search hits.
        folded = text.casefold()
        named = {(item.source_id, run._relative(item)) for item in run.evidence.values()
                 if len(Path(str(item.path)).name) >= 5 and Path(str(item.path)).name.casefold() in folded}
        def in_named(item):
            return (item.source_id, run._relative(item)) in named
        if not items and (demand.obligation_ids or "question_acquisition" in demand.reasons):
            terms = {t.casefold() for t in re.findall(r"[\w-]+", text) if len(t) >= 3}
            pool = [item for item in run.evidence.values() if in_named(item)] or list(run.evidence.values())
            ranked = []
            for item in pool:
                observed = {t.casefold() for t in re.findall(r"[\w-]+", f"{item.path} {item.text}")
                            if len(t) >= 3}
                overlap = len(terms & observed)
                if overlap:
                    ranked.append((-overlap, item.source_id, str(item.path), item.id, item))
            items = {row[-1].id: row[-1] for row in sorted(ranked)[:12]}
        boundaries = [receipt for receipt in run.coverage_receipts
                      if demand.set_id and receipt.get("set_id") == demand.set_id
                      and not receipt.get("superseded")]
        members = {tuple(ref) for receipt in boundaries
                   for ref in receipt.get("member_refs", [])}
        if boundaries:
            items = {key: item for key, item in items.items()
                     if (item.source_id, run._relative(item)) in members}
        work.append({"text": text, "claim_type": demand.claim_type,
                     "items": list(items.values()), "assessment": {"status": "unmet"},
                     "demand": demand})

    def _acquired_progress(self):
        run = self.run
        return frozenset(
            [(item.id, item.version) for item in run.evidence.values()]
            + [("opened-document", value) for value in run.task_state.get("opened_documents", [])]
            + [("set-page:" + str(r.get("set_id")), str(r.get("offset")))
               for r in run.coverage_receipts if not r.get("superseded")])

    def _record_producer_outcome(self, claim, supported):
        for extractor in {evidence_extractor(self.run, item) for item in claim.get("items", [])}:
            counts = self.producer_outcomes.setdefault((extractor, claim["claim_type"]), [0, 0])
            counts[0 if supported else 1] += 1

    def _prior_probability(self, extractor, claim_type):
        """Cert-level prior for p(m, r, t), updated by this run's reviewer verdicts."""
        from filemem.knowledge.analysis.escalation import EmpiricalProbability, REPRESENTATION_RELIABILITY

        if extractor is None:
            ranks = {CERTIFIED: 2, INDICATIVE: 1}
            found = [levels(name).get(claim_type) for name in self.R1_TEXT_PRODUCERS]
            level = max(found, key=lambda value: ranks.get(value, 0))
            outcomes = [0, 0]
            for name in self.R1_TEXT_PRODUCERS:
                for index, value in enumerate(self.producer_outcomes.get((name, claim_type), (0, 0))):
                    outcomes[index] += value
            source = "r1_discovery"
        else:
            level = levels(extractor).get(claim_type)
            outcomes = self.producer_outcomes.get((extractor, claim_type), [0, 0])
            source = extractor
        mean = self.PRIOR_MEANS.get(level, self.PRIOR_ABSENT)
        supported, unsupported = outcomes
        total = self.PRIOR_STRENGTH + supported + unsupported
        value = (mean * self.PRIOR_STRENGTH + supported) / total
        return EmpiricalProbability(
            value, REPRESENTATION_RELIABILITY,
            f"cert_prior:{source}:{claim_type}:{level or 'absent'}:+{supported}/-{unsupported}",
            total)

    def _estimated_cost(self, call, group, measured):
        """Exact same-run timing, else this run's median for the tool, else the class prior."""
        if isinstance(measured, MeasuredCost):
            return measured
        latency = max((entry.get("latency") or 0 for entry in group.get("claims", {}).values()), default=0)
        if type(latency) in (int, float) and math.isfinite(latency) and latency > 0:
            return MeasuredCost(float(latency), "action_wall_ms", "observed_call_latency:" + call.name, 1)
        values = sorted(row["wall_ms"] for row in self.run.trace
                        if isinstance(row, dict) and row.get("tool") == call.name
                        and row.get("outcome") == "ok" and row.get("success") is True
                        and type(row.get("wall_ms")) in (int, float)
                        and math.isfinite(row["wall_ms"]) and row["wall_ms"] > 0)
        if values:
            middle = len(values) // 2
            median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
            return MeasuredCost(median, "action_wall_ms", "same_run_tool_median:" + call.name, len(values))
        return MeasuredCost(max(1., group["fallback_seconds"] * 1000), "action_wall_ms",
                            "cost_class_prior:" + group["action"], 1)

    def _escalate(self, claims, result=None, *, acquisition_only=False):
        """Do not mistake one unproductive action for exhaustion of all actions.

        Try only distinct unattempted actions inside the same charged budget;
        return on new source/read/page progress, refusal or exhausted candidates.
        No extra answering turn, failed-call retry or allowance is introduced.
        """
        completed = False
        after_noop = False
        self.last_round_operations = []
        while True:
            before_actions = len(self.escalation_actions)
            before = self._acquired_progress()
            self.last_action_completed = False
            operation = self._escalate_once(claims, result, acquisition_only=acquisition_only,
                                            after_noop=after_noop)
            if self.last_action_completed and operation:
                self.last_completed_operations.append(operation)
                self.last_round_operations.append(operation)
            completed |= self.last_action_completed
            self.last_action_completed = completed
            if (result is None or operation != "search" or len(self.escalation_actions) == before_actions
                    or self._acquired_progress() != before):
                return
            after_noop = True
            self.run.trace.append({"event": "acquisition_no_new_units",
                                   "next": "consider_unattempted_actions"})

    def _input_kinds(self, run, group, item, producer, conditioned, identity, cost):
        """Trace-only names of the reliability/cost inputs; never ranking values."""
        from filemem.knowledge.calibration.calibrated_policy import UNKNOWN_CELL, classify_cost

        cost_kind = classify_cost(cost, "action_wall_ms")
        if cost_kind == "unknown" and item is not None:
            proxy = run.action_costs.measure_vision(
                item.source_id, item.path, group["tools"], group["expected_calls"])
            if proxy is not None:
                cost_kind = "proxy"
        reliability = {}
        for claim_id, entry in sorted(group["claims"].items()):
            reliability[claim_id] = (
                run.app.cell_reliability_kind_for(
                    item, group["extractor"], entry["claim"]["claim_type"],
                    producer_identity=producer, query_agnostic=not conditioned)
                if producer is not None and item is not None else UNKNOWN_CELL)
        return {"identity": identity.__dict__, "cost_kind": cost_kind,
                "reliability_kinds": reliability}

    def _action_call(self, group):
        """Build exactly the controlled call used for costing and dispatch."""
        item, action, target = group["item"], group["action"], group["target"]
        if "arguments" in group:
            args = dict(group["arguments"])
        else:
            args = {"source_id": item.source_id, "path": self.run._relative(item)}
        if action in {"inspect_image", "caption_video_query", "read"}:
            args["question"] = group["question"]
        if action == "read" and self.run.settings.get("harness.tool_surface") != "facade":
            action = "read_documents"
            args["paths"] = [args.pop("path")]
        if action in {"caption_video_query", "caption_video_dense"}:
            args.update({"start": target[0], "end": target[1], "count": target[2]})
        elif target is not None and action == "inspect_image":
            if isinstance(target, dict) and "attachment" in target:
                args["attachment"] = target["attachment"]
            else:
                args["page"] = target
        return ToolCall("certification_escalation", action, json.dumps(args))
