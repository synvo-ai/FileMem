"""Structural checks and correction feedback for submitted claim ledgers."""

import copy
import json
import re
from filemem.knowledge.calibration.certification import CLAIM_TYPES
from filemem.claims import diagnostics as claim_diagnostics
from filemem.claims.ledger import (
    MAX_CLAIM_CHARACTERS,
)
from filemem.claims.ledger import locus, json_objects


class LedgerShapeChecks:
    """Structural checks and correction feedback for submitted claim ledgers."""

    def _ledger_text_issue(self, raw):
        """Why no usable ledger object was found; fixed codes only, no echoed text."""
        action = "Return one complete JSON object with keys outcome and claims, not prose or tool-call markup."
        if re.search(r"<\s*/?\s*(?:tool_call|function|parameter)\b", raw):
            detail = "tool_call_markup_not_executed"
        elif raw.count("{") > raw.count("}"):
            detail = "json_truncated_or_unbalanced"
            action = "The JSON object was cut off or unbalanced; return it complete, including the final closing brace."
        elif "{" not in raw:
            detail = "prose_without_json_object"
        else:
            try:
                json.loads(raw)
                detail = "duplicate_or_non_object_json"
                action = "Return a single JSON object without duplicate keys."
            except (ValueError, RecursionError):
                detail = "no_json_object_with_ledger_shape"
        found = next(iter(json_objects(raw)), None)
        if isinstance(found, dict):
            if found.get("outcome") == "answered":
                detail = "claims_array_required"
            elif found.get("outcome") not in {"answered", "insufficient"}:
                detail = "outcome_must_be_answered_or_insufficient"
        return [{"reason": "complete_json_claim_ledger_required", "detail": detail, "action": action}]

    def _claim_shape_issues(self, claim, index):
        """Mirror the structural checks of ``_adapt`` with fixed, content-free codes."""
        issues = []

        def issue(reason, **extra):
            issues.append({"claim_index": index, "reason": reason, **extra})

        unexpected = set(claim) - set(self._CLAIM_KEYS)
        if unexpected:
            issue("unexpected_claim_keys", count=len(unexpected), allowed=list(self._CLAIM_KEYS))
        missing = [key for key in ("text", "claim_type", "evidence") if key not in claim]
        if missing:
            issue("missing_claim_keys", keys=missing)
        text = claim.get("text")
        if "text" in claim and (not isinstance(text, str) or not text.strip()):
            issue("claim_text_must_be_nonempty_string")
        elif (isinstance(text, str) and re.search(r"\[\d+\]", text)
              and self._without_bound_citation_markers(claim) is None):
            issue("claim_text_contains_citation_marker",
                  action="Remove [n] markers from text; bind evidence only through the evidence array.")
        elif isinstance(text, str) and "\x00" in text:
            issue("claim_text_contains_nul")
        kind = claim.get("claim_type")
        if "claim_type" in claim and kind not in CLAIM_TYPES:
            issue("claim_type_invalid", allowed=list(CLAIM_TYPES))
        references = claim.get("evidence")
        if kind == "WORLD":
            if claim.get("basis") != "parametric" or references:
                issue("world_claim_requires_basis_parametric_and_empty_evidence")
        elif "basis" in claim:
            issue("basis_only_allowed_on_world_claims")
        elif isinstance(references, list):
            minimum = 0 if kind == "AGGREGATE" else 1
            if not minimum <= len(references) <= 12:
                issue("evidence_count_limit", minimum=minimum, maximum=12)
        seen = set()
        for ref_index, ref in enumerate(references[:12] if isinstance(references, list) else []):
            if not isinstance(ref, dict):
                issue("evidence_item_object_required", reference_index=ref_index)
                continue
            if set(ref) == {"quote"}:
                continue
            if set(ref) - {"label", "locus", "text", "quote"}:
                issue("unexpected_evidence_keys", reference_index=ref_index,
                      allowed=["label", "locus", "text", "quote"])
            if "label" not in ref:
                issue("evidence_label_required", reference_index=ref_index)
            elif (type(ref["label"]) is int and ref["label"] in seen
                  and set(ref) - {"label", "locus"}):
                issue("duplicate_evidence_label", reference_index=ref_index, label=ref["label"])
            elif type(ref["label"]) is int:
                seen.add(ref["label"])
            if any(key in ref and (not isinstance(ref[key], str) or len(ref[key]) > 2000)
                   for key in ("text", "quote")):
                issue("evidence_text_or_quote_limit", reference_index=ref_index, maximum=2000)
        quote = claim.get("quote")
        if "quote" in claim and (not isinstance(quote, str) or not quote.strip() or len(quote) > 1000):
            issue("claim_quote_must_be_1_to_1000_characters")
        if "set_id" in claim and kind != "AGGREGATE":
            issue("set_id_only_allowed_on_aggregate_claims")
        if "referent" in claim and (kind != "AGGREGATE" or not isinstance(claim["referent"], str)
                                    or not claim["referent"].strip() or len(claim["referent"]) > 200):
            issue("referent_only_for_aggregate_string_up_to_200")
        if "qualification" in claim and (claim["qualification"] != "indicative" or kind == "AGGREGATE"
                                         or not isinstance(references, list) or len(references) != 1
                                         or "set_id" in claim):
            issue("qualification_requires_indicative_single_evidence_non_aggregate")
        return issues

    def _submission_feedback(self, raw):
        """Known schema faults only; never validate support or repair a draft."""
        fallback = [{"reason": "complete_json_claim_ledger_required",
                     "action": "Return one complete JSON object, not prose or tool-call markup."}]
        if not isinstance(raw, str):
            return fallback
        if len(raw) > 32000:
            return [{**fallback[0], "detail": "response_over_32000_characters"}]
        submission = next((value for value in json_objects(raw)
                           if value.get("outcome") == "answered"
                           and isinstance(value.get("claims"), list)), None)
        if submission is None:
            return self._ledger_text_issue(raw)
        issues = []
        extra_keys = set(submission) - {"outcome", "claims", "conclusion"}
        if extra_keys:
            issues.append({"reason": "unexpected_top_level_keys", "count": len(extra_keys),
                           "allowed": ["outcome", "claims", "conclusion"]})
        claims = submission["claims"]
        if not 1 <= len(claims) <= 12:
            issues.append({"reason": "claim_count_limit", "minimum": 1, "maximum": 12})
        available = {self.run.labels[e.id]: e for e in self.run.evidence.values()}
        for index, claim in enumerate(claims[:12]):
            if not isinstance(claim, dict):
                issues.append({"claim_index": index, "reason": "claim_object_required"})
                continue
            text = claim.get("text")
            if isinstance(text, str) and len(text) > MAX_CLAIM_CHARACTERS:
                issues.append({"claim_index": index, "reason": "claim_text_limit",
                               "characters": len(text), "maximum": MAX_CLAIM_CHARACTERS})
            references = claim.get("evidence")
            if not isinstance(references, list):
                issues.append({"claim_index": index, "reason": "evidence_array_required"})
                continue
            for ref_index, ref in enumerate(references[:12]):
                if not isinstance(ref, dict) or "label" not in ref:
                    continue  # Legacy detached quotes still use the primary adapter.
                label = ref["label"]
                if isinstance(label, str):
                    spelled = re.fullmatch(r"\s*\[?\s*([1-9][0-9]{0,5})\s*\]?\s*", label)
                    label = int(spelled[1]) if spelled else label
                if type(label) is not int or label not in available:
                    reason = "unknown_evidence_label"
                elif "locus" in ref and not self._locus_matches(ref["locus"], available[label]):
                    reason = "locus_mismatch"
                else:
                    continue
                issue = {"claim_index": index, "reference_index": ref_index, "reason": reason}
                if type(label) is int and label in available:
                    issue["label"] = label
                    if reason == "locus_mismatch":
                        issue["expected_locus"] = locus(available[label])
                issues.append(issue)
            if not any(i.get("claim_index") == index for i in issues):
                issues.extend(self._claim_shape_issues(claim, index))
        return issues[:12] or [{"reason": "submission_schema_constraint",
                               "action": "Use allowed keys/types and exact current bindings within all schema limits."}]

    def _checked_siblings(self, submission):
        """After one correction, preserve valid claims; never repair bad evidence."""
        if (not isinstance(submission, dict) or not {"outcome", "claims"} <= set(submission)
                or set(submission) - {"outcome", "claims", "gaps", "coverage_notes", "notes", "conclusion"}
                or any(not isinstance(submission[key], str) or len(submission[key]) > 2000
                       for key in set(submission) & {"gaps", "coverage_notes", "notes", "conclusion"})
                or submission["outcome"] != "answered"
                or not isinstance(submission["claims"], list)
                or not 1 <= len(submission["claims"]) <= 12):
            return None
        valid, gaps, repairs = [], [], []
        if set(submission) & {"gaps", "coverage_notes", "notes"}:
            gaps.append({"reason": "unverified_submission_notes",
                         "next_action": "Model notes are not source evidence or a coverage certificate."})
        for index, claim in enumerate(submission["claims"]):
            self.ledger_repairs = []
            try:
                checked = self._adapt({"outcome": "answered", "claims": [copy.deepcopy(claim)]})
            except (ValueError, TypeError, KeyError, RecursionError):
                gaps.append({"claim_index": index, "reason": "invalid_claim_omitted"})
                continue
            for row in checked:
                row["index"] = index
            valid.extend(checked)
            repairs.extend({**repair, "claim_index": index} for repair in self.ledger_repairs)
        self.ledger_repairs = repairs
        if not gaps or not valid:
            return None
        self.partial_submission_gaps = gaps
        self.run.trace.append({"event": "claim_submission_partial", "kept_claims": len(valid),
                               "omitted_claims": len(gaps), "issues": gaps})
        return valid

    @staticmethod
    def _locus_matches(given, item):
        """Exact canonical locator, or an equivalently spelled one for the same item."""
        canonical = locus(item)
        return given == canonical or (
            isinstance(given, str) and len(given) <= 80
            and claim_diagnostics.locus_key(given) == claim_diagnostics.locus_key(canonical))

    @staticmethod
    def _without_bound_citation_markers(claim):
        """Claim text with redundant ``[n]`` markers removed, or None to leave it unchanged.

        Models often repeat their evidence labels inline ("... 30 days [3]").
        A marker is removed only when its number is one of the claim's own
        evidence labels, so it adds no binding the evidence array lacks. A
        marker naming any other label still fails the ledger, and the removal
        never changes which evidence supports the claim.
        """
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            return None
        markers = re.findall(r"\[(\d+)\]", claim["text"])
        if not markers or not isinstance(claim.get("evidence"), list):
            return None
        bound = set()
        for ref in claim["evidence"]:
            label = ref.get("label") if isinstance(ref, dict) else None
            if isinstance(label, str):
                spelled = re.fullmatch(r"\s*\[?\s*([1-9][0-9]{0,5})\s*\]?\s*", label)
                label = int(spelled[1]) if spelled else None
            if type(label) is int:
                bound.add(label)
        if any(int(number) not in bound for number in markers):
            return None
        text = re.sub(r"\s*\[\d+\]", "", claim["text"]).strip()
        return text or None
