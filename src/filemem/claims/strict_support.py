"""Application-owned local publication over canonical source/computation bindings.

No lexical similarity score, model verdict, new corpus fact or semantic oracle.
"""
import hashlib
import re

from filemem.claims.ledger import locus
from filemem.knowledge.evidence.observations import _quote_key
from filemem.agent.planning.task_control import obligation_support_identity
from filemem.agent.planning.plan_demands import scope_text

POLICY = "deterministic_source_support_v1"
# Opt-in ``harness.strict_partial_synthesis=labelled`` display labels. The
# submitted wording is shown, never certified: it gets no support value that a
# consumer treats as verified, no obligation binding and no memory/observation.
SUBMITTED_LABEL = "Submitted claim (model-written, not verified against the source): "
EXCERPT_LABEL = "Supporting source excerpt: "
UNVERIFIED_SUPPORT = "submitted_claim_unverified"
LABELLED_NOTICE = ('Items marked "model-written, not verified" are the answering model\'s own '
                   "wording and are not source-verified findings.")


def _display(text):
    return text.translate(str.maketrans({"[": "［", "]": "］"}))


def _labels(claim):
    labels = "".join(f"[{ref['label']}]" for ref in claim["evidence"])
    return (" " + labels) if labels else ""


def _source_text(kind, item):
    # Application-attached workbook metadata is not spoken content.
    text = item.text
    while kind == "SPEECH" and text.startswith("[source file metadata]\n"):
        _, separator, text = text.partition("\n\n")
        if not separator:
            return ""
    return text


def literal_quote_items(claim, quote):
    """Source-bound literal candidates only; no assertion or scope approval."""
    if not isinstance(quote, str) or not quote.strip() or len(quote) > 1000:
        return []
    key = _quote_key(quote)
    if claim["claim_type"] == "SPEECH":
        # Preserve words/contractions and complete quantities, not a suffix
        # such as safe within unsafe or30 within130. This remains literal
        # transcript support, never semantic paraphrase approval.
        word = r"[\w'’\-]"
        number = r"[\w$€£¥.,%+\-:/@]"
        left = (r"(?<!" + (number if key[0].isdigit() else word) + ")"
                if key[0].isalnum() or key[0] == "_" else "")
        right = (r"(?!" + (number if key[-1].isdigit() else word) + ")"
                 if key[-1].isalnum() or key[-1] == "_" else "")
        pattern = re.compile(left + re.escape(key) + right)
        return [item for item in claim["items"]
                if pattern.search(_quote_key(_source_text(claim["claim_type"], item)))]
    return [item for item in claim["items"] if key in _quote_key(item.text)]


def verify(gate, claims, gaps):
    run = gate.run
    run.check(rehash=True)
    gaps = list(gaps)
    certificates, fragments = [], []
    labelled = run.settings.get("harness.strict_partial_synthesis", "off") == "labelled"
    shown_unverified = False
    for claim in claims:
        kind = claim["claim_type"]
        status = claim["assessment"]["status"]
        checked = False
        scope_match = None
        fragment = None
        submitted = None
        display_claim = claim
        if kind == "WORLD":
            gaps.append(gate.gap(claim, "parametric_classification_unverified"))
            continue
        if kind == "AGGREGATE" and status == "record_scoped":
            text = _display(claim["assessment"]["canonical_statement"])
            support = "deterministic_record_computation"
            scope_match = {"method": "deterministic_record_scope_only",
                           "question_scope_matches": False}
            gaps.append(gate.gap(claim, "semantic_scope_unverified"))
        elif status == "qualified_observation":
            text = claim["text"]
            support = "quoted_observation_unverified"
            gaps.append(gate.gap(claim, "unverified_observations"))
        elif kind in {"EXIST", "LOCATE"}:
            text = "Observed source path: " + "; ".join(
                _display(run._relative(item)) for item in claim["items"])
            support = "deterministic_path_observation"
            if _quote_key(claim["text"]) != _quote_key(text):
                gaps.append(gate.gap(claim, "submitted_assertion_not_verified"))
        else:
            quote = claim.get("quote")
            if quote is None and kind in {"META", "SPEECH"}:
                quote = claim["text"]
            matching_items = (literal_quote_items(claim, quote) if kind == "SPEECH" else
                              [item for item in claim["items"] if isinstance(quote, str) and quote.strip()
                               and _quote_key(quote) in _quote_key(item.text)])
            if not matching_items:
                if not labelled:
                    gaps.append(gate.gap(claim, "deterministic_support_unavailable"))
                    gate.add_hint(claim, "deterministic_support_unavailable")
                    continue
                # Labelled model wording only; no source excerpt is implied.
                submitted = claim["text"]
                text = SUBMITTED_LABEL + _display(submitted)
                support = UNVERIFIED_SUPPORT
                shown_unverified = True
                gaps.append(gate.gap(claim, "submitted_claim_unquoted"))
            else:
                matching = {run.labels[item.id] for item in matching_items}
                display_claim = {**claim, "evidence": [ref for ref in claim["evidence"]
                                                      if ref["label"] in matching]}
                checked = (not claim.get("_literal_only") and kind in {"TEXT-VERBATIM", "META", "SPEECH"}
                           and _quote_key(claim["text"]) == _quote_key(quote))
                text = _display(quote)
                support = "deterministic_exact_support" if checked else "quoted_observation_unverified"
                if not checked:
                    if labelled and not claim.get("_literal_only"):
                        submitted = claim["text"]
                        shown_unverified = True
                        fragment = (SUBMITTED_LABEL + _display(submitted) + _labels(claim)
                                    + "\n" + EXCERPT_LABEL + text + _labels(display_claim))
                    text = "Source excerpt (submitted assertion not verified): " + text
                    gaps.append(gate.gap(claim, "submitted_assertion_not_verified"))
        obligations = [o for o in run.obligations if checked
                       and o["claim_type"] == kind and not scope_text(o) and not o.get("set_id")
                       and _quote_key(o["claim"]) == _quote_key(claim["text"])
                       and {r["label"] for r in claim["evidence"]} <= set(o["support_labels"])
                       and (kind != "TEXT-VERBATIM" or isinstance(o.get("support_quote"), str)
                            and _quote_key(o["support_quote"]) == _quote_key(claim["quote"]))]
        certificate = {
            "claim": text, "claim_type": kind, "support": support,
            "supported_obligation_ids": [o["id"] for o in obligations],
            "obligation_bindings": {o["id"]: obligation_support_identity(o) for o in obligations},
            "evidence": display_claim["evidence"], "representation": claim["assessment"],
            "source_bindings": [{"source_id": e.source_id, "source_version": e.version,
                                 "locus": locus(e),
                                 "content_sha256": hashlib.sha256(e.text.encode()).hexdigest()}
                                for e in claim["items"]],
            "observations": [], "verifier_policy": POLICY,
            "semantic_support": "not_assessed", "verifier_model": None,
        }
        if scope_match is not None:
            certificate["scope_match"] = scope_match
        if submitted is not None:
            # Display-only record of the model's wording; never a support input.
            certificate["submitted_text"] = submitted
            certificate["submitted_text_status"] = "model_written_not_verified"
        certificates.append(certificate)
        fragments.append(fragment if fragment is not None else text + _labels(display_claim))
    gate.verified_task_claims = [c for c in certificates if c["support"] == "deterministic_exact_support"]
    gate.verified_set_claims = [c for c in certificates if c["claim_type"] == "AGGREGATE"
                                and c["support"] != UNVERIFIED_SUPPORT]
    rendered = "\n\n".join(fragments)
    pending = run.pending_obligations(rendered)
    if pending:
        gaps.append({"reason": "unresolved_obligations", "obligations": pending,
                     "next_action": "Keep unbound task scope unresolved; source presence is not semantic completion."})
    if run.plan_missing_requirements:
        gaps.append({"reason": "incomplete_task_coverage",
                     "missing_explicit_requirements": run.plan_missing_requirements})
    run.check(rehash=True)
    run.trace.append({"event": "deterministic_support_check", "policy": POLICY,
                      "claim_count": len(claims), "published_count": len(certificates),
                      "model_calls": 0, "semantic_entailment": "not_assessed",
                      **({"partial_synthesis": "labelled"} if labelled else {})})
    if not certificates:
        return {**gate.reject("deterministic_support_unavailable"), "gaps": gaps, "verifier": POLICY}
    if gaps:
        rendered = ("Partial answer — source-bound findings only; unresolved assertions or task scope remain.\n\n"
                    + (LABELLED_NOTICE + "\n\n" if shown_unverified else "")
                    + rendered + "\n\nNot established: " + "; ".join(dict.fromkeys(g["reason"] for g in gaps)) + ".")
    return {"status": "partial" if gaps else "admitted", "answer": rendered,
            "claims": certificates, "complete": not gaps, "gaps": gaps,
            **({"reason": "deterministic_support_partial"} if gaps else {}), "verifier": POLICY}
