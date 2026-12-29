"""Deterministic binding of claim-plan obligations to the question's explicit demands.

A plan is not adequate merely because it has as many obligations as the question has
numbered/bulleted requirements. Each listed requirement must bind to a *distinct*
obligation whose claim/scope text covers the requirement's own terms. This is lexical
and generic (no dataset vocabulary, no model call); it is a structural plan check, not
semantic support, and it does not infer requirements the user did not list.
"""

import json
import re

from filemem.claims.types import scope_fields


def scope_text(item):
    """Keep structured constraints in retrieval, verifier and support identity."""
    fields = scope_fields(item.get("evidence_scope"))
    known = {k: v for k, v in fields.items()
             if v is not None and not (k == "coverage" and v == "unknown")}
    return " ".join(filter(None, (item.get("scope") or "",
        json.dumps(known, ensure_ascii=False, sort_keys=True) if known else "")))


def question_requirements(question):
    items = requirement_items(question) or [str(question)]
    return [{"id": f"q{i + 1}", "text": text} for i, text in enumerate(items)]


def bind_plan(question, obligations):
    """Attach traceable requirement IDs; declared links still need lexical checks.

    Several atomic obligations may address one original requirement. This does
    not assert semantic atomicity or entailment of a question/answer pair.
    """
    requirements = question_requirements(question)
    known = {r["id"]: r for r in requirements}
    texts = [item["claim"] + " " + scope_text(item) for item in obligations]
    declared = [item.get("requirement_ids") for item in obligations]
    # Choose one distinct original requirement for each auto-linked atomic row.
    # Overlapping wording in two user items must not falsely make every row
    # compound. Explicit multi-item links remain visible and require a split.
    matching = bind_requirements([r["text"] for r in requirements], texts,
        [ids if ids is not None else list(known) for ids in declared], return_matches=True)
    assigned = {j: requirements[i]["id"] for i, j in matching.items()}
    for j, item in enumerate(obligations):
        supplied = item.get("requirement_ids")
        if supplied is not None and (not isinstance(supplied, list) or len(supplied) > 12
                or any(not isinstance(i, str) or i not in known for i in supplied)
                or len(set(supplied)) != len(supplied)):
            raise ValueError("requirement_ids must reference unique current question IDs. Current requirements: "
                             + ", ".join(known) + ". Multiple obligations may share q1 for an unlisted request.")
        matches = [r["id"] for r in requirements if not bind_requirements([r["text"]], [texts[j]])]
        item["requirement_ids"] = (supplied if supplied is not None else
            [assigned[j]] if j in assigned else matches[:1])
        item["requirement_check"] = {
            "method": "lexical_question_binding_not_semantic_proof",
            "unverified_ids": [i for i in item["requirement_ids"] if i not in matches],
            "atomicity": "not_semantically_verified",
            "split_required": len(item["requirement_ids"]) > 1,
        }
    return requirements

_ITEM = re.compile(r"(?m)^\s*(?:[-*]|\d{1,2}[.)])\s+(\S.*)$")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
# Closed generic function-word list: question scaffolding, never domain content.
_STOP = frozenset("""
the and for are was were with without from that this these those what which who whom whose when
where why how does did has have had its their his her our your not any all each both between
into onto than then them they there here also about over under per via can could should would
will shall may might must been being you please give list tell show state find explain describe
answer provide
""".split())
_STEM = 6


def requirement_items(question):
    """Text of each explicit list item; empty unless at least two (matches the count rule)."""
    items = [m.group(1).strip() for m in _ITEM.finditer(str(question or ""))]
    return items if len(items) >= 2 else []


def _terms(text):
    """(identifier stems, other content stems); identifiers are numbers and mid-sentence capitals."""
    identifiers, content = set(), set()
    first = True
    for token in _TOKEN.findall(str(text or "")):
        digit = any(ch.isdigit() for ch in token)
        if (len(token) >= 3 or digit) and token.casefold() not in _STOP:
            capital = token[0].isupper() and not first
            (identifiers if digit or capital else content).add(token.casefold()[:_STEM])
        first = False
    return identifiers, content


def _covers(requirement, obligation_stems):
    identifiers, content = requirement
    if not identifiers <= obligation_stems:
        return False
    terms = identifiers | content
    # At least half of the requirement's content terms must appear in the obligation.
    return not terms or 2 * len(terms & obligation_stems) >= len(terms)


def bind_requirements(requirements, obligation_texts, bindings=None, *, return_matches=False):
    """Indices of requirements left without a distinct covering obligation (maximum matching)."""
    reqs = [_terms(text) for text in requirements]
    stems = []
    for text in obligation_texts:
        identifiers, content = _terms(text)
        stems.append(identifiers | content)
    edges = [[j for j, have in enumerate(stems) if _covers(req, have)
              and (bindings is None or f"q{i + 1}" in bindings[j])]
             for i, req in enumerate(reqs)]
    owner = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(reqs)):
        augment(i, set())
    if return_matches:
        return {i: j for j, i in owner.items()}
    matched = set(owner.values())
    return [i for i in range(len(reqs)) if i not in matched]
