"""Pure source-assertion diagnostics, never ownership or authorization."""
import json
import re


MAX_ENTITY_DOCUMENTS = 5000
MAX_ENTITY_MENTIONS = 10000
ROLES = frozenset({"from", "to", "cc", "bcc", "organizer", "attendee"})


def normalized(value):
    return " ".join(value.split()).casefold() if isinstance(value, str) else ""


def resolve_candidates(mentions, inputs, *, complete, unavailable=0, truncated=False):
    """Rank sender documents; preserve aliases/conflicts and all influence refs.

    A unique maximum is a candidate, not an inferred verified person. Missing
    roles cannot be reconstructed from annotation order or filenames.
    """
    senders, names, role_unknown = {}, {}, 0
    for mention in mentions:
        address = normalized(mention.get("address"))
        if not address or "@" not in address:
            role_unknown += 1
            continue
        role = mention.get("role")
        role = role if isinstance(role, str) else None
        if role not in ROLES:
            role_unknown += 1
        ref = {key: mention.get(key) for key in (
            "source_id", "document_id", "version", "path", "locator", "producer",
        )}
        ref["role"] = role if role in ROLES else None
        ref["address"] = address
        if role == "from":
            identity = (ref["source_id"], ref["document_id"], ref["version"])
            existing = senders.setdefault(address, {}).get(identity)
            if existing is None or json.dumps(ref, sort_keys=True) < json.dumps(existing, sort_keys=True):
                senders[address][identity] = ref
        name = normalized(mention.get("display"))
        if name:
            names.setdefault(name, {}).setdefault(address, {})[json.dumps(ref, sort_keys=True)] = ref
    aliases = []
    for name, addresses in sorted(names.items()):
        evidence = {}
        for refs in addresses.values():
            evidence.update(refs)
        aliases.append({
            "name": name, "addresses": sorted(addresses),
            "status": "ambiguous" if len(addresses) > 1 else "source_asserted",
            "evidence": [evidence[key] for key in sorted(evidence)],
        })
    counts = {address: len(refs) for address, refs in sorted(senders.items())}
    maximum = max(counts.values(), default=0)
    leaders = [address for address, count in counts.items() if count == maximum]
    complete = bool(complete and not unavailable and not truncated and not role_unknown)
    conflicts = any(alias["status"] == "ambiguous" for alias in aliases)
    status = ("incomplete" if not complete else
              "ambiguous" if conflicts or len(leaders) > 1 else
              "candidate" if leaders else "unknown")
    return {
        "status": status,
        "candidate": leaders[0] if status == "candidate" else None,
        "sender_counts": counts, "aliases": aliases,
        "sender_evidence": {address: sorted(refs.values(), key=lambda ref: json.dumps(ref, sort_keys=True))
                            for address, refs in sorted(senders.items())},
        "influential_inputs": sorted(inputs, key=lambda ref: json.dumps(ref, sort_keys=True)),
        "coverage": {"complete": complete, "unavailable": unavailable,
                     "truncated": truncated, "role_unknown": role_unknown,
                     "scope": "published documents in explicitly selected active source(s)",
                     "independent_of_display_filters": True},
        "unsupported_signals": ["visual_pet_or_family_recognition"],
        "authority": "Source-assertion candidate only; not verified ego, ownership, event attribution or a certificate. No configured owner is changed.",
    }


# ---------------------------------------------------------------------------
# Corpus-owner inference from declared deterministic signals.
#
# Families: ``email`` (most-sent account, above), ``signature`` (closing name in
# that account's sent mail), ``chat`` (speaker present in the most chat
# documents) and ``identity_document`` (labelled name fields inside a folder
# named ``Identity``). Filenames, recipients and attendees are never signals.
# Names are compatible when one normalized token set contains the other; any
# incompatible family leader makes the ego ambiguous. No thresholds are tuned.

MAX_ENTITY_TEXT_CHARS = 2 * 1024 * 1024
MAX_ENTITY_TEXT_TOTAL = 64 * 1024 * 1024
MAX_SUBJECT_EVIDENCE = 20
CHAT_LINE = re.compile(
    r"^\s*(?P<stamp>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)"
    r"\s+[-–|]\s+(?P<actor>[^:]{1,100}):\s*(?P<text>\S.{0,1000})$"
)
VALEDICTION = re.compile(
    r"^(?:best(?: regards| wishes)?|kind regards|warm regards|regards|many thanks|"
    r"thanks|thank you|sincerely|yours(?: truly| sincerely)?|cheers)\s*[,.!]?$",
    re.IGNORECASE,
)
_NAME_TOKEN = r"[^\W\d_]+(?:['.\-][^\W\d_]+)*\.?"
PERSON_NAME = re.compile(rf"{_NAME_TOKEN}(?: {_NAME_TOKEN}){{0,4}}")
IDENTITY_FIELD = re.compile(
    r"^\s*(?:full name|name|holder name|account holder|cardholder|name of holder)\s*:\s*(?P<value>.+?)\s*$",
    re.IGNORECASE,
)
PET_FIELD = re.compile(r"^\s*(?:pet name|pet|animal name)\s*:\s*(?P<value>.+?)\s*$", re.IGNORECASE)
FAMILIES = ("email", "signature", "chat", "identity_document")


def _person(value):
    value = " ".join(value.split()) if isinstance(value, str) else ""
    return normalized(value) if value and len(value) <= 80 and PERSON_NAME.fullmatch(value) else ""


def compatible(left, right):
    """Normalized token containment; ``alice`` ~ ``alice example``."""
    a, b = set(normalized(left).split()), set(normalized(right).split())
    return bool(a and b) and (a <= b or b <= a)


def text_signals(ref, text, *, sent_by=None, chat_pattern=None):
    """Extract source-linked identity signals from one current document text."""
    signals = []
    lines = (text or "").splitlines()
    parts = str(ref.get("path") or "").replace("\\", "/").split("/")[:-1]
    identity_folder = any(part.casefold() == "identity" for part in parts)

    def add(family, display, line_number, address=None):
        signals.append({**ref, "family": family, "name": _person(display),
                        "display": " ".join(display.split()), "address": address,
                        "locator": f"line:{line_number}"})

    pending = False
    signature_found = not sent_by
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if line.startswith(">"):
            continue
        if not signature_found:
            if pending and line:
                pending = False
                if _person(line):
                    add("signature", line, number, normalized(sent_by))
                    signature_found = True
                    continue
            if line == "--" or VALEDICTION.fullmatch(line):
                pending = True
                continue
        match = PET_FIELD.fullmatch(raw)
        if match and _person(match.group("value")):
            add("pet", match.group("value"), number)
            continue
        match = IDENTITY_FIELD.fullmatch(raw) if identity_folder else None
        if match and _person(match.group("value")):
            add("identity_document", match.group("value"), number)
    pattern = chat_pattern or CHAT_LINE
    speakers = {}
    for number, raw in enumerate(lines, 1):
        match = pattern.fullmatch(raw)
        if match is not None and _person(match.group("actor").strip()):
            speakers.setdefault(_person(match.group("actor").strip()), []).append(
                (number, match.group("actor").strip()))
    if sum(len(item) for item in speakers.values()) >= 2:
        for name, found in sorted(speakers.items()):
            add("chat", found[0][1], found[0][0])
    return {"signals": signals}


def _key(ref):
    return json.dumps(ref, sort_keys=True)


def _family(status, value, evidence, **extra):
    unique = {_key(ref): ref for ref in evidence}
    return {"status": status, "value": value,
            "evidence": [unique[key] for key in sorted(unique)], **extra}


def _leader(signals, family):
    """Name present in the most distinct documents; ties are uninformative."""
    documents, evidence = {}, []
    for signal in signals:
        if signal.get("family") == family and normalized(signal.get("name")):
            name = normalized(signal["name"])
            documents.setdefault(name, set()).add((signal.get("source_id"), signal.get("document_id")))
            evidence.append(signal)
    if not documents:
        return _family("absent", None, [])
    counts = {name: len(docs) for name, docs in sorted(documents.items())}
    top = max(counts.values())
    leaders = [name for name, count in counts.items() if count == top]
    if len(leaders) > 1:
        return _family("tied", None, evidence, document_counts=counts)
    return _family("candidate", leaders[0], evidence, document_counts=counts)


def _all_compatible(names):
    names = sorted(set(names))
    return all(compatible(a, b) for i, a in enumerate(names) for b in names[i + 1:])


def resolve_ego(email_report, signals, *, complete):
    """Combine independent families; conflicts are ambiguous, never guessed."""
    signals = [{**item, "name": normalized(item.get("name"))} for item in signals
               if isinstance(item, dict) and normalized(item.get("name"))]
    families, conflicts = {}, []
    address = email_report.get("candidate") if email_report.get("status") == "candidate" else None
    if address:
        names = sorted(alias["name"] for alias in email_report.get("aliases", [])
                       if address in alias.get("addresses", []))
        families["email"] = _family("candidate", address,
                                    email_report.get("sender_evidence", {}).get(address, []),
                                    names=names)
    elif email_report.get("status") == "ambiguous":
        families["email"] = _family("ambiguous", None, [], names=[])
        conflicts.append("email")
    else:
        families["email"] = _family("absent", None, [], names=[])
    signature = [item for item in signals if item["family"] == "signature"
                 and address and normalized(item.get("address")) == address]
    signature_names = sorted({item["name"] for item in signature})
    if not signature_names:
        families["signature"] = _family("absent", None, [])
    elif _all_compatible(signature_names):
        families["signature"] = _family("candidate", max(signature_names, key=len), signature)
    else:
        families["signature"] = _family("ambiguous", None, signature)
        conflicts.append("signature")
    families["chat"] = _leader(signals, "chat")
    identity = [item for item in signals if item["family"] == "identity_document"]
    identity_names = sorted({item["name"] for item in identity})
    if not identity_names:
        families["identity_document"] = _family("absent", None, [])
    elif _all_compatible(identity_names):
        families["identity_document"] = _family("candidate", max(identity_names, key=len), identity)
    else:
        families["identity_document"] = _family("ambiguous", None, identity)
        conflicts.append("identity_document")
    supporting = sorted(name for name, family in families.items() if family["status"] == "candidate")
    asserted = set(families["email"].get("names", [])) | {
        families[name]["value"] for name in supporting if name != "email"}
    if not _all_compatible(asserted):
        conflicts.append("cross_family_names")
    pets = sorted({item["name"] for item in signals if item["family"] == "pet"})
    if any(compatible(pet, name) for pet in pets for name in asserted):
        conflicts.append("pet_name_overlap")
    status = ("ambiguous" if conflicts else
              "incomplete" if not complete else
              "resolved" if len(supporting) >= 2 else
              "candidate" if supporting else "unknown")
    published = status in {"resolved", "candidate"}
    return {
        "status": status,
        "address": address if published else None,
        "names": sorted(asserted) if published else [],
        "supporting_families": supporting if status != "incomplete" else [],
        "families": families,
        "conflicts": sorted(set(conflicts)),
        "complete": bool(complete),
        "rule": "resolved needs >=2 compatible independent families; any incompatible leader, "
                "ambiguous family or pet-name overlap is ambiguous; filenames, recipients and "
                "attendees are not signals",
        "authority": "Deterministic ego inference only; never changes identity.owner, grants, "
                     "event subjects or certificates.",
    }


def known_people(email_report, signals):
    """Source-asserted person names bound to addresses (alias/signature)."""
    people = {}
    for alias in email_report.get("aliases", []):
        people.setdefault(alias["name"], set()).update(alias.get("addresses", []))
    for item in signals:
        if item.get("family") == "signature" and normalized(item.get("name")) and item.get("address"):
            people.setdefault(normalized(item["name"]), set()).add(normalized(item["address"]))
    return {name: sorted(addresses) for name, addresses in sorted(people.items())}


def classify_subjects(rows, ego, pet_signals, people, *, complete=True, unavailable=0, truncated=False):
    """Classify event ``subject_entity`` values as owner/other/pet/unresolved.

    Only a resolved ego can make a subject the owner or another person; explicit
    pet fields can mark a pet unless the name overlaps a person signal.
    """
    grouped = {}
    for row in rows:
        subject = normalized(row.get("subject"))
        if subject:
            ref = {key: row.get(key) for key in ("source_id", "document_id", "path", "locator", "kind", "producer")}
            grouped.setdefault(subject, {})[_key(ref)] = ref
    pets = {normalized(item.get("name")) for item in pet_signals if normalized(item.get("name"))}
    ego_names = set(ego.get("names") or [])
    ego_address = ego.get("address")
    person_names = set(people) | ego_names
    subjects = []
    for subject, refs in sorted(grouped.items()):
        if subject in pets:
            clash = any(compatible(subject, name) for name in person_names)
            label, reason = ("unresolved", "pet_person_overlap") if clash else ("pet", "explicit_pet_field")
        elif ego.get("status") != "resolved":
            label, reason = "unresolved", f"ego_{ego.get('status')}"
        elif subject in ego_names or subject == ego_address:
            label, reason = "owner", "matches_resolved_ego"
        elif any(compatible(subject, name) for name in ego_names):
            label, reason = "unresolved", "partial_ego_name"
        elif ego_address not in people.get(subject, [ego_address]) or (
                "@" in subject and any(subject in addresses for addresses in people.values())):
            label, reason = "other", "source_asserted_non_ego_person"
        else:
            label, reason = "unresolved", "unknown_person"
        evidence = [refs[key] for key in sorted(refs)]
        subjects.append({"subject": subject, "class": label, "reason": reason,
                         "evidence": evidence[:MAX_SUBJECT_EVIDENCE],
                         "evidence_count": len(evidence)})
    return {"subjects": subjects,
            "coverage": {"complete": bool(complete and not unavailable and not truncated),
                         "unavailable": unavailable, "truncated": truncated,
                         "scope": "event subject_entity values (chat speakers, single-actor CSV rows)"},
            "authority": "Diagnostic attribution only; stored event subjects and owner filters are unchanged."}
