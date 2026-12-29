"""The indexed text of a document, for parsing without a layout model."""


def read_native_text(run, source_id, path):
    """Read the opening text of a file, extracting it first if needed."""
    document = run.app.read_document(source_id, path, start_line=1, limit=10)
    promotion = {"state": "already_indexed", "source_id": source_id, "path": path}
    if not document.get("evidence"):
        promotion = run.app.escalate_document(source_id, path)
        document = run.app.read_document(source_id, path, start_line=1, limit=10)
    evidence = document.get("evidence", [])
    run.ledger.record(evidence)
    run.ledger.select(evidence)
    document["evidence"] = [run.ledger.wire_evidence(item) for item in evidence]
    document["promotion"] = promotion
    return document
