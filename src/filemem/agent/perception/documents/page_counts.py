"""Adding up what the vision model counted on single PDF pages."""

from filemem.agent.service import RunService
from filemem.claims.ledger import json_objects


def page_ranges(numbers):
    """Write page numbers as ranges, for example "1-3, 7"."""
    ranges, run = [], []
    for number in sorted(numbers):
        if run and number == run[-1] + 1:
            run.append(number)
            continue
        if run:
            ranges.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [number]
    if run:
        ranges.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(ranges)


def parse_page_counts(observed, pages):
    """Per-page integer counts from a count response; None unless every page is present once."""
    for value in json_objects(observed if isinstance(observed, str) else ""):
        rows = value.get("pages")
        if not isinstance(rows, list):
            continue
        counts = {}
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("page")) is not int
                    or type(row.get("count")) is not int or row["count"] < 0
                    or row["page"] in counts):
                counts = None
                break
            counts[row["page"]] = {"count": row["count"], "uncertain": row.get("uncertain") is True}
        if counts is not None and set(counts) == set(pages):
            return counts
    return None


class PageCounts(RunService):
    """Adding up what the vision model counted on single PDF pages."""

    def record(self, source_id, path, version, page_count, target, pages, observed, labels):
        """Application-owned set coverage for a per-page count (operands, total, boundary)."""
        key = (source_id, str(path), version, target.casefold())
        ledger = self.run.page_count_ledgers.setdefault(
            key, {"target": target, "pages": {}})
        parsed = parse_page_counts(observed, pages)
        if parsed is None:
            return {"target": target, "status": "unparsed",
                    "note": "The count response did not give one integer count per listed page; these pages "
                            "were not added to the count. Re-inspect them with the same count_target."}
        for page, row in parsed.items():
            ledger["pages"][page] = {**row, "labels": [label for label in labels if label is not None]}
        counted = sorted(ledger["pages"])
        missing = ([n for n in range(1, page_count + 1) if n not in ledger["pages"]]
                   if page_count else None)
        uncertain = [n for n in counted if ledger["pages"][n]["uncertain"]]
        total = sum(ledger["pages"][n]["count"] for n in counted)
        receipt = {
            "target": target,
            "per_page": {str(n): ledger["pages"][n]["count"] for n in counted},
            "operand_labels": {str(n): ledger["pages"][n]["labels"] for n in counted},
            "counted_pages": page_ranges(counted),
            "total_over_counted_pages": total,
            "uncertain_pages": page_ranges(uncertain),
            "computed_by": "application_sum_of_per_page_counts",
        }
        if page_count:
            receipt.update(page_count=page_count, uncounted_pages=page_ranges(missing),
                           complete=not missing)
        receipt["note"] = (
            "The total is the application's sum over the counted pages only. A whole-document count "
            "is complete only when complete=true; otherwise count the uncounted pages with the same "
            "count_target or state the total as covering the counted pages. Cite the per-page "
            "observation labels as operands. If the question restricts pages or sections, sum only those.")
        return receipt
