"""Filter, reduce and page the rows that map_extract projected."""

import re
from filemem.errors import FileMemError
from filemem.app.limits import MAP_LABELED_NUMBER
from filemem.app.support import reduce_numbers
from filemem.app.derived.calendar_events import event_time_ns


def filter_reduce_project(app, *, collected, rows, content_complete, fields, labels, native_unit_truncated, predicate_labels, reduce, reduce_label, reduction_fields, set_id, unit_lineage, where):
    """Apply ``where`` predicates and the optional reduction, then build the page."""
    filter_decisions = []
    projected_members = list(collected["members"])
    if where:
        selected_rows = []
        selected_members = []
        unresolved = False
        for member, row in zip(projected_members, rows):
            decision = "selected"
            reasons = []
            for predicate in where:
                accepted_labels = predicate_labels(predicate)
                matches = []
                for accepted_label in accepted_labels:
                    matches = [
                        item for item in row.get("label_values", [])
                        if item.get("label") == accepted_label
                    ]
                    if matches:
                        break
                ref = {"source_id": member.get("source_id"), "path": member.get("path")}
                if len(matches) != 1:
                    decision = "undetermined"
                    reasons.append({
                        **ref,
                        "labels": accepted_labels,
                        "reason": "missing_value" if not matches else "ambiguous_values",
                        "observed_count": len(matches),
                    })
                    continue
                item = matches[0]
                raw = str(item.get("value", "")).strip()
                operator = predicate["operator"]
                if operator.startswith("date_"):
                    left = event_time_ns(raw)
                    threshold = predicate["value"].strip()
                    year_only = re.fullmatch(r"\d{4}", threshold)
                    if year_only:
                        year = int(threshold)
                        threshold = (
                            f"{year:04d}-12-31"
                            if operator in {"date_after", "date_on_or_before"}
                            else f"{year:04d}-01-01"
                        )
                    right = event_time_ns(threshold)
                    if left is None or right is None:
                        decision = "undetermined"
                        reasons.append({
                            **ref,
                            "label": item.get("label"),
                            "labels": accepted_labels,
                            "reason": "unparseable_date",
                            "value": raw,
                            "locator": item.get("locator"),
                        })
                        continue
                    passed = {
                        "date_after": left > right,
                        "date_on_or_after": left >= right,
                        "date_before": left < right,
                        "date_on_or_before": left <= right,
                    }[operator]
                elif operator == "equals":
                    passed = raw.casefold() == predicate["value"].strip().casefold()
                else:
                    passed = predicate["value"].strip().casefold() in raw.casefold()
                reasons.append({
                    **ref,
                    "label": item.get("label"),
                    "labels": accepted_labels,
                    "reason": "predicate_match" if passed else "predicate_not_matched",
                    "operator": operator,
                    "value": raw,
                    "locator": item.get("locator"),
                })
                if not passed:
                    decision = "excluded"
                    break
            filter_decisions.append({
                "source_id": member.get("source_id"),
                "path": member.get("path"),
                "decision": decision,
                "reasons": reasons,
            })
            if decision == "selected":
                selected_rows.append(row)
                selected_members.append(member)
            elif decision == "undetermined":
                unresolved = True
        rows = selected_rows
        projected_members = selected_members
        filter_complete = bool(content_complete and not unresolved)
    else:
        filter_complete = content_complete
    complete = bool(
        collected["exhaustive"]
        and not collected["truncated"]
        and filter_complete
        and (
            collected.get("text_coverage") is None
            or collected["text_coverage"].get("status") == "complete"
        )
    )
    reduction = None
    if reduce is not None:
        if reduce == "count":
            reduction = {
                "field": "members",
                "operation": "count",
                "sample": len(rows),
                "denominator": len(collected["members"]),
                "value": len(rows) if complete else None,
                "partial_value": None if complete else len(rows),
                "complete": complete,
                "set_id": set_id,
                "generation": collected["generation"],
                "operands": [
                    {"source_id": member.get("source_id"), "path": member.get("path")}
                    for member in projected_members[:256]
                ],
                "selected_members": len(rows),
                "excluded_members": sum(item["decision"] == "excluded" for item in filter_decisions),
                "undetermined_members": sum(item["decision"] == "undetermined" for item in filter_decisions),
            }
            reduction_field = None
        else:
            reduction_field = reduction_fields[0]
        if reduce == "count":
            certificate_field_support = {
                "method": "deterministic_set_filter_count",
                "complete": complete,
                "where": where or [],
            }
        elif reduction_field == "numeric_values":
            numbers = [
                item
                for row in rows
                for item in row.get("numeric_values", [])
            ]
            units = {item.get("unit") for item in numbers}
            if len(units) > 1:
                raise FileMemError(
                    "map_extract cannot reduce numeric_values with mixed units; "
                    "omit reduce and inspect the typed rows, or filter to one unit first.",
                    "invalid_input",
                    2,
                )
            values = [item["value"] for item in numbers]
            computed = reduce_numbers(values, reduce)
            reduction = {
                "field": "numeric_values",
                "operation": reduce,
                "unit": next(iter(units), None),
                "sample": len(values),
                "value": computed if complete else None,
                "partial_value": None if complete else computed,
                "complete": complete,
                "support_status": "untyped_numeric_literals",
                "certifiable": False,
                "set_id": set_id,
                "generation": collected["generation"],
                "operands": [
                    {
                        "source_id": member.get("source_id"),
                        "path": member.get("path"),
                        "locator": item.get("locator"),
                        "value": item.get("value"),
                        "unit": item.get("unit"),
                    }
                    for row, member in zip(rows, projected_members)
                    for item in row.get("numeric_values", [])[:256]
                ][:256],
            }
        else:
            label = reduce_label or labels[0]
            operands = []
            missing_members = []
            ambiguous_members = []
            nonnumeric_members = []
            units = set()
            for member, row in zip(projected_members, rows):
                matches = [
                    item for item in (row.get("label_values") or [])
                    if item.get("label") == label
                ]
                member_ref = {
                    "source_id": member.get("source_id"),
                    "path": member.get("path"),
                }
                if not matches:
                    missing_members.append(member_ref)
                    continue
                if len(matches) != 1:
                    ambiguous_members.append(member_ref)
                    continue
                item = matches[0]
                match = MAP_LABELED_NUMBER.fullmatch(str(item.get("value", "")))
                if match is None:
                    nonnumeric_members.append(member_ref)
                    continue
                raw_number = match.group("number").replace(",", "")
                value = float(raw_number) if "." in raw_number else int(raw_number)
                unit = (
                    match.group("currency")
                    or ("%" if match.group("percent") else None)
                )
                units.add(unit)
                operands.append({
                    **member_ref,
                    "label": label,
                    "locator": item.get("locator"),
                    "value": value,
                    "unit": unit,
                })
            if len(units) > 1:
                raise FileMemError(
                    "map_extract cannot reduce the exact label across mixed units.",
                    "invalid_input",
                    2,
                )
            field_complete = bool(
                complete
                and len(operands) == len(projected_members)
                and not missing_members
                and not ambiguous_members
                and not nonnumeric_members
            )
            values = [item["value"] for item in operands]
            computed = reduce_numbers(values, reduce)
            support_status = (
                "complete_exact_label_projection"
                if field_complete else "incomplete_exact_label_projection"
            )
            field_support = {
                "method": "exact_label_per_member",
                "label": label,
                "complete": field_complete,
                "expected_members": len(projected_members),
                "matched_members": len(operands),
                "missing_members": missing_members,
                "ambiguous_members": ambiguous_members,
                "nonnumeric_members": nonnumeric_members,
                "limitations": (
                    "Exact source-label matching proves literal field extraction and set coverage; "
                    "it does not validate the source assertion, subject identity, or empirical producer calibration."
                ),
            }
            reduction = {
                "field": "label_values",
                "label": label,
                "operation": reduce,
                "unit": next(iter(units), None),
                "sample": len(values),
                "denominator": len(projected_members),
                "value": computed if field_complete else None,
                "partial_value": None if field_complete else computed,
                "complete": field_complete,
                "support_status": support_status,
                "certifiable": field_complete,
                "missing_members": missing_members,
                "ambiguous_members": ambiguous_members,
                "nonnumeric_members": nonnumeric_members,
                "set_id": set_id,
                "generation": collected["generation"],
                "operands": operands[:256],
            }
            certificate_field_support = field_support
        if reduction_field == "numeric_values":
            certificate_field_support = {
                "method": "untyped_numeric_literals",
                "complete": False,
                "limitations": (
                    "Numeric literals are not bound to a semantic field, so this reduction "
                    "cannot certify a typed aggregate."
                ),
            }
    projected = {
        "set_id": set_id,
        "generation": collected["generation"],
        "fields": fields,
        "labels": labels,
        "reduce_label": reduce_label,
        "rows": rows,
        "row_members": [
            {"source_id": member.get("source_id"), "path": member.get("path")}
            for member in projected_members
        ],
        "observed": collected["observed"],
        "candidate_count": collected["count"] if collected["exhaustive"] else None,
        "count": len(rows) if complete and where else (collected["count"] if complete else None),
        "complete": complete,
        "content_complete": content_complete,
        "text_coverage": collected.get("text_coverage"),
        "filter_decisions": filter_decisions,
        "filter_summary": {
            "predicates": where or [],
            "selected": sum(item["decision"] == "selected" for item in filter_decisions),
            "excluded": sum(item["decision"] == "excluded" for item in filter_decisions),
            "undetermined": sum(item["decision"] == "undetermined" for item in filter_decisions),
            "complete": bool(
                not where
                or (
                    collected["exhaustive"]
                    and not collected["truncated"]
                    and filter_complete
                    and (
                        collected.get("text_coverage") is None
                        or collected["text_coverage"].get("status") == "complete"
                    )
                )
            ),
        },
        "certificate": {
            "set_boundary": collected["boundary"],
            "generation": collected["generation"],
            "predicate": collected["spec"],
            "where": where or [],
            "complete": complete,
            "field_support": certificate_field_support if reduce is not None else None,
            "unit_lineage": unit_lineage,
            "unit_lineage_truncated": native_unit_truncated,
        },
        "reduction": reduction,
        "coverage": (
            "Typed projection of live-valid persisted set metadata. "
            "content/ledger fields are bounded deterministic projections "
            "with native locators; they are not semantic field understanding "
            "or factual entailment. "
            + ("All requested members were mapped." if complete else "The set or content coverage is partial.")
        ),
    }
    from filemem.files.set_boundary import projection_coverage_receipt
    projected["coverage_receipt"] = projection_coverage_receipt(app, collected, projected)
    return projected
