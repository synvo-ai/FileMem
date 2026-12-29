"""One analyze_set call after its arguments were checked."""

import json
from dataclasses import dataclass

from filemem.errors import FileMemError
from filemem.harness.contracts import SET_PROJECTION_FIELDS

MAX_PAGE = 200
SCOPE_FIELDS = (
    "source_id", "extension", "status", "level", "text", "text_match", "path_prefix", "path",
)
_ALLOWED = {
    *SCOPE_FIELDS, "reduce", "fields", "labels", "where", "set_id", "persist", "offset", "limit",
    "reduce_label", "group_by", "directory_depth",
}


@dataclass
class SetRequest:
    """The scope, projection and page of one set operation."""

    args: dict
    # The reduction applied inside each group, when the call groups rows.
    group_operation: str | None = None
    # The call continues the pending page of an earlier set.
    is_continuation: bool = False
    # The incomplete set that this call's new filter replaced.
    replaced_set_id: str | None = None
    # The scope to record when it is not simply the one in ``args``.
    recorded_scope: dict | None = None
    # The question selects by date, so every member needs its dates.
    selects_by_date: bool = False
    page_limit: int = 0

    @property
    def fields(self):
        return self.args.get("fields")

    @property
    def labels(self):
        return self.args.get("labels")

    @property
    def groups(self):
        return self.args.get("group_by") is not None

    @property
    def starts_new_set(self):
        return self.args.get("set_id") is None


def scope_of(args):
    """The filters that are actually set."""
    return {key: args[key] for key in SCOPE_FIELDS if args.get(key) not in (None, "")}


def _comparable(key, value):
    if not isinstance(value, str):
        return value
    if key == "extension":
        return value.casefold().lstrip(".")
    if key in {"status", "text_match"}:
        return value.casefold()
    if key == "text":
        return " ".join(value.split()).casefold()
    if key == "path_prefix":
        return value.replace("\\", "/").strip("/")
    return value


def changes_filter(args, receipt):
    """Whether the call names a filter that differs from the set's own scope."""
    previous = receipt.get("scope_filters")
    previous = previous if isinstance(previous, dict) else {}
    return any(
        _comparable(key, value) != _comparable(key, previous.get(key))
        for key, value in scope_of(args).items() if key != "source_id"
    )


def parse_arguments(call):
    """Return the arguments as a fresh dict, with unambiguous slips repaired."""
    try:
        args = json.loads(call.arguments)
    except (TypeError, json.JSONDecodeError) as exc:
        raise FileMemError("analyze_set arguments must be a JSON object.", "invalid_tool", 2) from exc
    if not isinstance(args, dict):
        raise FileMemError("analyze_set arguments must be a JSON object.", "invalid_tool", 2)
    # Small models often use the natural singular form for one output label.
    if "label" in args and "labels" not in args:
        args["labels"] = [args.pop("label")]
    if args.get("labels") == []:
        args["labels"] = None
    if set(args) - _ALLOWED:
        raise FileMemError("analyze_set received an unsupported field.", "invalid_tool", 2)
    if args.get("directory_depth") is not None and not groups_by_directory(args):
        raise FileMemError("directory_depth is only valid with group_by={\"field\": \"directory\"}.",
                         "invalid_tool", 2)
    return args


def groups_by_directory(args):
    return isinstance(args.get("group_by"), dict) and args["group_by"].get("field") == "directory"


def _is_name_list(value):
    return (
        isinstance(value, list) and 1 <= len(value) <= 16 and len(set(value)) == len(value)
        and all(isinstance(item, str) and item.strip() and len(item) <= 80 for item in value)
    )


def check_projection(request):
    """Check fields, labels and reductions against each other."""
    args, fields, labels = request.args, request.fields, request.labels
    if fields is not None and not _is_name_list(fields):
        raise FileMemError("analyze_set fields must contain 1–16 unique names.", "invalid_tool", 2)
    if fields is None and args.get("reduce") == "count":
        # Count is a typed member reduction, not collect's size reduction.
        fields = args["fields"] = ["path"]
    unsupported = sorted(set(fields or []) - set(SET_PROJECTION_FIELDS))
    if unsupported:
        raise FileMemError(
            "Unsupported analyze_set projection field(s): "
            + ", ".join(unsupported)
            + ". Use only these closed fields: " + ", ".join(SET_PROJECTION_FIELDS) + ".",
            "invalid_tool",
            2,
        )
    if labels is not None and not _is_name_list(labels):
        raise FileMemError("analyze_set labels must contain 1–16 unique names.", "invalid_tool", 2)
    if request.groups and fields is None:
        raise FileMemError("group_by requires explicit projected fields.", "invalid_tool", 2)
    has_labels = fields is not None and "label_values" in fields
    if has_labels and not labels:
        raise FileMemError(
            "analyze_set label_values requires an explicit labels allowlist.",
            "invalid_tool", 2,
        )
    if args.get("reduce") not in (None, "count") and fields is not None:
        if ("numeric_values" in fields) == has_labels:
            raise FileMemError(
                "analyze_set reduction with fields requires exactly one of numeric_values or label_values.",
                "invalid_tool", 2,
            )
        if has_labels and len(labels or []) != 1 and args.get("reduce_label") is None:
            raise FileMemError(
                "analyze_set label_values reduction requires exactly one exact label.",
                "invalid_tool", 2,
            )
    _check_reduce_label(request, has_labels)


def _check_reduce_label(request, has_labels):
    label = request.args.get("reduce_label")
    if label is None:
        return
    operation = request.group_operation if request.groups else request.args.get("reduce")
    if (not isinstance(label, str) or label not in (request.labels or [])
            or operation not in ("sum", "mean", "min", "max") or not has_labels):
        raise FileMemError("reduce_label must select an allowlisted numeric reduction label.", "invalid_tool", 2)
