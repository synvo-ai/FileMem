"""Shared bounded schema for application-owned task obligations."""

from filemem.harness.contracts import definition
from filemem.claims.types import CLAIM_TYPES


UPDATE_PLAN_TOOL = definition(
    "update_plan",
    "Record or revise a bounded task plan for a multi-part, aggregate, comparison or verification question. Plan before substantive retrieval. Use the fewest direct requested outcomes; 12 is a ceiling, not a target. Do not add speculative side investigations. Keep each claim atomic, independently checkable and at most 200 characters. TEXT-VERBATIM is a literal source finding; a cross-record pattern is not a quotation. New items require claim, claim_type and route and must omit id; the application assigns IDs. On the initial plan, any provisional IDs are ignored and replaced with application IDs. When revising, use only an ID returned by the application. claim_type must use the listed claim taxonomy. Bind current support_labels before marking satisfied; record counterevidence_labels and gaps. Inspect returned support_check reasons. Not for simple one-step lookups.",
    {
        "obligations": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string", "minLength": 1, "maxLength": 8,
                        "description": "Omit for a new obligation; provisional IDs on the initial plan are ignored. When revising, use an exact ID returned by the application.",
                    },
                    "set_id": {
                        "type": "string", "minLength": 1, "maxLength": 128,
                        "description": "For set or aggregate obligations, bind the exact set_id returned by analyze_set; never invent one.",
                    },
                    "claim": {
                        "type": "string", "minLength": 1, "maxLength": 200,
                        "description": "Concise statement of the obligation, maximum 200 characters.",
                    },
                    "claim_type": {
                        "type": "string", "enum": list(CLAIM_TYPES),
                        "description": "Required for a new obligation. META is source metadata, REFERENT is entity identity, AGGREGATE needs an application set/computation; none means general synthesis. Scoped qualitative synthesis uses its actual certified content representation. Never substitute file existence for content.",
                    },
                    "route": {
                        "type": "string",
                        "enum": ["name", "literal", "topic", "set", "content", "perception"],
                    },
                    "scope": {"type": "string", "maxLength": 200},
                    "evidence_scope": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "subject": {"type": ["string", "null"], "maxLength": 200},
                            "period": {"type": ["string", "null"], "maxLength": 200},
                            "object": {"type": ["string", "null"], "maxLength": 200},
                            "coverage": {"type": "string", "enum": ["record", "selected", "exhaustive", "unknown"]},
                        },
                        "description": "Question constraints, not evidence: use null/unknown for unspecified dimensions. Exhaustive is a request, never a completeness receipt.",
                    },
                    "requirement_ids": {
                        "type": "array", "maxItems": 12, "uniqueItems": True,
                        "items": {"type": "string", "pattern": "^q[1-9][0-9]?$"},
                        "description": "Original question items q1, q2, ... in order; q1 for an unlisted question. Omit to request lexical binding. Links are checked, not trusted as completeness.",
                    },
                    "weight": {
                        "type": "number", "exclusiveMinimum": 0, "maximum": 3,
                        "description": "Scheduling importance: 1 supporting detail (default), 2 direct requested result, 3 explicitly prioritized result. Never removes an obligation or grants support.",
                    },
                    "support_labels": {
                        "type": "array", "maxItems": 12, "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                        "description": "Current-turn citation numbers supporting this claim; required for satisfaction.",
                    },
                    "support_quote": {"type": "string", "minLength": 1, "maxLength": 1000},
                    "counterevidence_labels": {
                        "type": "array", "maxItems": 12, "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                    },
                    "gaps": {
                        "type": "array", "maxItems": 12,
                        "items": {"type": "string", "minLength": 1, "maxLength": 200},
                        "description": "Missing reads, operands, scope coverage or unresolved contradictions.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["open", "satisfied", "conflicting", "unresolved"],
                    },
                },
                "additionalProperties": False,
                "anyOf": [{"required": ["id"]}, {"required": ["claim", "claim_type", "route"]}],
            },
        }
    },
    ["obligations"],
)
