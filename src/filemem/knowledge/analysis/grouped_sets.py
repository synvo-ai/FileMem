"""Closed record grouping/computation, without semantic scope authority."""
import copy
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json

from filemem.errors import FileMemError

GROUP_FIELDS = ('source_id', 'extension', 'status', 'kind', 'level', 'label_values', 'directory')


def validate_group(group_by, fields, labels):
    ok = (isinstance(fields, list) and (labels is None or isinstance(labels, list))
          and isinstance(group_by, dict) and not set(group_by) - {'field', 'label'})
    field = group_by.get('field') if ok else None
    if ok and field in GROUP_FIELDS and field not in fields:
        raise FileMemError(
            f"group_by field '{field}' must also be listed in fields; add it to fields "
            f"(for example fields=[\"path\", \"{field}\"]) and repeat the call.",
            'invalid_input', 2)
    if ok and field == 'label_values' and (not labels or group_by.get('label') not in labels):
        raise FileMemError(
            "group_by label_values needs group_by.label to be one of the labels allowlist; "
            "pass labels=[...] containing it and fields including label_values.",
            'invalid_input', 2)
    if ok and field in GROUP_FIELDS and field != 'label_values' and 'label' in group_by:
        raise FileMemError(
            "group_by.label is only valid with field=label_values; remove it for a scalar field.",
            'invalid_input', 2)
    if not ok or field not in GROUP_FIELDS:
        raise FileMemError(
            "group_by must be {\"field\": one of " + ", ".join(sorted(GROUP_FIELDS))
            + "} with no other keys (plus \"label\" for label_values).",
            'invalid_input', 2)


def group_projection(projected, group_by, operation, reduce_label, number_pattern):
    """Keep every member and unknown; exact arithmetic from source literals."""
    buckets, unknown = defaultdict(list), []
    for row, member in zip(projected['rows'], projected['row_members']):
        ref = {**member, "generation": projected["generation"]}
        if group_by['field']=='label_values':
            values=[v for v in row.get('label_values',[]) if v.get('label')==group_by['label']]
            if len(values)!=1:
                unknown.append({**ref,'reason':'missing_group_value' if not values else 'ambiguous_group_value'})
                continue
            key=values[0].get('value')
            ref['group_binding']=copy.deepcopy(values[0])
        else:
            key=row.get(group_by['field'])
            ref['group_binding']={'field':group_by['field'],'value':key,'generation':projected['generation']}
        if type(key) not in (str,int) or key=='':
            unknown.append({**ref,'reason':'missing_group_value'})
            continue
        # Preserve exact key spelling and type; no guessed entity merging.
        buckets[(type(key).__name__,json.dumps(key,ensure_ascii=False))].append((key,row,ref))
    groups=[]
    for _, entries in sorted(buckets.items()):
        operands, errors, units=[],[],set()
        for key,row,ref in entries:
            if operation=='count':
                operands.append({**ref,'value_text':'1','unit':None})
                continue
            matches=[v for v in row.get('label_values',[]) if v.get('label')==reduce_label]
            match=number_pattern.fullmatch(str(matches[0].get('value',''))) if len(matches)==1 else None
            if match is None:
                errors.append({**ref,'reason':'missing_numeric_value' if not matches else 'ambiguous_or_nonnumeric_value'})
                continue
            literal=match['number'].replace(',','')
            try:
                value=Fraction(Decimal(literal))
            except (InvalidOperation,ValueError,OverflowError):
                errors.append({**ref,'reason':'invalid_numeric_value'})
                continue
            unit=match['currency'] or ('%' if match['percent'] else None)
            units.add(unit)
            operands.append({**ref,'source_binding':copy.deepcopy(matches[0]),'value_text':literal,'unit':unit})
        if len(units)>1:
            errors.append({'reason':'mixed_units'})
        values=[Fraction(Decimal(o['value_text'])) for o in operands]
        value=None
        if values and not errors:
            value=(sum(values,Fraction())/len(values) if operation=='mean' else
                   sum(values,Fraction()) if operation in {'sum','count'} else
                   min(values) if operation=='min' else max(values))
        complete=bool(projected.get('coverage_receipt',{}).get('complete') and not unknown and not errors and value is not None)
        rendered=(value.numerator if value is not None and value.denominator==1 else
                  f'{value.numerator}/{value.denominator}' if value is not None else None)
        groups.append({'key':entries[0][0],'operation':operation,'field':reduce_label if operation!='count' else 'members',
            'members':[e[2] for e in entries],'operands':operands,'unresolved':errors,
            'unit':next(iter(units)) if len(units)==1 else None,
            'value':rendered if complete else None,'partial_value':None if complete else rendered,
            'computed_exact':({'numerator':str(value.numerator),'denominator':str(value.denominator)} if value is not None else None),
            'complete':complete})
    return {'group_by':group_by,'operation':operation,'groups':groups,'undetermined':unknown,
        'complete':bool(projected.get('coverage_receipt',{}).get('complete') and not unknown and all(g['complete'] for g in groups)),
        'scope':'selected source records only','question_scope_verified':False,
        'support':'record_computation_not_semantic_group_certificate'}


# Spelling variants of one file format. Hint-only: never substituted silently.
EXTENSION_VARIANT_GROUPS = (
    ('jpg', 'jpeg', 'jpe', 'jfif'), ('tif', 'tiff'), ('heic', 'heif'),
    ('mp4', 'm4v'), ('mpg', 'mpeg'), ('mov', 'qt'), ('htm', 'html'),
    ('aif', 'aiff'), ('mid', 'midi'), ('yaml', 'yml'),
)
OVERVIEW_EXAMPLES = 3
OVERVIEW_MAX_GROUPS = 100


def directory_of(relative_path, depth=0):
    """Source-relative parent directory ('.' for root files), optionally cut to ``depth`` parts."""
    parts = relative_path.split('/')[:-1]
    if depth:
        parts = parts[:depth]
    return '/'.join(parts) or '.'


def directory_overview(members, depth, max_groups):
    """Navigation-only per-directory counts with a few example file names."""
    depth = depth if type(depth) is int and 0 <= depth <= 4 else 0
    max_groups = max(1, min(OVERVIEW_MAX_GROUPS, max_groups if type(max_groups) is int else 40))
    groups = {}
    for member in members:
        if member.get('kind', 'file') != 'file' or not isinstance(member.get('path'), str):
            continue
        key = (member['source_id'], directory_of(member['path'], depth))
        entry = groups.setdefault(key, {'source_id': key[0], 'directory': key[1], 'members': 0, 'examples': []})
        entry['members'] += 1
        if len(entry['examples']) < OVERVIEW_EXAMPLES:
            entry['examples'].append(member['path'].rsplit('/', 1)[-1])
    ordered = sorted(groups.values(), key=lambda g: (-g['members'], g['source_id'], g['directory']))
    return {
        'depth': depth or None, 'groups_total': len(ordered), 'groups': ordered[:max_groups],
        'groups_returned': min(len(ordered), max_groups), 'groups_truncated': len(ordered) > max_groups,
        'members_total': sum(g['members'] for g in ordered),
        'support': 'navigation_metadata_not_citable',
    }


def extension_variant_hint(requested, seen):
    """Name same-format spelling variants present when the exact extension has no members."""
    requested = (requested or '').casefold().lstrip('.')
    for family in EXTENSION_VARIANT_GROUPS:
        if requested in family:
            present = [{'extension': name, 'members': seen[name]} for name in family
                       if name != requested and seen.get(name)]
            if present:
                return {
                    'requested': requested, 'variants_present': present[:8],
                    'note': 'No members have this exact extension, but same-format variants exist. '
                            'Re-run with one of these extensions; nothing was substituted.',
                }
    return None
