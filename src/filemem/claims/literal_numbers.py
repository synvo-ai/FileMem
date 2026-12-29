"""Whole numeric literals for publication checks, never semantic entailment.

Currency magnitudes are exact Decimal shifts. Bare values remain eligible for
legacy table headers, but a money literal's interior cannot also supply an
unscaled value. Currency identity and subject/row support remain separate gates.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

_SCALES = {'': 0, 'k': 3, 'thousand': 3, 'm': 6, 'million': 6,
           'b': 9, 'billion': 9, 't': 12, 'trillion': 12}
_SCALE = r'(?:thousand|million|billion|trillion|[kmbt])'
NUMBER = re.compile(
    r'(?<![\w.+-])[-+]?\d[\d,]*(?:\.\d+)?(?:\s*' + _SCALE + r')?%?(?!\w|[.,]\d|%)', re.I)
_CURRENCY = re.compile(
    r'(?<!\w)(?:(?:US|S)\$|\$|USD\s*|SGD\s*)\s*'
    r'(?P<literal>[-+]?\d[\w,.+\-]*%?(?:\s+' + _SCALE + r'(?!\w))?)', re.I)
_SCALED = re.compile(
    r'(?P<number>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)'
    r'\s*(?P<scale>' + _SCALE + r')?', re.I)


def _exact(value):
    """Canonicalize without Decimal.normalize's ambient-precision rounding."""
    if not value.is_finite():
        raise ValueError('nonfinite literal')
    sign, digits, exponent = value.as_tuple()
    if not any(digits):
        return Decimal(0)
    end = len(digits)
    while end > 1 and digits[end - 1] == 0:
        end -= 1
    return Decimal((sign, digits[:end], exponent + len(digits) - end))


def decimal_values(values):
    result = set()
    for value in values:
        try:
            result.add(_exact(Decimal(str(value).replace(',', '').rstrip('%'))))
        except (InvalidOperation, ValueError):
            continue
    return result


def _scaled(raw):
    match = _SCALED.fullmatch(raw.strip())
    if not match:
        return None
    try:
        value = Decimal(match['number'].replace(',', ''))
        sign, digits, exponent = value.as_tuple()
        power = _SCALES[(match['scale'] or '').casefold()]
        return _exact(Decimal((sign, digits, exponent + power)))
    except (InvalidOperation, ValueError):
        return None


@dataclass(frozen=True)
class CurrencyLiteral:
    raw: str
    value: Decimal | None
    start: int
    end: int


def currency_literals(text):
    items = []
    for match in _CURRENCY.finditer(text or ''):
        raw = match['literal'].rstrip('.,')
        value = _scaled(raw)
        start, end = match.span()
        before = text[:start].rstrip()
        outer_sign = before[-1:] if before[-1:] in {'-', '+'} else ''
        if outer_sign:
            start = len(before) - 1
            before = text[:start].rstrip()
            if raw.startswith(('-', '+')):
                value = None
            elif value is not None and outer_sign == '-':
                value = value.copy_negate()
        after = text[end:].lstrip()
        accounting = before.endswith('(') and after.startswith(')')
        if accounting:
            if outer_sign or raw.startswith(('-', '+')):
                value = None
            elif value is not None:
                value = value.copy_negate()
            start = len(before) - 1
            end += len(text[end:]) - len(after) + 1
        items.append(CurrencyLiteral(text[start:end], value, start, end))
    return tuple(items)


def numeric_tokens(text):
    """Preserve full non-money lexemes; money tokens use exact base magnitudes."""
    text = text or ''
    money = currency_literals(text)
    tokens = [(item.start, format(item.value, 'f')) for item in money if item.value is not None]
    for match in NUMBER.finditer(text):
        if any(match.start() < item.end and match.end() > item.start for item in money):
            continue
        tokens.append((match.start(), match.group().replace(',', '')))
    return tuple(token for _, token in sorted(tokens))


def currency_values(text):
    return {item.value for item in currency_literals(text) if item.value is not None}


def support_values(text):
    """Literal values only: matching still does not establish units or meaning."""
    text = text or ''
    money = currency_literals(text)
    result = {item.value for item in money if item.value is not None}
    for match in NUMBER.finditer(text):
        if any(match.start() < item.end and match.end() > item.start for item in money):
            continue
        raw = match.group()
        if raw.endswith('%'):
            continue
        # Bare lower-case m/b/t can denote other units; no currency inference.
        if re.search(r'\d\s*[mbt]$', raw):
            continue
        value = _scaled(raw)
        if value is not None:
            result.add(value)
    return result
