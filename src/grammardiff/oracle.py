"""Draft 2020-12 JSON Schema ground-truth oracle with ECMA-262 regex and RFC 8259 number semantics."""

from __future__ import annotations

import json
import math
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

_DATA_LITERAL_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "$defs", "definitions", "dependentSchemas"}
)


def _ecma262_pattern_to_python(pattern: str) -> str:
    """Translate ECMA-262 JSON Schema regex escapes and `$` anchors to Python `re` semantics.

    1. ECMA-262 `$` without multiline mode matches strictly at end-of-string (`\\Z` in Python `re`),
       whereas Python `re.search` matches `$` before a trailing `\\n`.
    2. ECMA-262 `\\d`, `\\D`, `\\w`, `\\W` match ASCII-only `[0-9]` and `[A-Za-z0-9_]`, whereas Python
       `re` without `re.ASCII` matches Unicode digits/word characters (such as Arabic-Indic `٢٣`).
    3. Handles `[...]` character classes with leading `]` or `^]` accurately.
    """
    out: list[str] = []
    n = len(pattern)
    i = 0
    in_class = False
    class_start = -1

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 < n:
                nxt = pattern[i + 1]
                if nxt == "d":
                    out.append("0-9" if in_class else "[0-9]")
                    i += 2
                    continue
                if nxt == "D" and not in_class:
                    out.append("[^0-9]")
                    i += 2
                    continue
                if nxt == "w":
                    out.append("A-Za-z0-9_" if in_class else "[A-Za-z0-9_]")
                    i += 2
                    continue
                if nxt == "W" and not in_class:
                    out.append("[^A-Za-z0-9_]")
                    i += 2
                    continue
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            out.append("\\")
            i += 1
            continue

        if not in_class and ch == "[":
            in_class = True
            class_start = i
            out.append("[")
            i += 1
            continue

        if in_class and ch == "]":
            is_leading_literal = (i == class_start + 1) or (
                i == class_start + 2 and pattern[class_start + 1] == "^"
            )
            if is_leading_literal:
                out.append(r"\]")
                i += 1
                continue
            in_class = False
            out.append("]")
            i += 1
            continue

        if not in_class and ch == "$":
            out.append(r"\Z")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


# Keep backward-compatible alias if imported externally
_ecma262_anchor_to_python = _ecma262_pattern_to_python


def _normalize_schema_patterns(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _DATA_LITERAL_KEYWORDS or k == "dependentRequired":
                out[k] = v
            elif k == "pattern" and isinstance(v, str):
                out[k] = _ecma262_pattern_to_python(v)
            elif k == "patternProperties" and isinstance(v, dict):
                out[k] = {
                    (_ecma262_pattern_to_python(pk) if isinstance(pk, str) else pk): _normalize_schema_patterns(pv)
                    for pk, pv in v.items()
                }
            elif k in _SCHEMA_MAP_KEYWORDS and isinstance(v, dict):
                out[k] = {
                    prop_name: _normalize_schema_patterns(prop_schema)
                    for prop_name, prop_schema in v.items()
                }
            else:
                out[k] = _normalize_schema_patterns(v)
        return out
    if isinstance(node, list):
        return [_normalize_schema_patterns(item) for item in node]
    return node


def _contains_non_finite_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(_contains_non_finite_float(k) or _contains_non_finite_float(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_contains_non_finite_float(item) for item in obj)
    return False


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"RFC 8259 forbids non-finite JSON constant: {token}")


class SchemaOracle:
    """Reference validator wrapping Draft 2020-12 jsonschema with ECMA-262 regex and RFC 8259 parity."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema
        Draft202012Validator.check_schema(schema)
        self._validator = Draft202012Validator(_normalize_schema_patterns(schema))

    @staticmethod
    def check_schema_syntax(schema: dict[str, Any]) -> str | None:
        try:
            Draft202012Validator.check_schema(schema)
            return None
        except SchemaError as exc:
            return exc.message

    def is_valid_instance(self, instance: Any) -> bool:
        if _contains_non_finite_float(instance):
            return False
        return bool(self._validator.is_valid(instance))

    def is_valid_json_str(self, raw_json: str) -> bool:
        try:
            parsed = json.loads(raw_json, parse_constant=_reject_non_rfc8259_constant)
        except Exception:
            return False
        if _contains_non_finite_float(parsed):
            return False
        return bool(self._validator.is_valid(parsed))

    def is_valid_json_bytes(self, raw_bytes: bytes) -> bool:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return self.is_valid_json_str(text)
