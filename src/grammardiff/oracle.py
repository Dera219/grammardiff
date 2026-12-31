"""Draft 2020-12 JSON Schema ground-truth oracle with ECMA-262 anchor semantics."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


def _ecma262_anchor_to_python(pattern: str) -> str:
    """Translate ECMA-262 `$` end-of-string anchor outside `[...]` to Python `\\Z`.

    JSON Schema Draft 2020-12 specifies ECMA-262 regular expressions without multiline mode,
    where `$` matches strictly at end-of-string. Python `re.search` matches `$` both at
    end-of-string and before a trailing `\\n`. Rewriting unescaped `$` outside character
    classes to `\\Z` aligns Python `jsonschema` with ECMA-262.
    """
    out: list[str] = []
    in_class = False
    escaped = False
    for ch in pattern:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == "[" and not in_class:
            in_class = True
            out.append(ch)
            continue
        if ch == "]" and in_class:
            in_class = False
            out.append(ch)
            continue
        if ch == "$" and not in_class:
            out.append(r"\Z")
            continue
        out.append(ch)
    return "".join(out)


def _normalize_schema_patterns(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "pattern" and isinstance(v, str):
                out[k] = _ecma262_anchor_to_python(v)
            else:
                out[k] = _normalize_schema_patterns(v)
        return out
    if isinstance(node, list):
        return [_normalize_schema_patterns(item) for item in node]
    return node


class SchemaOracle:
    """Reference validator wrapping Draft 2020-12 jsonschema with ECMA-262 `$` anchor parity."""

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
        return bool(self._validator.is_valid(instance))

    def is_valid_json_str(self, raw_json: str) -> bool:
        import json

        try:
            parsed = json.loads(raw_json)
        except Exception:
            return False
        return bool(self._validator.is_valid(parsed))

    def is_valid_json_bytes(self, raw_bytes: bytes) -> bool:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return self.is_valid_json_str(text)
