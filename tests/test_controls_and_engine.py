"""Phase-0 planted positive controls, clean negative controls, live upstream bugs, shrinker, and CLI verification."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray
import pytest

from grammardiff import (
    AuditConfig,
    FindingKind,
    Severity,
    audit_schema,
    extract_schema_targets,
    shrink_finding,
)
from grammardiff.backends.base import BackendMatcher, BackendSession
from grammardiff.cli import main as cli_main
from grammardiff.tokenizer_bridge import load_tokenizer_bundle


@pytest.fixture(scope="module")
def tok_bundle():
    return load_tokenizer_bundle("builtin:byte-bpe")


CLEAN_SCHEMAS: list[tuple[str, dict[str, Any]]] = [
    ("int_bounds", {"type": "integer", "minimum": 1, "maximum": 20}),
    ("bool_prim", {"type": "boolean"}),
    ("null_prim", {"type": "null"}),
    ("str_unbounded", {"type": "string"}),
    ("str_pat_quantified", {"type": "string", "pattern": "^[a-z]{1,6}$"}),
    ("enum_clean", {"type": "string", "enum": ["buy", "sell", "hold"]}),
    (
        "simple_obj",
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "minimum": 1, "maximum": 100},
                "active": {"type": "boolean"},
            },
            "required": ["id", "active"],
            "additionalProperties": False,
        },
    ),
    (
        "nested_defs",
        {
            "$defs": {
                "Tag": {
                    "type": "object",
                    "properties": {"k": {"type": "string", "pattern": "^[a-z]{1,4}$"}},
                    "required": ["k"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {
                "tag": {"$ref": "#/$defs/Tag"},
                "count": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": ["tag", "count"],
            "additionalProperties": False,
        },
    ),
    (
        "bounded_array",
        {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 9},
            "minItems": 1,
            "maxItems": 3,
        },
    ),
    (
        "disjoint_anyof",
        {
            "anyOf": [
                {"type": "integer", "minimum": 1, "maximum": 5},
                {"type": "boolean"},
            ]
        },
    ),
    (
        "mcp_query_tool",
        {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "enum": ["BTC", "ETH"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["symbol", "limit"],
            "additionalProperties": False,
        },
    ),
]


@pytest.mark.parametrize("name,schema", CLEAN_SCHEMAS)
def test_clean_negative_controls_zero_false_positives(name: str, schema: dict[str, Any], tok_bundle) -> None:
    rep = audit_schema(schema, target_name=name, tokenizer=tok_bundle)
    assert not rep.has_errors, f"False positive error on clean schema {name}: {rep.findings}"
    assert rep.findings == [], f"Unexpected warnings on clean schema {name}: {rep.findings}"
    assert rep.valid_witnesses_tested >= 1
    assert len(rep.profiles) == 2


def test_live_xgrammar_bounded_string_rfc8259_corruption_bug(tok_bundle) -> None:
    """Real XGrammar 0.2.9 bug: minLength/maxLength accepts raw 0x00..0x1F control bytes & rejects escapes."""
    schema = {"type": "string", "minLength": 1, "maxLength": 6}
    rep = audit_schema(schema, target_name="bounded_str_rfc8259", tokenizer=tok_bundle)
    kinds = {f.kind for f in rep.findings}
    assert FindingKind.UNSOUND_ACCEPTANCE in kinds
    assert FindingKind.INCOMPLETE_REJECTION in kinds
    assert FindingKind.BITMASK_DIVERGENCE in kinds

    unsound = next(f for f in rep.findings if f.kind == FindingKind.UNSOUND_ACCEPTANCE)
    shrunk = shrink_finding(schema, unsound, tokenizer=tok_bundle)
    assert shrunk.repro_script is not None
    proc = subprocess.run(
        [sys.executable, "-c", shrunk.repro_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "XGrammar silently accepted invalid payload" in proc.stderr


def test_live_xgrammar_pattern_silently_drops_maxlength(tok_bundle) -> None:
    """Real XGrammar 0.2.9 bug: pattern + maxLength silently drops maxLength even in strict_mode=True."""
    schema = {"type": "string", "minLength": 1, "maxLength": 6, "pattern": "^[a-z]+$"}
    rep = audit_schema(schema, target_name="pattern_plus_maxlen", tokenizer=tok_bundle)
    kinds = {f.kind for f in rep.findings}
    assert FindingKind.UNSOUND_ACCEPTANCE in kinds
    assert FindingKind.BITMASK_DIVERGENCE in kinds
    assert FindingKind.INCOMPLETE_REJECTION not in kinds


def test_live_rfc8259_lexical_asymmetries_under_strict_lexical(tok_bundle) -> None:
    """Under strict_lexical=True, both '-0' minimum=0 and LLGuidance 0x7F DEL asymmetries surface."""
    sc_num = {"type": "number", "minimum": 0, "maximum": 9}
    assert audit_schema(sc_num, tokenizer=tok_bundle).findings == []
    rep_num = audit_schema(sc_num, config=AuditConfig(strict_lexical=True), tokenizer=tok_bundle)
    assert any(
        f.kind == FindingKind.BITMASK_DIVERGENCE
        and f.severity == Severity.WARNING
        and "'-0'" in f.message
        for f in rep_num.findings
    )

    sc_str = {"type": "string"}
    assert audit_schema(sc_str, tokenizer=tok_bundle).findings == []
    rep_str = audit_schema(sc_str, config=AuditConfig(strict_lexical=True), tokenizer=tok_bundle)
    assert any(
        f.kind == FindingKind.BITMASK_DIVERGENCE
        and f.severity == Severity.WARNING
        and "0x7F" in f.message
        for f in rep_str.findings
    )


def test_planted_enum_sibling_maximum_drop(tok_bundle) -> None:
    schema = {"type": "integer", "enum": [1, 2, 30], "maximum": 10}
    rep = audit_schema(schema, target_name="enum_max", tokenizer=tok_bundle)
    kinds = {f.kind for f in rep.findings}
    assert FindingKind.UNSOUND_ACCEPTANCE in kinds
    assert FindingKind.BITMASK_DIVERGENCE in kinds
    unsound = next(f for f in rep.findings if f.kind == FindingKind.UNSOUND_ACCEPTANCE)
    assert unsound.engine == "xgrammar"
    assert unsound.witness == "30"


def test_planted_unique_items_and_contains_drops(tok_bundle) -> None:
    for name, schema in (
        ("unique_items", {"type": "array", "items": {"type": "integer"}, "uniqueItems": True}),
        (
            "contains_min",
            {
                "type": "array",
                "items": {"type": "integer"},
                "contains": {"const": 5},
                "minContains": 2,
            },
        ),
    ):
        rep = audit_schema(schema, target_name=name, tokenizer=tok_bundle)
        kinds = {f.kind for f in rep.findings}
        assert FindingKind.COMPILE_ASYMMETRY in kinds
        assert FindingKind.UNSOUND_ACCEPTANCE in kinds


def test_planted_unsatisfiable_const_pattern(tok_bundle) -> None:
    schema = {"type": "string", "const": "ABC", "pattern": "^[a-z]+$"}
    rep = audit_schema(schema, target_name="unsat_const_pat", tokenizer=tok_bundle)
    kinds = {f.kind for f in rep.findings}
    assert FindingKind.UNSATISFIABLE_SCHEMA in kinds
    assert FindingKind.UNSOUND_ACCEPTANCE in kinds


def test_bloated_ref_sibling_shrinker_and_standalone_repro(tok_bundle) -> None:
    """Inlining Pos={type:integer, minimum:1} into maximum:10 is bug-free, so ddmin MUST preserve $ref."""
    bloated = {
        "title": "BloatedEnterpriseTool",
        "description": "50-line tool schema hiding a $ref sibling bug at property #25",
        "$defs": {
            "Pos": {"type": "integer", "minimum": 1},
            "UnusedA": {"type": "integer", "minimum": 0},
            "UnusedB": {"type": "boolean"},
            "UnusedC": {"type": "array", "items": {"type": "string"}},
        },
        "type": "object",
        "properties": {
            f"clean_field_{i}": {"type": "integer", "minimum": 1, "maximum": 10}
            for i in range(24)
        }
        | {
            "broken_limit": {
                "$ref": "#/$defs/Pos",
                "maximum": 10,
                "description": "Must satisfy Pos (>=1) and maximum (<=10)",
            }
        },
        "required": [*(f"clean_field_{i}" for i in range(24)), "broken_limit"],
        "additionalProperties": False,
    }

    rep = audit_schema(bloated, target_name="bloated_ref", tokenizer=tok_bundle)
    unsound = next(f for f in rep.findings if f.kind == FindingKind.UNSOUND_ACCEPTANCE)
    shrunk = shrink_finding(bloated, unsound, tokenizer=tok_bundle)

    assert shrunk.minimal_schema is not None
    assert shrunk.minimal_schema.get("$ref") == "#/$defs/Pos"
    assert shrunk.minimal_schema.get("maximum") == 10
    assert list(shrunk.minimal_schema.get("$defs", {}).keys()) == ["Pos"]
    assert "properties" not in shrunk.minimal_schema

    assert shrunk.repro_script is not None
    proc = subprocess.run(
        [sys.executable, "-c", shrunk.repro_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "XGrammar silently accepted invalid payload" in proc.stderr


class _DeadlockMockMatcher(BackendMatcher):
    def __init__(self, allow_tid: int) -> None:
        self._allow_tid = allow_tid
        self._depth = 0

    @property
    def engine_name(self) -> str:
        return "mock_deadlock"

    def fill_bitmask(self, out_bitmask: NDArray[np.int32]) -> None:
        out_bitmask.fill(0)
        if self._depth == 0:
            out_bitmask[0, self._allow_tid // 32] |= np.int32(1 << (self._allow_tid % 32))

    def accept_token(self, token_id: int) -> bool:
        if self._depth == 0 and token_id == self._allow_tid:
            self._depth = 1
            return True
        return False

    def rollback(self, num_tokens: int = 1) -> None:
        self._depth = max(0, self._depth - num_tokens)

    def reset(self) -> None:
        self._depth = 0

    def is_accepting(self) -> bool:
        return False

    def is_error(self) -> bool:
        return False

    def forced_bytes(self) -> bytes:
        return b""

    def forced_tokens(self) -> list[int]:
        return []


class _MockSession(BackendSession):
    def __init__(self, name: str, matcher_factory, string_accept: bool = True) -> None:
        self._name = name
        self._factory = matcher_factory
        self._accept = string_accept

    @property
    def engine_name(self) -> str:
        return self._name

    @property
    def compile_ms(self) -> float:
        return 0.5

    @property
    def rss_delta_kib(self) -> int:
        return 0

    @property
    def warnings(self) -> tuple[str, ...]:
        return ()

    def new_matcher(self) -> BackendMatcher:
        return self._factory()

    def accepts_string(self, text: str) -> bool:
        return self._accept


def test_planted_deadlock_and_bpe_starvation_controls(tok_bundle) -> None:
    schema = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    first_boundary = tok_bundle.boundary_token_ids[0]
    mock_sess = _MockSession(
        "mock_deadlock",
        lambda: _DeadlockMockMatcher(first_boundary),
        string_accept=True,
    )

    with patch(
        "grammardiff.explorer.create_backend_sessions",
        return_value={"mock_deadlock": mock_sess},
    ):
        rep = audit_schema(
            schema,
            config=AuditConfig(backends=("mock_deadlock",)),
            tokenizer=tok_bundle,
        )
    kinds = {f.kind for f in rep.findings}
    assert FindingKind.REACHABLE_DEADLOCK in kinds
    assert FindingKind.BPE_MERGE_STARVATION in kinds


def test_unwrap_mcp_openai_openapi_and_cli_sarif(tmp_path: Path) -> None:
    mcp_payload = {
        "tools": [
            {
                "name": "good_tool",
                "inputSchema": {
                    "type": "object",
                    "properties": {"q": {"type": "string", "pattern": "^[a-z]{1,8}$"}},
                    "required": ["q"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "buggy_tool",
                "inputSchema": {"type": "integer", "enum": [1, 50], "maximum": 10},
            },
        ]
    }
    openai_payload = [
        {
            "type": "function",
            "function": {
                "name": "fn_alpha",
                "parameters": {"type": "boolean"},
            },
        }
    ]
    openapi_payload = {
        "openapi": "3.1.0",
        "components": {"schemas": {"Order": {"type": "integer", "minimum": 1, "maximum": 5}}},
    }

    assert len(extract_schema_targets(mcp_payload, "mcp.json")) == 2
    assert len(extract_schema_targets(openai_payload, "oai.json")) == 1
    assert len(extract_schema_targets(openapi_payload, "api.json")) == 1

    mcp_file = tmp_path / "mcp.json"
    oai_file = tmp_path / "oai.json"
    sarif_file = tmp_path / "out.sarif"
    mcp_file.write_text(json.dumps(mcp_payload), encoding="utf-8")
    oai_file.write_text(json.dumps(openai_payload), encoding="utf-8")

    assert cli_main(["check", str(oai_file), "--json"]) == 0
    rc = cli_main(["check", str(mcp_file), "--shrink", "--sarif", str(sarif_file)])
    assert rc == 1
    sarif_data = json.loads(sarif_file.read_text(encoding="utf-8"))
    assert sarif_data["version"] == "2.1.0"
    assert len(sarif_data["runs"][0]["results"]) >= 1


def test_schema_oracle_rfc8259_nan_literal_safety_pattern_properties_and_ascii_regex() -> None:
    from grammardiff.oracle import SchemaOracle

    ora_num = SchemaOracle({"type": "number", "minimum": 0, "maximum": 10})
    assert ora_num.is_valid_json_str("NaN") is False
    assert ora_num.is_valid_json_str("Infinity") is False
    assert ora_num.is_valid_json_str("-Infinity") is False
    assert ora_num.is_valid_instance(float("nan")) is False
    assert ora_num.is_valid_json_str("5.5") is True

    ora_const = SchemaOracle({"type": "object", "const": {"pattern": "100$"}})
    assert ora_const.is_valid_json_str('{"pattern":"100$"}') is True

    ora_prop_named_pattern = SchemaOracle(
        {
            "type": "object",
            "properties": {"pattern": {"type": "string", "const": "100$"}},
            "required": ["pattern"],
            "additionalProperties": False,
        }
    )
    assert ora_prop_named_pattern.is_valid_json_str('{"pattern":"100$"}') is True

    ora_pp = SchemaOracle(
        {
            "type": "object",
            "patternProperties": {"^[a-z]+$": {"type": "integer"}},
            "additionalProperties": False,
        }
    )
    assert ora_pp.is_valid_json_str('{"abc":1}') is True
    assert ora_pp.is_valid_json_str(json.dumps({"abc\n": 1})) is False

    ora_dig = SchemaOracle({"type": "string", "pattern": r"^\d+$"})
    assert ora_dig.is_valid_json_str('"23"') is True
    assert ora_dig.is_valid_json_str('"٢٣"') is False

