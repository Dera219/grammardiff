r"""Regression and v0.2.0 tests: RFC 8259 SchemaOracle fixes, BPE Trajectory-Support Schism, GRPO IS-collapse, and Unpaired UTF-16 Surrogates."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from grammardiff import (
    AuditConfig,
    FindingKind,
    __version__,
    audit_schema,
    audit_trajectory_schism,
    run_unicode_and_escape_probes,
)
from grammardiff.backends.base import create_backend_sessions
from grammardiff.cli import main as cli_main
from grammardiff.explorer import _is_pure_negative_zero_divergence
from grammardiff.oracle import SchemaOracle
from grammardiff.tokenizer_bridge import load_tokenizer_bundle


@pytest.fixture(scope="module")
def tok_bundle():
    return load_tokenizer_bundle("builtin:byte-bpe")


def test_version_v021() -> None:
    assert __version__ == "0.2.1"


def test_schema_oracle_rejects_nan_and_infinity() -> None:
    """OSS-GRAMMARDIFF-01 regression: NaN / Infinity must be rejected per RFC 8259."""
    oracle = SchemaOracle({"type": "number", "minimum": 0, "maximum": 10})
    assert oracle.is_valid_json_str("5.25")
    assert not oracle.is_valid_json_str("NaN")
    assert not oracle.is_valid_json_str("Infinity")
    assert not oracle.is_valid_json_str("-Infinity")
    assert not oracle.is_valid_instance(float("nan"))
    assert not oracle.is_valid_instance(float("inf"))


def test_schema_oracle_const_literal_pattern_and_ecma262_digits() -> None:
    """OSS-GRAMMARDIFF-02 regression: data-literal 'pattern' keys, patternProperties $, and ASCII \\d."""
    sc_const = {"type": "object", "const": {"pattern": "100$"}}
    oracle_const = SchemaOracle(sc_const)
    assert oracle_const.is_valid_json_str('{"pattern":"100$"}')

    sc_pp = {"type": "object", "patternProperties": {"^[a-z]+$": {"type": "integer"}}, "additionalProperties": False}
    oracle_pp = SchemaOracle(sc_pp)
    assert oracle_pp.is_valid_json_str('{"abc":1}')
    assert not oracle_pp.is_valid_json_str('{"abc\\n":1}')

    sc_digits = {"type": "string", "pattern": "^\\d+$"}
    oracle_digits = SchemaOracle(sc_digits)
    assert oracle_digits.is_valid_json_str('"12345"')
    # Arabic-Indic digits U+0662 U+0663 must NOT match ECMA-262 \d
    assert not oracle_digits.is_valid_json_str('"٢٣"')

    sc_class_digits = {"type": "string", "pattern": "^[\\d_]+$"}
    oracle_cd = SchemaOracle(sc_class_digits)
    assert oracle_cd.is_valid_json_str('"12_34"')
    assert not oracle_cd.is_valid_json_str('"٢_٣"')


def test_ecma262_empty_character_classes_and_inclass_negated_escapes() -> None:
    """OSS-GRAMMARDIFF-03: ECMA-262 [] / [^] empty character classes and [\\D] / [\\W] inside classes."""
    assert SchemaOracle.check_schema_syntax({"type": "string", "pattern": "^[]$"}) is None
    assert SchemaOracle.check_schema_syntax({"type": "string", "pattern": "^[^]+$"}) is None
    assert SchemaOracle.check_schema_syntax({"type": "string", "pattern": "["}) is not None

    oracle_empty = SchemaOracle({"type": "string", "pattern": "^[]$"})
    assert not oracle_empty.is_valid_json_str('""')
    assert not oracle_empty.is_valid_json_str('"]"')

    oracle_empty_star = SchemaOracle({"type": "string", "pattern": "^[]*$"})
    assert oracle_empty_star.is_valid_json_str('""')
    assert not oracle_empty_star.is_valid_json_str('"]"')

    oracle_compound = SchemaOracle({"type": "string", "pattern": "[]$]+"})
    assert not oracle_compound.is_valid_json_str('"]"')
    assert not oracle_compound.is_valid_json_str('"]$"')

    oracle_any = SchemaOracle({"type": "string", "pattern": "^[^]+$"})
    assert oracle_any.is_valid_json_str('"a\\nb"')
    assert not oracle_any.is_valid_json_str('""')

    oracle_inclass_d = SchemaOracle({"type": "string", "pattern": "^[\\D]+$"})
    assert oracle_inclass_d.is_valid_json_str('"٢٣"')
    assert not oracle_inclass_d.is_valid_json_str('"23"')

    oracle_neg_inclass_d = SchemaOracle({"type": "string", "pattern": "^[^\\D]+$"})
    assert oracle_neg_inclass_d.is_valid_json_str('"23"')
    assert not oracle_neg_inclass_d.is_valid_json_str('"٢٣"')

    oracle_inclass_w = SchemaOracle({"type": "string", "pattern": "^[\\W]+$"})
    assert oracle_inclass_w.is_valid_json_str('"αβ!"')
    assert not oracle_inclass_w.is_valid_json_str('"a_1"')


def test_negative_zero_filter_rejects_illegal_leading_zeros_and_float_leaks(tok_bundle) -> None:
    """OSS-GRAMMARDIFF-04: _is_pure_negative_zero_divergence must never suppress -00, -0.0 (on int), or -0abc."""
    sc_int = {"type": "integer", "minimum": 0}
    sessions = create_backend_sessions(("xgrammar", "llguidance"), tok_bundle, sc_int, compact_whitespace=True)
    xm = sessions["xgrammar"].new_matcher()
    lm = sessions["llguidance"].new_matcher()

    extra_tokens = (b"-0", b"-00", b"-0.0", b"-0abc")
    base_n = len(tok_bundle.decoded_vocab)
    ext_tok = replace(
        tok_bundle,
        vocab_size=base_n + len(extra_tokens),
        decoded_vocab=tok_bundle.decoded_vocab + extra_tokens,
    )
    tid_neg0 = base_n
    tid_neg00 = base_n + 1
    tid_neg0_float = base_n + 2
    tid_neg0_abc = base_n + 3

    assert _is_pure_negative_zero_divergence([(tid_neg0, 0, 1)], xm, lm, ext_tok) is True
    assert _is_pure_negative_zero_divergence([(tid_neg00, 0, 1)], xm, lm, ext_tok) is False
    assert _is_pure_negative_zero_divergence([(tid_neg0_float, 0, 1)], xm, lm, ext_tok) is False
    assert _is_pure_negative_zero_divergence([(tid_neg0_abc, 0, 1)], xm, lm, ext_tok) is False


def test_strict_lexical_surfaces_xgrammar_unpaired_surrogate(tok_bundle) -> None:
    """GD012: XGrammar accepts lone unpaired UTF-16 surrogate '\\ud800' on string schemas; LLGuidance rejects."""
    sc_str = {"type": "string"}
    rep = audit_schema(sc_str, config=AuditConfig(strict_lexical=True), tokenizer=tok_bundle)
    surr = [f for f in rep.findings if f.kind == FindingKind.UNPAIRED_UNICODE_SURROGATE]
    assert len(surr) == 1
    assert surr[0].engine == "xgrammar"

    probes, unsound = run_unicode_and_escape_probes(tok_bundle)
    assert unsound == ["xgrammar"]
    p_hi = next(p for p in probes if p.probe_name == "unpaired_high_surrogate_uD800")
    assert p_hi.xgrammar_accepted is True
    assert p_hi.llguidance_accepted is False
    assert p_hi.engines_disagree is True


def test_bpe_trajectory_support_schism_and_grpo_collapse_and_cli(tok_bundle, tmp_path: Path) -> None:
    """GD011: Verify 104,509,440 vs 1 BPE path schism and CLI `trajectory` JSON output."""
    schema = {
        "type": "object",
        "properties": {
            "id": {"type": "integer", "const": 100},
            "name": {"type": "string", "const": "alpha"},
            "active": {"type": "boolean", "const": True},
            "tags": {
                "type": "array",
                "prefixItems": [
                    {"type": "string", "const": "a"},
                    {"type": "string", "const": "b"},
                ],
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "required": ["id", "name", "active", "tags"],
        "additionalProperties": False,
    }
    trep = audit_trajectory_schism(schema, target_name="det_tool_56b", tokenizer=tok_bundle, max_witnesses=1)
    assert trep.max_support_schism_ratio >= 1e7
    assert trep.xgrammar_total_ff_contradictions >= 20
    assert trep.llguidance_total_ff_contradictions == 0

    x_st = next(s for s in trep.witness_stats if s.engine == "xgrammar")
    l_st = next(s for s in trep.witness_stats if s.engine == "llguidance")
    assert x_st.bitmask_valid_bpe_paths == 104_509_440
    assert l_st.bitmask_valid_bpe_paths == 1
    assert x_st.grpo_unmasked_clip_saturation_rate > 0.80
    assert x_st.grpo_consistent_clip_saturation_rate < 0.30

    sc_file = tmp_path / "det_tool.json"
    sc_file.write_text(json.dumps(schema), encoding="utf-8")
    assert cli_main(["trajectory", str(sc_file), "--max-witnesses", "1"]) == 0
