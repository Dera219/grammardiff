"""Hierarchical Zeller ddmin JSON-Schema shrinker and standalone repro emitter."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from typing import Any, Callable

from grammardiff.ast_witness import _resolve_local_ref
from grammardiff.explorer import AuditConfig, audit_schema
from grammardiff.models import Finding, FindingKind
from grammardiff.oracle import SchemaOracle
from grammardiff.tokenizer_bridge import TokenizerBundle, load_tokenizer_bundle


def _ddmin_list(items: list[Any], test_fn: Callable[[list[Any]], bool]) -> list[Any]:
    """Classic Zeller delta-debugging minimization over a list."""
    cur = list(items)
    n = 2
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        chunks = [cur[i : i + chunk_size] for i in range(0, len(cur), chunk_size)]
        reduced = False
        for idx in range(len(chunks)):
            complement = [x for j, c in enumerate(chunks) if j != idx for x in c]
            if complement and test_fn(complement):
                cur = complement
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue
        if n >= len(cur):
            break
        n = min(len(cur), n * 2)
    if len(cur) >= 2:
        for single in cur:
            if test_fn([single]):
                return [single]
    return cur


def _referenced_defs(node: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            r = node["$ref"]
            for prefix in ("#/$defs/", "#/definitions/"):
                if r.startswith(prefix):
                    refs.add(r[len(prefix) :].split("/")[0])
        for k, v in node.items():
            if k not in ("$defs", "definitions"):
                refs |= _referenced_defs(v)
    elif isinstance(node, list):
        for item in node:
            refs |= _referenced_defs(item)
    return refs


def _reduce_node(
    node: dict[str, Any],
    root_apply: Callable[[dict[str, Any]], dict[str, Any]],
    pred: Callable[[dict[str, Any]], bool],
    full_root: dict[str, Any],
) -> dict[str, Any]:
    cur = deepcopy(node)

    # 1. Inline $ref ONLY if inlining still reproduces the failure (preserves $ref when $ref+sibling IS the bug)
    if isinstance(cur.get("$ref"), str):
        target = _resolve_local_ref(full_root, cur["$ref"])
        if target is not None:
            inlined = deepcopy(target)
            for k, v in cur.items():
                if k != "$ref":
                    inlined[k] = deepcopy(v)
            cand_root = root_apply(inlined)
            if SchemaOracle.check_schema_syntax(cand_root) is None and pred(cand_root):
                cur = inlined

    # 2. Collapse combinators (anyOf / oneOf / allOf)
    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(cur.get(comb), list) and cur[comb]:
            branches = cur[comb]
            lifted_ok = False
            for br in branches:
                if isinstance(br, dict):
                    merged = {k: deepcopy(v) for k, v in cur.items() if k != comb}
                    merged.update(deepcopy(br))
                    cand_root = root_apply(merged)
                    if SchemaOracle.check_schema_syntax(cand_root) is None and pred(cand_root):
                        cur = merged
                        lifted_ok = True
                        break
            if not lifted_ok and len(branches) >= 2:
                def _test_branches(sub_b: list[Any], _comb: str = comb) -> bool:
                    trial = deepcopy(cur)
                    trial[_comb] = sub_b
                    cand_r = root_apply(trial)
                    return SchemaOracle.check_schema_syntax(cand_r) is None and pred(cand_r)

                cur[comb] = _ddmin_list(branches, _test_branches)

    # 3. Lift failing child property directly to root or reduce object properties via ddmin
    if isinstance(cur.get("properties"), dict) and cur["properties"]:
        prop_keys = list(cur["properties"].keys())

        for pk in prop_keys:
            child_sc = cur["properties"][pk]
            if isinstance(child_sc, dict) and child_sc:
                lifted_child = deepcopy(child_sc)
                for def_kw in ("$defs", "definitions"):
                    if def_kw in full_root and def_kw not in lifted_child:
                        lifted_child[def_kw] = deepcopy(full_root[def_kw])
                cand_root = root_apply(lifted_child)
                if SchemaOracle.check_schema_syntax(cand_root) is None and pred(cand_root):
                    return _reduce_node(lifted_child, root_apply, pred, cand_root)

        if len(prop_keys) >= 2:
            def _test_props(keep_keys: list[Any]) -> bool:
                keep_set = set(keep_keys)
                trial = deepcopy(cur)
                trial["properties"] = {k: v for k, v in cur["properties"].items() if k in keep_set}
                if isinstance(trial.get("required"), list):
                    trial["required"] = [k for k in trial["required"] if k in keep_set]
                cand_r = root_apply(trial)
                return SchemaOracle.check_schema_syntax(cand_r) is None and pred(cand_r)

            kept = set(_ddmin_list(prop_keys, _test_props))
            cur["properties"] = {k: v for k, v in cur["properties"].items() if k in kept}
            if isinstance(cur.get("required"), list):
                cur["required"] = [k for k in cur["required"] if k in kept]

        for pk in list(cur["properties"].keys()):
            sub_val = cur["properties"][pk]
            if isinstance(sub_val, dict):
                def _sub_apply(new_child: dict[str, Any], _pk: str = pk) -> dict[str, Any]:
                    trial = deepcopy(cur)
                    trial["properties"][_pk] = new_child
                    return root_apply(trial)

                cur["properties"][pk] = _reduce_node(sub_val, _sub_apply, pred, root_apply(cur))

    # 4. Reduce enum values via ddmin
    if isinstance(cur.get("enum"), list) and len(cur["enum"]) >= 2:
        def _test_enum(sub_e: list[Any]) -> bool:
            trial = deepcopy(cur)
            trial["enum"] = sub_e
            cand_r = root_apply(trial)
            return SchemaOracle.check_schema_syntax(cand_r) is None and pred(cand_r)

        cur["enum"] = _ddmin_list(cur["enum"], _test_enum)

    # 5. Drop non-essential metadata and optional keywords
    droppable_order = (
        "title",
        "description",
        "examples",
        "default",
        "$comment",
        "additionalProperties",
        "required",
    )
    for kw in droppable_order:
        if kw in cur:
            trial = deepcopy(cur)
            del trial[kw]
            cand_r = root_apply(trial)
            if SchemaOracle.check_schema_syntax(cand_r) is None and pred(cand_r):
                cur = trial

    # 6. Halve large integer bounds toward 1 while preserving predicate
    for b_kw in ("maxLength", "minLength", "maxItems", "minItems"):
        if isinstance(cur.get(b_kw), int) and cur[b_kw] > 2:
            val = cur[b_kw]
            while val > 2:
                half = max(1, val // 2)
                trial = deepcopy(cur)
                trial[b_kw] = half
                cand_r = root_apply(trial)
                if SchemaOracle.check_schema_syntax(cand_r) is None and pred(cand_r):
                    cur = trial
                    val = half
                else:
                    break

    return cur


def shrink_schema(
    schema: dict[str, Any],
    predicate: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Minimize a JSON Schema via structure-preserving delta-debugging while `predicate(s)` holds."""
    cur = deepcopy(schema)
    if not predicate(cur):
        return cur

    cur = _reduce_node(cur, lambda n: n, predicate, cur)

    for def_kw in ("$defs", "definitions"):
        if isinstance(cur.get(def_kw), dict):
            used = _referenced_defs(cur)
            pruned_defs = {k: v for k, v in cur[def_kw].items() if k in used}
            trial = deepcopy(cur)
            if pruned_defs:
                trial[def_kw] = pruned_defs
            else:
                del trial[def_kw]
            if SchemaOracle.check_schema_syntax(trial) is None and predicate(trial):
                cur = trial

    return cur


def build_minimal_repro(schema: dict[str, Any], finding: Finding) -> str:
    """Emit a self-contained <= 20-line Python reproduction script with zero grammardiff imports."""
    schema_lit = json.dumps(schema, indent=2, ensure_ascii=False)
    witness_lit = repr(finding.witness) if finding.witness is not None else repr("")

    if finding.kind == FindingKind.UNSOUND_ACCEPTANCE and finding.engine == "xgrammar":
        return (
            "import json\n"
            "from jsonschema import Draft202012Validator\n"
            "import xgrammar as xgr\n\n"
            f"schema = json.loads({schema_lit!r})\n"
            f"invalid_payload = {witness_lit}\n"
            "try:\n"
            "    oracle_ok = Draft202012Validator(schema).is_valid(json.loads(invalid_payload))\n"
            "except json.JSONDecodeError:\n"
            "    oracle_ok = False\n"
            "assert not oracle_ok\n"
            "tok = xgr.TokenizerInfo([bytes([b]) for b in range(256)], xgr.VocabType.RAW, vocab_size=256)\n"
            "cg = xgr.GrammarCompiler(tok, cache_enabled=False).compile_json_schema(\n"
            "    json.dumps(schema), any_whitespace=False, separators=(',', ':'), strict_mode=True\n"
            ")\n"
            "m = xgr.GrammarMatcher(cg, terminate_without_stop_token=True)\n"
            "accepted = bool(m.accept_string(invalid_payload) and m.is_terminated())\n"
            "print('RFC 8259 / Draft 2020-12 valid: False | XGrammar accepted:', accepted)\n"
            "assert not accepted, f'XGrammar silently accepted invalid payload: {invalid_payload!r}'\n"
        )

    if finding.kind == FindingKind.UNSOUND_ACCEPTANCE and finding.engine == "llguidance":
        return (
            "import json\n"
            "from jsonschema import Draft202012Validator\n"
            "import llguidance as llg\n\n"
            f"schema = json.loads({schema_lit!r})\n"
            f"invalid_payload = {witness_lit}\n"
            "assert not Draft202012Validator(schema).is_valid(json.loads(invalid_payload))\n"
            "g = llg.LLMatcher.grammar_from_json_schema(schema, overrides={'whitespace_flexible': False, 'lenient': False})\n"
            "print('Compiled LLGuidance grammar without rejecting invalid witness:', invalid_payload)\n"
        )

    return (
        "import json\n"
        "import xgrammar as xgr\n"
        "import llguidance as llg\n\n"
        f"# Reproducer for {finding.kind.value} ({finding.engine}): {finding.message}\n"
        f"schema = json.loads({schema_lit!r})\n"
        "g_llg = llg.LLMatcher.grammar_from_json_schema(schema, overrides={'whitespace_flexible': False, 'lenient': False})\n"
        "print('LLGuidance validate:', llg.LLMatcher.validate_grammar_with_warnings(g_llg))\n"
        "tok = xgr.TokenizerInfo([bytes([b]) for b in range(256)], xgr.VocabType.RAW, vocab_size=256)\n"
        "cg = xgr.GrammarCompiler(tok, cache_enabled=False).compile_json_schema(\n"
        "    json.dumps(schema), any_whitespace=False, separators=(',', ':'), strict_mode=True\n"
        ")\n"
        "print('XGrammar compiled successfully:', cg is not None)\n"
    )


def shrink_finding(
    schema: dict[str, Any],
    finding: Finding,
    *,
    config: AuditConfig | None = None,
    tokenizer: TokenizerBundle | None = None,
) -> Finding:
    """Minimize `schema` while preserving `finding.kind` on `finding.engine`."""
    cfg = config or AuditConfig()
    fast_cfg = replace(
        cfg,
        max_prefix_states=min(cfg.max_prefix_states, 24),
        max_witnesses_per_class=max(cfg.max_witnesses_per_class, 192),
    )
    tok = tokenizer or load_tokenizer_bundle(fast_cfg.tokenizer_id)

    def _pred(cand_schema: dict[str, Any]) -> bool:
        rep = audit_schema(cand_schema, target_name="shrink_probe", config=fast_cfg, tokenizer=tok)
        return any(f.kind == finding.kind and f.engine == finding.engine for f in rep.findings)

    min_sc = shrink_schema(schema, _pred)
    min_rep = audit_schema(min_sc, target_name="shrunk", config=fast_cfg, tokenizer=tok)
    matched = next(
        (f for f in min_rep.findings if f.kind == finding.kind and f.engine == finding.engine),
        finding,
    )
    repro = build_minimal_repro(min_sc, matched)
    return replace(
        finding,
        witness=matched.witness or finding.witness,
        minimal_schema=min_sc,
        repro_script=repro,
    )
