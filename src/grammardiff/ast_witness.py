"""Draft 2020-12 AST boundary witness synthesizer (valid and 1-edit invalid probes)."""

from __future__ import annotations

from copy import deepcopy
from itertools import zip_longest
import json
import math
from typing import Any

from grammardiff.oracle import SchemaOracle


def _compact_json(val: Any) -> str:
    return json.dumps(val, separators=(",", ":"), ensure_ascii=False)


def _resolve_local_ref(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def synthesize_base_instance(
    node: dict[str, Any],
    root: dict[str, Any],
    depth: int = 0,
    seen_refs: frozenset[str] = frozenset(),
) -> Any:
    """Construct a best-effort valid Python value for a JSON Schema node."""
    if depth > 12:
        return None

    if "const" in node:
        return deepcopy(node["const"])
    if "enum" in node and isinstance(node["enum"], list) and node["enum"]:
        return deepcopy(node["enum"][0])

    if "$ref" in node and isinstance(node["$ref"], str):
        ref = node["$ref"]
        if ref not in seen_refs:
            target = _resolve_local_ref(root, ref)
            if target is not None:
                merged = dict(target)
                for k, v in node.items():
                    if k != "$ref":
                        merged[k] = v
                return synthesize_base_instance(merged, root, depth + 1, seen_refs | {ref})

    if "allOf" in node and isinstance(node["allOf"], list) and node["allOf"]:
        merged_all: dict[str, Any] = {}
        for sub in node["allOf"]:
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if k == "properties" and "properties" in merged_all:
                        merged_all["properties"] = {**merged_all["properties"], **v}
                    elif k == "required" and "required" in merged_all:
                        merged_all["required"] = list(dict.fromkeys([*merged_all["required"], *v]))
                    else:
                        merged_all[k] = v
        for k, v in node.items():
            if k != "allOf":
                merged_all[k] = v
        return synthesize_base_instance(merged_all, root, depth + 1, seen_refs)

    for comb in ("anyOf", "oneOf"):
        if comb in node and isinstance(node[comb], list) and node[comb]:
            for sub in node[comb]:
                if isinstance(sub, dict):
                    return synthesize_base_instance(sub, root, depth + 1, seen_refs)

    ntype = node.get("type")
    if isinstance(ntype, list) and ntype:
        ntype = ntype[0]

    if ntype is None:
        if "properties" in node or "required" in node:
            ntype = "object"
        elif "items" in node or "prefixItems" in node:
            ntype = "array"
        elif "minLength" in node or "maxLength" in node or "pattern" in node:
            ntype = "string"
        elif "minimum" in node or "maximum" in node or "multipleOf" in node:
            ntype = "integer"

    if ntype == "null":
        return None
    if ntype == "boolean":
        return True
    if ntype in ("integer", "number"):
        step = node.get("multipleOf")
        lo: float | None = None
        if "minimum" in node:
            lo = float(node["minimum"])
        if "exclusiveMinimum" in node:
            ex_lo = float(node["exclusiveMinimum"])
            lo = ex_lo + (float(step) if step else (1.0 if ntype == "integer" else 0.5))
        hi: float | None = None
        if "maximum" in node:
            hi = float(node["maximum"])
        if "exclusiveMaximum" in node:
            ex_hi = float(node["exclusiveMaximum"])
            hi = ex_hi - (float(step) if step else (1.0 if ntype == "integer" else 0.5))

        val = 1.0
        if lo is not None:
            val = lo
        elif hi is not None:
            val = hi

        if step:
            s_val = float(step)
            if s_val > 0:
                val = math.ceil(val / s_val - 1e-12) * s_val
        return int(round(val)) if ntype == "integer" else float(val)

    if ntype == "string":
        min_len = int(node.get("minLength", 0))
        max_len = int(node.get("maxLength", max(min_len, 2)))
        target_len = min(max(min_len, 1 if max_len >= 1 else 0), max_len)
        pat = node.get("pattern")
        if isinstance(pat, str):
            for sample in ("a", "abc", "ab", "A", "ABC", "123", "a1", "test", "2026-12-31", ""):
                if min_len <= len(sample) <= max_len:
                    try:
                        if SchemaOracle(node).is_valid_instance(sample):
                            return sample
                    except Exception:
                        pass
        return "a" * target_len

    if ntype == "array":
        out_arr: list[Any] = []
        prefix_items = node.get("prefixItems")
        if isinstance(prefix_items, list):
            for p_sub in prefix_items:
                if isinstance(p_sub, dict):
                    out_arr.append(synthesize_base_instance(p_sub, root, depth + 1, seen_refs))
        min_items = int(node.get("minItems", 0))
        if node.get("uniqueItems"):
            min_items = max(min_items, 2)
        if "contains" in node and isinstance(node["contains"], dict):
            min_c = int(node.get("minContains", 1))
            c_val = synthesize_base_instance(node["contains"], root, depth + 1, seen_refs)
            for _ in range(min_c):
                out_arr.append(deepcopy(c_val))
        item_schema = node.get("items")
        idx = 0
        while len(out_arr) < min_items:
            if isinstance(item_schema, dict):
                cand = synthesize_base_instance(item_schema, root, depth + 1, seen_refs)
                if node.get("uniqueItems") and cand in out_arr:
                    if isinstance(cand, (int, float)) and not isinstance(cand, bool):
                        cand = cand + idx + 1
                    elif isinstance(cand, str):
                        cand = f"{cand}{idx}"
                out_arr.append(cand)
            else:
                out_arr.append(idx)
            idx += 1
        return out_arr

    if ntype == "object":
        props = node.get("properties", {})
        req = node.get("required", [])
        out_obj: dict[str, Any] = {}
        req_set = set(req) if isinstance(req, list) else set()
        min_props = int(node.get("minProperties", 0))
        ordered_keys: list[str] = []
        if isinstance(props, dict):
            for k in props:
                if k in req_set:
                    ordered_keys.append(k)
            for k in req if isinstance(req, list) else []:
                if k not in ordered_keys:
                    ordered_keys.append(k)
            for k in props:
                if k not in ordered_keys and len(ordered_keys) < max(min_props, 1):
                    ordered_keys.append(k)
            for k in ordered_keys:
                sub = props.get(k, {})
                if isinstance(sub, dict):
                    out_obj[k] = synthesize_base_instance(sub, root, depth + 1, seen_refs)
                else:
                    out_obj[k] = 1
        idx = 0
        while len(out_obj) < min_props:
            k = f"k{idx}"
            if k not in out_obj:
                out_obj[k] = 1
            idx += 1
        return out_obj

    return {}


def _order_object_keys(obj: dict[str, Any], props: dict[str, Any]) -> dict[str, Any]:
    ordered: dict[str, Any] = {}
    for k in props:
        if k in obj:
            ordered[k] = obj[k]
    for k, v in obj.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


_SENTINEL = object()


def _has_bounded_string_anywhere(node: Any) -> bool:
    if isinstance(node, dict):
        if "minLength" in node or "maxLength" in node:
            return True
        return any(_has_bounded_string_anywhere(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_bounded_string_anywhere(x) for x in node)
    return False


def _local_mutations(
    node: dict[str, Any],
    root: dict[str, Any],
    depth: int = 0,
    seen_refs: frozenset[str] = frozenset(),
) -> list[Any]:
    """Generate targeted boundary values (both valid and 1-edit invalid) with round-robin fairness."""
    if depth > 10:
        return []

    candidates: list[Any] = []
    base = synthesize_base_instance(node, root, depth, seen_refs)
    candidates.append(base)

    if "const" in node:
        c = node["const"]
        candidates.append(deepcopy(c))
        if isinstance(c, str):
            candidates.extend([c + "x", c.lower(), c.upper()])
        elif isinstance(c, (int, float)) and not isinstance(c, bool):
            candidates.extend([c + 1, c - 1])

    if "enum" in node and isinstance(node["enum"], list):
        for item in node["enum"]:
            candidates.append(deepcopy(item))
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                candidates.append(item + 1)
            elif isinstance(item, str):
                candidates.append(item + "_bad")

    eff = dict(node)
    if "$ref" in node and isinstance(node["$ref"], str) and node["$ref"] not in seen_refs:
        target = _resolve_local_ref(root, node["$ref"])
        if target is not None:
            merged = dict(target)
            for k, v in node.items():
                if k != "$ref":
                    merged[k] = v
            eff = merged

    for kw, delta_list in (
        ("minimum", (-1, -0.01, 0, 1)),
        ("maximum", (1, 0.01, 0, -1)),
        ("exclusiveMinimum", (-1, 0, 0.01, 1)),
        ("exclusiveMaximum", (1, 0, -0.01, -1)),
    ):
        if kw in eff and isinstance(eff[kw], (int, float)):
            bound = eff[kw]
            for d in delta_list:
                val = bound + d
                if eff.get("type") == "integer":
                    if isinstance(d, int):
                        candidates.append(int(val))
                else:
                    candidates.append(val)

    if "multipleOf" in eff and isinstance(eff["multipleOf"], (int, float)):
        m = eff["multipleOf"]
        if m > 0:
            candidates.extend([m + (1 if eff.get("type") == "integer" else m * 0.5), 0, m, 2 * m, -m])

    if "minLength" in eff or "maxLength" in eff or eff.get("type") == "string" or "pattern" in eff:
        min_l = int(eff.get("minLength", 0))
        max_l = int(eff.get("maxLength", min_l + 4))
        priority_lengths = [max_l + 1, max(0, min_l - 1), min_l, max_l, max_l + 2, 0]
        seen_l: set[int] = set()
        for length in priority_lengths:
            if 0 <= length <= 64 and length not in seen_l:
                seen_l.add(length)
                candidates.append("a" * length)
                candidates.append("\u00e9" * length)
        # Valid JSON escape sequence probe inside string length bounds
        if min_l <= 1 <= max_l:
            candidates.append("\n")
            candidates.append('"')
        elif min_l <= 3 <= max_l:
            candidates.append("a\nb")
        if "pattern" in eff and isinstance(eff["pattern"], str):
            for s in ("abc\n", "ABC", "123", "", " ", "abc", "a_b"):
                candidates.append(s)

    if eff.get("type") == "array" or any(k in eff for k in ("items", "prefixItems", "uniqueItems", "contains")):
        item_schema = eff.get("items") if isinstance(eff.get("items"), dict) else {}
        elem_a = synthesize_base_instance(item_schema, root, depth + 1, seen_refs) if item_schema else 1
        elem_b: Any = (elem_a + 1) if (isinstance(elem_a, (int, float)) and not isinstance(elem_a, bool)) else f"{elem_a}_2"
        candidates.extend([[elem_a, deepcopy(elem_a)], [elem_a, elem_b], [], [elem_a]])
        for k_bound in ("minItems", "maxItems"):
            if k_bound in eff and isinstance(eff[k_bound], int):
                b_cnt = eff[k_bound]
                for cnt in (b_cnt + 1, max(0, b_cnt - 1), b_cnt):
                    if cnt <= 24:
                        candidates.append([elem_a if not eff.get("uniqueItems") else (idx + 1) for idx in range(cnt)])
        if "contains" in eff and isinstance(eff["contains"], dict):
            c_elem = synthesize_base_instance(eff["contains"], root, depth + 1, seen_refs)
            min_c = int(eff.get("minContains", 1))
            max_c = int(eff.get("maxContains", min_c + 1))
            non_c = elem_b if elem_b != c_elem else "__non_match__"
            for cnt in (max(0, min_c - 1), max_c + 1, 0, min_c, max_c):
                if 0 <= cnt <= 16:
                    candidates.append([deepcopy(c_elem) for _ in range(cnt)] + [deepcopy(non_c)])
        if isinstance(eff.get("prefixItems"), list):
            p_base = [
                synthesize_base_instance(sub, root, depth + 1, seen_refs) if isinstance(sub, dict) else 1
                for sub in eff["prefixItems"]
            ]
            candidates.append([*p_base, "extra_tail"])
            if p_base:
                candidates.append(p_base[:-1])
            candidates.append(p_base)

    if eff.get("type") == "object" or "properties" in eff or "required" in eff:
        props = eff.get("properties") if isinstance(eff.get("properties"), dict) else {}
        base_obj = _order_object_keys(base, props) if isinstance(base, dict) else {}
        candidates.append(deepcopy(base_obj))
        with_extra = deepcopy(base_obj)
        with_extra["__unexpected_prop__"] = 1
        candidates.append(with_extra)
        if isinstance(eff.get("required"), list):
            for req_k in eff["required"]:
                if req_k in base_obj:
                    dropped = deepcopy(base_obj)
                    del dropped[req_k]
                    candidates.append(dropped)

        per_prop_streams: list[list[dict[str, Any]]] = []
        for prop_k, prop_sub in props.items():
            if isinstance(prop_sub, dict):
                prop_spliced: list[dict[str, Any]] = []
                for child_mut in _local_mutations(prop_sub, root, depth + 1, seen_refs)[:16]:
                    spliced = deepcopy(base_obj)
                    spliced[prop_k] = child_mut
                    prop_spliced.append(_order_object_keys(spliced, props))
                if prop_spliced:
                    per_prop_streams.append(prop_spliced)

        for row in zip_longest(*per_prop_streams, fillvalue=_SENTINEL):
            for item in row:
                if item is not _SENTINEL:
                    candidates.append(item)

    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(eff.get(comb), list):
            for sub in eff[comb][:12]:
                if isinstance(sub, dict):
                    candidates.extend(_local_mutations(sub, root, depth + 1, seen_refs)[:12])

    candidates.extend([None, True, False, 0, 1, -1, 1.5, "", "a", [], {}])
    return candidates


def generate_boundary_witnesses(
    schema: dict[str, Any],
    oracle: SchemaOracle,
    *,
    include_reordered_keys: bool = False,
    max_per_class: int = 192,
) -> tuple[list[str], list[str]]:
    """Return (valid_json_strings, invalid_json_strings) verified by Draft 2020-12 oracle."""
    raw_instances = _local_mutations(schema, schema, depth=0)
    valid_seen: dict[str, None] = {}
    invalid_seen: dict[str, None] = {}

    # Inject raw illegal RFC 8259 control-byte string probes (0x00 NUL, 0x09 TAB) when strings exist
    if schema.get("type") == "string" or _has_bounded_string_anywhere(schema):
        for raw_bad in ('"\t"', '"a\tb"', '"\x00"'):
            if not oracle.is_valid_json_str(raw_bad) and len(invalid_seen) < max_per_class:
                invalid_seen[raw_bad] = None

    for inst in raw_instances:
        try:
            s = _compact_json(inst)
        except (TypeError, ValueError):
            continue
        if oracle.is_valid_instance(inst):
            if len(valid_seen) < max_per_class:
                valid_seen[s] = None
            if include_reordered_keys and isinstance(inst, dict) and len(inst) >= 2 and len(valid_seen) < max_per_class:
                rev_obj = {k: inst[k] for k in reversed(list(inst.keys()))}
                valid_seen[_compact_json(rev_obj)] = None
        else:
            if len(invalid_seen) < max_per_class:
                invalid_seen[s] = None

    # Inject object-wrapped raw control-byte probe when a property uses minLength/maxLength
    if valid_seen and _has_bounded_string_anywhere(schema):
        sample0 = next(iter(valid_seen))
        if '"a"' in sample0:
            corrupted_ctrl = sample0.replace('"a"', '"\t"', 1)
            if not oracle.is_valid_json_str(corrupted_ctrl) and len(invalid_seen) < max_per_class:
                invalid_seen[corrupted_ctrl] = None

    return list(valid_seen.keys()), list(invalid_seen.keys())
