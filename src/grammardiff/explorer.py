"""Three-surface differential verifier and rollback prefix-DAG explorer."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grammardiff.ast_witness import generate_boundary_witnesses
from grammardiff.backends.base import BackendMatcher, BackendSession, create_backend_sessions
from grammardiff.models import (
    AuditReport,
    EngineCompileStatus,
    EngineProfile,
    Finding,
    FindingKind,
    Severity,
)
from grammardiff.oracle import SchemaOracle
from grammardiff.tokenizer_bridge import BUILTIN_TOKENIZER_ID, TokenizerBundle, load_tokenizer_bundle


@dataclass(frozen=True)
class AuditConfig:
    backends: tuple[str, ...] = ("xgrammar", "llguidance")
    tokenizer_id: str = BUILTIN_TOKENIZER_ID
    compact_whitespace: bool = True
    any_order: bool = False
    lenient: bool = False
    strict_lexical: bool = False
    max_witnesses_per_class: int = 192
    max_prefix_states: int = 64
    max_prefix_depth: int = 12
    branch_width: int = 8
    max_compile_ms: float = 1000.0
    max_findings_per_kind: int = 5


def extract_schema_targets(payload: Any, source_name: str = "schema.json") -> list[tuple[str, dict[str, Any]]]:
    """Unwrap raw JSON Schema, MCP tool lists, OpenAI tool arrays, or OpenAPI v3 specs."""
    targets: list[tuple[str, dict[str, Any]]] = []

    if isinstance(payload, list):
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("inputSchema"), dict):
                tname = str(item.get("name", f"tool_{idx}"))
                targets.append((f"{source_name}#mcp:{tname}", item["inputSchema"]))
            elif isinstance(item.get("function"), dict) and isinstance(item["function"].get("parameters"), dict):
                tname = str(item["function"].get("name", f"fn_{idx}"))
                targets.append((f"{source_name}#openai:{tname}", item["function"]["parameters"]))
            elif isinstance(item.get("parameters"), dict) and "name" in item:
                targets.append((f"{source_name}#fn:{item['name']}", item["parameters"]))
            else:
                targets.append((f"{source_name}[{idx}]", item))
        return targets

    if isinstance(payload, dict):
        if isinstance(payload.get("tools"), list) and "type" not in payload and "properties" not in payload:
            return extract_schema_targets(payload["tools"], source_name)
        comps = payload.get("components")
        if isinstance(comps, dict) and isinstance(comps.get("schemas"), dict) and ("openapi" in payload or "swagger" in payload):
            for sname, sbody in comps["schemas"].items():
                if isinstance(sbody, dict):
                    targets.append((f"{source_name}#components.schemas.{sname}", sbody))
            return targets
        if isinstance(payload.get("inputSchema"), dict) and "type" not in payload:
            tname = str(payload.get("name", "tool"))
            return [(f"{source_name}#mcp:{tname}", payload["inputSchema"])]
        if isinstance(payload.get("function"), dict) and isinstance(payload["function"].get("parameters"), dict):
            tname = str(payload["function"].get("name", "fn"))
            return [(f"{source_name}#openai:{tname}", payload["function"]["parameters"])]
        return [(source_name, payload)]

    return []


def _bit_is_set(bitmask: NDArray[np.int32], tid: int) -> bool:
    return bool((int(bitmask[0, tid // 32]) >> (tid % 32)) & 1)


def _count_allowed_non_special(
    bitmask: NDArray[np.int32],
    vocab_size: int,
    special_ids: frozenset[int],
) -> int:
    u32 = bitmask[0].view(np.uint32).copy()
    rem = vocab_size % 32
    if rem:
        u32[-1] &= np.uint32((1 << rem) - 1)
    for sid in special_ids:
        if 0 <= sid < vocab_size:
            u32[sid // 32] &= ~np.uint32(1 << (sid % 32))
    return int(np.unpackbits(u32.view(np.uint8)).sum())


def _is_pure_del_0x7f_divergence(
    sem_diffs: list[tuple[int, int, int]],
    tokenizer: TokenizerBundle,
) -> bool:
    """Return True iff every diverging token has xgr=1, llg=0 and contains ASCII DEL (0x7F)."""
    decoded = tokenizer.decoded_vocab
    for tid, xb, lb in sem_diffs:
        if not (xb == 1 and lb == 0 and b"\x7f" in decoded[tid]):
            return False
    return True


def _build_single_byte_token_map(tokenizer: TokenizerBundle) -> dict[int, int]:
    byte_map: dict[int, int] = {}
    for tid, tb in enumerate(tokenizer.decoded_vocab):
        if len(tb) == 1 and tid not in tokenizer.special_token_ids and tb[0] not in byte_map:
            byte_map[tb[0]] = tid
    return byte_map


def _matcher_accepts_byte_seq(
    m: BackendMatcher,
    seq: bytes,
    byte_tids: dict[int, int],
) -> bool | None:
    """Test whether matcher `m` accepts `seq` byte-by-byte at its current state, then roll back."""
    tids: list[int] = []
    for b in seq:
        btid = byte_tids.get(b)
        if btid is None:
            return None
        tids.append(btid)

    accepted = 0
    try:
        for btid in tids:
            if not m.accept_token(btid):
                return False
            accepted += 1
        return True
    finally:
        if accepted > 0:
            m.rollback(accepted)


_VALID_POST_NEG_ZERO_BYTES = frozenset(b" \t\r\n,}]")


def _is_pure_negative_zero_divergence(
    sem_diffs: list[tuple[int, int, int]],
    xm: BackendMatcher,
    lm: BackendMatcher,
    tokenizer: TokenizerBundle,
) -> bool:
    """Prove behaviorally whether a bitmask diff is solely RFC 8259 `-0` integer handling.

    Rejects illegal leading zeros (`-00`..`-09`), float leaks on integer schemas (`-0.0`, `-0e5`),
    and malformed trailers (`-0abc`), even when single-byte `-` is absent from `sem_diffs`.
    """
    decoded = tokenizer.decoded_vocab
    byte_tids = _build_single_byte_token_map(tokenizer)

    for tid, xb, lb in sem_diffs:
        if not (xb == 0 and lb == 1):
            return False
        tb = decoded[tid]
        if tb == b"-":
            continue
        if tb.startswith(b"-0"):
            rest = tb[2:]
            # RFC 8259 forbids leading zeros (`-00`..`-09`) unconditionally
            if rest and rest[0] in b"0123456789":
                return False
            # Verify positive counterpart `b"0" + rest` is accepted by XGrammar at this exact state
            pos_ok = _matcher_accepts_byte_seq(xm, b"0" + rest, byte_tids)
            if pos_ok is False:
                return False
            if pos_ok is None and any(b not in _VALID_POST_NEG_ZERO_BYTES for b in rest):
                return False
        else:
            return False

    # Confirm non-negative numeric context on both engines: XGrammar allows `0` & blocks `-1`;
    # LLGuidance allows `-0` & blocks `-1` and `-00`.
    xm_allows_zero = _matcher_accepts_byte_seq(xm, b"0", byte_tids)
    if xm_allows_zero is False:
        return False
    if _matcher_accepts_byte_seq(xm, b"-1", byte_tids) is True:
        return False
    if _matcher_accepts_byte_seq(lm, b"-0", byte_tids) is False:
        return False
    if _matcher_accepts_byte_seq(lm, b"-1", byte_tids) is True:
        return False
    if _matcher_accepts_byte_seq(lm, b"-00", byte_tids) is True:
        return False
    return True


def _diff_bitmasks_quotient(
    xbm: NDArray[np.int32],
    lbm: NDArray[np.int32],
    xm: BackendMatcher,
    lm: BackendMatcher,
    tokenizer: TokenizerBundle,
) -> tuple[list[tuple[int, int, int]], int]:
    """Return (semantic_diffs[(tid, x_bit, l_bit)], benign_ff_pruned_count)."""
    vocab_size = tokenizer.vocab_size
    xor_words = (xbm[0].view(np.uint32) ^ lbm[0].view(np.uint32)).copy()
    rem = vocab_size % 32
    if rem:
        xor_words[-1] &= np.uint32((1 << rem) - 1)
    for sid in tokenizer.special_token_ids:
        if 0 <= sid < vocab_size:
            xor_words[sid // 32] &= ~np.uint32(1 << (sid % 32))

    nonzero_word_idxs = np.flatnonzero(xor_words)
    if nonzero_word_idxs.size == 0:
        return [], 0

    ff_llg = lm.forced_bytes()
    ff_llg_tids = lm.forced_tokens() if ff_llg else []
    llg_ff_unmasked = bool(ff_llg_tids and _bit_is_set(lbm, ff_llg_tids[0]))

    ff_xgr = xm.forced_bytes()
    ff_xgr_tids = xm.forced_tokens() if ff_xgr else []
    xgr_ff_unmasked = bool(ff_xgr_tids and _bit_is_set(xbm, ff_xgr_tids[0]))

    semantic: list[tuple[int, int, int]] = []
    benign_count = 0
    decoded = tokenizer.decoded_vocab

    for w_idx in nonzero_word_idxs:
        word = int(xor_words[w_idx])
        base_tid = int(w_idx) * 32
        while word:
            lsb = word & -word
            bit_pos = lsb.bit_length() - 1
            tid = base_tid + bit_pos
            word ^= lsb
            if tid >= vocab_size:
                continue
            xb = 1 if _bit_is_set(xbm, tid) else 0
            lb = 1 if _bit_is_set(lbm, tid) else 0
            tb = decoded[tid]

            if xb == 1 and lb == 0 and llg_ff_unmasked and tb and len(tb) < len(ff_llg) and ff_llg.startswith(tb):
                benign_count += 1
                continue
            if lb == 1 and xb == 0 and xgr_ff_unmasked and tb and len(tb) < len(ff_xgr) and ff_xgr.startswith(tb):
                benign_count += 1
                continue

            semantic.append((tid, xb, lb))

    return semantic, benign_count


def audit_schema(
    schema: dict[str, Any],
    *,
    target_name: str = "schema.json",
    config: AuditConfig | None = None,
    tokenizer: TokenizerBundle | None = None,
) -> AuditReport:
    """Run all three verification surfaces on a single Draft 2020-12 JSON Schema."""
    cfg = config or AuditConfig()
    tok = tokenizer or load_tokenizer_bundle(cfg.tokenizer_id)
    report = AuditReport(
        target_name=target_name,
        tokenizer_id=tok.tokenizer_id,
        schema=schema,
    )

    syntax_err = SchemaOracle.check_schema_syntax(schema)
    if syntax_err is not None:
        report.findings.append(
            Finding(
                kind=FindingKind.INVALID_SCHEMA,
                severity=Severity.ERROR,
                engine="jsonschema",
                message=f"Invalid Draft 2020-12 JSON Schema: {syntax_err}",
            )
        )
        return report

    oracle = SchemaOracle(schema)
    valid_w, invalid_w = generate_boundary_witnesses(
        schema,
        oracle,
        include_reordered_keys=cfg.any_order,
        max_per_class=cfg.max_witnesses_per_class,
    )
    report.valid_witnesses_tested = len(valid_w)
    report.invalid_witnesses_tested = len(invalid_w)

    raw_sessions = create_backend_sessions(
        cfg.backends,
        tok,
        schema,
        compact_whitespace=cfg.compact_whitespace,
        any_order=cfg.any_order,
        lenient=cfg.lenient,
    )

    active_sessions: dict[str, BackendSession] = {}
    failed_engines: dict[str, str] = {}

    for eng, res in raw_sessions.items():
        if isinstance(res, Exception):
            err_line = str(res).splitlines()[0] if str(res) else type(res).__name__
            failed_engines[eng] = err_line
            report.compile_statuses.append(
                EngineCompileStatus(engine=eng, compiled=False, compile_ms=0.0, error=err_line)
            )
        else:
            active_sessions[eng] = res
            report.compile_statuses.append(
                EngineCompileStatus(
                    engine=eng,
                    compiled=True,
                    compile_ms=res.compile_ms,
                    warnings=res.warnings,
                )
            )
            if res.compile_ms > cfg.max_compile_ms:
                report.findings.append(
                    Finding(
                        kind=FindingKind.COMPILE_LATENCY_SPIKE,
                        severity=Severity.WARNING,
                        engine=eng,
                        message=f"Cold grammar compilation took {res.compile_ms:.1f} ms (limit {cfg.max_compile_ms:.1f} ms).",
                    )
                )

    if active_sessions and failed_engines:
        ok_list = ", ".join(sorted(active_sessions))
        for f_eng, f_msg in failed_engines.items():
            is_unsat = "unsatisfiable" in f_msg.lower()
            report.findings.append(
                Finding(
                    kind=FindingKind.UNSATISFIABLE_SCHEMA if is_unsat else FindingKind.COMPILE_ASYMMETRY,
                    severity=Severity.ERROR if is_unsat else Severity.WARNING,
                    engine=f"{ok_list} vs {f_eng}",
                    message=f"{f_eng} rejected schema ({f_msg}), whereas {ok_list} compiled silently without error.",
                )
            )

    if not active_sessions:
        return report

    kind_counts: dict[tuple[str, FindingKind], int] = {}

    def _emit(finding: Finding) -> None:
        key = (finding.engine, finding.kind)
        cnt = kind_counts.get(key, 0)
        if cnt < cfg.max_findings_per_kind:
            report.findings.append(finding)
            kind_counts[key] = cnt + 1

    # Surface A: Character-level soundness (w_neg) and completeness (w_pos)
    for eng, sess in active_sessions.items():
        for w_neg in invalid_w:
            if sess.accepts_string(w_neg):
                _emit(
                    Finding(
                        kind=FindingKind.UNSOUND_ACCEPTANCE,
                        severity=Severity.ERROR,
                        engine=eng,
                        message=f"{eng} accepted invalid JSON rejected by Draft 2020-12 oracle: {w_neg}",
                        witness=w_neg,
                    )
                )
        for w_pos in valid_w:
            if not sess.accepts_string(w_pos):
                _emit(
                    Finding(
                        kind=FindingKind.INCOMPLETE_REJECTION,
                        severity=Severity.WARNING,
                        engine=eng,
                        message=f"{eng} rejected valid Draft 2020-12 JSON witness: {w_pos}",
                        witness=w_pos,
                    )
                )

    # Surface A2 (strict_lexical=True): Unpaired UTF-16 surrogate escape probe ("\\ud800")
    if cfg.strict_lexical and oracle.is_valid_json_str('"a"'):
        surrogate_probe = '"\\ud800"'
        for eng, sess in active_sessions.items():
            if sess.accepts_string(surrogate_probe):
                _emit(
                    Finding(
                        kind=FindingKind.UNPAIRED_UNICODE_SURROGATE,
                        severity=Severity.WARNING,
                        engine=eng,
                        message=(
                            f"{eng} accepted lone unpaired UTF-16 high surrogate {surrogate_probe} "
                            f"(invalid Unicode scalar under RFC 8259 Section 8.2 / I-JSON RFC 7493)."
                        ),
                        witness=surrogate_probe,
                    )
                )

    # Surface B1: Canonical BPE Merge Starvation along valid witnesses
    mask_words = (tok.vocab_size + 31) // 32
    step_latencies_us: dict[str, list[float]] = {eng: [] for eng in active_sessions}

    for eng, sess in active_sessions.items():
        bm = np.full((1, mask_words), -1, dtype=np.int32)
        for w_pos in valid_w[:32]:
            if not sess.accepts_string(w_pos):
                continue
            bpe_ids = tok.encode(w_pos)
            if not bpe_ids:
                continue
            m = sess.new_matcher()
            prefix_accum = b""
            for tid in bpe_ids:
                t0 = time.perf_counter()
                m.fill_bitmask(bm)
                step_latencies_us[eng].append((time.perf_counter() - t0) * 1e6)
                if not _bit_is_set(bm, tid):
                    tok_bytes = tok.decoded_vocab[tid]
                    _emit(
                        Finding(
                            kind=FindingKind.BPE_MERGE_STARVATION,
                            severity=Severity.ERROR,
                            engine=eng,
                            message=(
                                f"{eng} masked out canonical BPE token #{tid} ({tok_bytes!r}) "
                                f"at prefix {prefix_accum.decode('utf-8', errors='replace')!r} "
                                f"for valid witness {w_pos}"
                            ),
                            witness=w_pos,
                            prefix_bytes=prefix_accum.decode("utf-8", errors='replace'),
                            token_id=tid,
                            token_repr=repr(tok_bytes),
                        )
                    )
                    break
                if not m.accept_token(tid):
                    break
                prefix_accum += tok.decoded_vocab[tid]

    # Surface B2: Rollback Prefix-DAG Exploration (Deadlock + Forced-Byte & RFC 8259 Lexical Quotient XOR)
    matchers = {eng: sess.new_matcher() for eng, sess in active_sessions.items()}
    bitmasks = {eng: np.full((1, mask_words), -1, dtype=np.int32) for eng in active_sessions}
    has_both = "xgrammar" in matchers and "llguidance" in matchers

    states_visited = 0
    neg_zero_reported = False
    del_0x7f_reported = False

    def _dfs(prefix_raw: bytes, depth: int) -> None:
        nonlocal states_visited, neg_zero_reported, del_0x7f_reported
        if states_visited >= cfg.max_prefix_states:
            return
        states_visited += 1

        for eng, m in matchers.items():
            t0 = time.perf_counter()
            m.fill_bitmask(bitmasks[eng])
            step_latencies_us[eng].append((time.perf_counter() - t0) * 1e6)

            if not m.is_accepting():
                allowed_cnt = _count_allowed_non_special(bitmasks[eng], tok.vocab_size, tok.special_token_ids)
                if allowed_cnt == 0 or m.is_error():
                    _emit(
                        Finding(
                            kind=FindingKind.REACHABLE_DEADLOCK,
                            severity=Severity.ERROR,
                            engine=eng,
                            message=(
                                f"{eng} reached a non-terminating deadlock state (0 valid next tokens) "
                                f"after accepting prefix {prefix_raw.decode('utf-8', errors='replace')!r}"
                            ),
                            prefix_bytes=prefix_raw.decode("utf-8", errors="replace"),
                        )
                    )

        if has_both:
            sem_diffs, ben_cnt = _diff_bitmasks_quotient(
                bitmasks["xgrammar"],
                bitmasks["llguidance"],
                matchers["xgrammar"],
                matchers["llguidance"],
                tok,
            )
            report.benign_bpe_ff_pruned += ben_cnt
            if sem_diffs:
                tid0, xb0, lb0 = sem_diffs[0]
                tb0 = tok.decoded_vocab[tid0]
                if _is_pure_del_0x7f_divergence(sem_diffs, tok):
                    if cfg.strict_lexical and not del_0x7f_reported:
                        del_0x7f_reported = True
                        _emit(
                            Finding(
                                kind=FindingKind.BITMASK_DIVERGENCE,
                                severity=Severity.WARNING,
                                engine="xgrammar vs llguidance",
                                message=(
                                    f"Lexical RFC 8259 0x7F (DEL) string asymmetry at prefix "
                                    f"{prefix_raw.decode('utf-8', errors='replace')!r}: xgrammar permits "
                                    f"unescaped 0x7F per RFC 8259 while llguidance masks token #{tid0} ({tb0!r})."
                                ),
                                prefix_bytes=prefix_raw.decode("utf-8", errors="replace"),
                                token_id=tid0,
                                token_repr=repr(tb0),
                            )
                        )
                    else:
                        report.benign_bpe_ff_pruned += len(sem_diffs)
                elif _is_pure_negative_zero_divergence(
                    sem_diffs,
                    matchers["xgrammar"],
                    matchers["llguidance"],
                    tok,
                ):
                    if cfg.strict_lexical and not neg_zero_reported:
                        neg_zero_reported = True
                        _emit(
                            Finding(
                                kind=FindingKind.BITMASK_DIVERGENCE,
                                severity=Severity.WARNING,
                                engine="xgrammar vs llguidance",
                                message=(
                                    f"Lexical RFC 8259 '-0' integer asymmetry at prefix "
                                    f"{prefix_raw.decode('utf-8', errors='replace')!r}: llguidance permits '-0' "
                                    f"on minimum=0 while xgrammar masks token #{tid0} ({tb0!r})."
                                ),
                                prefix_bytes=prefix_raw.decode("utf-8", errors="replace"),
                                token_id=tid0,
                                token_repr=repr(tb0),
                            )
                        )
                    else:
                        report.benign_bpe_ff_pruned += len(sem_diffs)
                else:
                    allow_eng = "xgrammar" if xb0 == 1 else "llguidance"
                    block_eng = "llguidance" if xb0 == 1 else "xgrammar"
                    _emit(
                        Finding(
                            kind=FindingKind.BITMASK_DIVERGENCE,
                            severity=Severity.ERROR,
                            engine="xgrammar vs llguidance",
                            message=(
                                f"Token bitmask diverged on {len(sem_diffs)} token(s) at prefix "
                                f"{prefix_raw.decode('utf-8', errors='replace')!r}: {allow_eng} unmasked "
                                f"token #{tid0} ({tb0!r}) while {block_eng} masked it."
                            ),
                            prefix_bytes=prefix_raw.decode("utf-8", errors="replace"),
                            token_id=tid0,
                            token_repr=repr(tb0),
                        )
                    )

        if depth >= cfg.max_prefix_depth or states_visited >= cfg.max_prefix_states:
            return

        next_candidates: list[int] = []
        for tid in tok.boundary_token_ids:
            if all(_bit_is_set(bitmasks[eng], tid) for eng in matchers):
                next_candidates.append(tid)
                if len(next_candidates) >= cfg.branch_width:
                    break

        for tid in next_candidates:
            if states_visited >= cfg.max_prefix_states:
                break
            advanced_engines: list[str] = []
            all_ok = True
            for eng, m in matchers.items():
                if m.accept_token(tid):
                    advanced_engines.append(eng)
                else:
                    all_ok = False
                    break
            if all_ok and not all(matchers[eng].is_accepting() for eng in matchers):
                _dfs(prefix_raw + tok.decoded_vocab[tid], depth + 1)
            for eng in advanced_engines:
                matchers[eng].rollback(1)

    _dfs(b"", 0)
    report.prefix_states_visited = states_visited

    for eng, sess in active_sessions.items():
        lats = step_latencies_us[eng]
        if lats:
            arr = np.asarray(lats, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p99 = float(np.percentile(arr, 99))
            pmax = float(np.max(arr))
        else:
            p50 = p99 = pmax = 0.0
        report.profiles.append(
            EngineProfile(
                engine=eng,
                compile_ms=round(sess.compile_ms, 3),
                rss_delta_kib=sess.rss_delta_kib,
                steps_measured=len(lats),
                mask_p50_us=round(p50, 2),
                mask_p99_us=round(p99, 2),
                mask_max_us=round(pmax, 2),
            )
        )

    return report
