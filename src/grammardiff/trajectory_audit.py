r"""BPE Trajectory-Support Schism, Jump-Forward Self-Contradiction, GRPO IS-Collapse & Unicode Surrogate Verifier.

Quantifies three structural divergences across constrained-decoding engines (`XGrammar` vs `LLGuidance`)
that govern multi-token speculative verification and RLVR / GRPO importance-sampling stability:

1. **Cross-Engine BPE Trajectory-Support Schism (`GD011_TRAJECTORY_SUPPORT_SCHISM`)**:
   On an identical valid JSON witness `y`, `XGrammar.fill_next_token_bitmask()` admits all subword BPE
   factorizations `T_xgr(y)` (`10^4..10^9+` paths on a single 50-byte tool call), whereas `LLGuidance`
   enforces canonical BPE token-healing (`|T_llg(y)| == 1` on deterministic spans).
2. **Intra-Engine Jump-Forward vs Bitmask Self-Contradiction**:
   Counts exact byte offsets along `y` where `forced_tokens()` (`find_jump_forward_tokens` /
   `compute_ff_tokens`) forces a single greedy token sequence while the SAME engine's `fill_bitmask()`
   leaves `k >= 2` valid BPE continuations unmasked—pruning `|T_bitmask(y)| - 1` legal BPE paths and
   collapsing GRPO / PPO importance-sampling ratios (`100%` clip saturation) when unmasked or
   cross-backend teacher-forcing evaluates rollout trajectories.
3. **Unpaired UTF-16 Surrogate & RFC 8259 Escape Conformance (`GD012_UNPAIRED_UNICODE_SURROGATE`)**:
   Probes unpaired high/low UTF-16 surrogates (`\ud800`, `\udfff` — invalid UTF-8 scalar values that
   crash `serde_json`, Go strict UTF-8, and Postgres `jsonb`) alongside `\uXXXX`-escaped keys/enums.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grammardiff.ast_witness import generate_boundary_witnesses
from grammardiff.backends.base import BackendSession, create_backend_sessions
from grammardiff.oracle import SchemaOracle
from grammardiff.tokenizer_bridge import BUILTIN_TOKENIZER_ID, TokenizerBundle, load_tokenizer_bundle


@dataclass(frozen=True)
class EngineWitnessTrajectoryStats:
    engine: str
    witness: str
    byte_length: int
    bitmask_valid_bpe_paths: int
    jump_forward_valid_bpe_paths: int
    ff_self_contradiction_offsets: int
    max_bitmask_branching: int
    root_forced_token_count: int
    grpo_unmasked_mean_is_ratio: float
    grpo_unmasked_clip_saturation_rate: float
    grpo_unmasked_kl_nats: float
    grpo_consistent_clip_saturation_rate: float


@dataclass(frozen=True)
class UnicodeEscapeProbeResult:
    probe_name: str
    payload: str
    rfc8259_valid_utf8_scalar: bool
    xgrammar_accepted: bool | None
    llguidance_accepted: bool | None
    engines_disagree: bool


@dataclass
class TrajectoryAuditReport:
    target_name: str
    tokenizer_id: str
    witness_stats: list[EngineWitnessTrajectoryStats] = field(default_factory=list)
    max_support_schism_ratio: float = 1.0
    xgrammar_total_ff_contradictions: int = 0
    llguidance_total_ff_contradictions: int = 0
    unpaired_surrogate_unsound_engines: list[str] = field(default_factory=list)
    unicode_probes: list[UnicodeEscapeProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "tokenizer_id": self.tokenizer_id,
            "max_support_schism_ratio": self.max_support_schism_ratio,
            "xgrammar_total_ff_contradictions": self.xgrammar_total_ff_contradictions,
            "llguidance_total_ff_contradictions": self.llguidance_total_ff_contradictions,
            "unpaired_surrogate_unsound_engines": list(self.unpaired_surrogate_unsound_engines),
            "witness_stats": [asdict(w) for w in self.witness_stats],
            "unicode_probes": [asdict(p) for p in self.unicode_probes],
        }


def _unpack_allowed_non_special(
    bitmask: NDArray[np.int32],
    vocab_size: int,
    special_ids: frozenset[int],
) -> list[int]:
    row = bitmask[0] if bitmask.ndim == 2 else bitmask
    out: list[int] = []
    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        if (int(row[tid >> 5]) >> (tid & 31)) & 1:
            out.append(tid)
    return out


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - float(np.max(logits))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _measure_witness_bpe_lattice_and_grpo(
    sess: BackendSession,
    tok: TokenizerBundle,
    witness: str,
    *,
    n_rollouts: int = 48,
    clip_eps: float = 0.20,
    seed: int = 20270101,
) -> EngineWitnessTrajectoryStats:
    target_bytes = witness.encode("utf-8")
    L = len(target_bytes)
    n_words = (tok.vocab_size + 31) // 32
    bm = np.zeros((1, n_words), dtype=np.int32)

    dp_bitmask = [0] * (L + 1)
    dp_jf = [0] * (L + 1)
    dp_bitmask[0] = 1
    dp_jf[0] = 1

    reached_prefix: dict[int, list[int]] = {0: []}
    valid_edges_at: dict[int, list[tuple[int, int]]] = {}
    jf_edges_at: dict[int, list[tuple[int, int]]] = {}
    allowed_sets_at: dict[int, list[int]] = {}

    ff_contradictions = 0
    max_branch = 0
    root_ff_len = 0

    for pos in range(L):
        if pos not in reached_prefix:
            continue
        m = sess.new_matcher()
        ok_replay = True
        for prev_tid in reached_prefix[pos]:
            if not m.accept_token(prev_tid):
                ok_replay = False
                break
        if not ok_replay:
            continue

        m.fill_bitmask(bm)
        allowed = _unpack_allowed_non_special(bm, tok.vocab_size, tok.special_token_ids)
        allowed_sets_at[pos] = allowed
        ff_toks = [t for t in m.forced_tokens() if t not in tok.special_token_ids]
        if pos == 0:
            root_ff_len = len(ff_toks)

        prefix_matching: list[tuple[int, int]] = []
        for tid in allowed:
            tb = tok.decoded_vocab[tid]
            if not tb:
                continue
            nxt = pos + len(tb)
            if nxt <= L and target_bytes[pos:nxt] == tb:
                prefix_matching.append((tid, nxt))
                dp_bitmask[nxt] += dp_bitmask[pos]
                if nxt not in reached_prefix:
                    reached_prefix[nxt] = reached_prefix[pos] + [tid]

        valid_edges_at[pos] = prefix_matching
        max_branch = max(max_branch, len(prefix_matching))

        if ff_toks:
            # Check if forced_tokens() advances along target_bytes while pruning >=1 alternative bitmask edge
            if len(prefix_matching) > 1:
                ff_contradictions += 1
            ff_bytes = b"".join(tok.decoded_vocab[t] for t in ff_toks)
            nxt_ff = pos + len(ff_bytes)
            if ff_bytes and nxt_ff <= L and target_bytes[pos:nxt_ff] == ff_bytes:
                dp_jf[nxt_ff] += dp_jf[pos]
                if nxt_ff < L and nxt_ff not in reached_prefix:
                    reached_prefix[nxt_ff] = reached_prefix[pos] + list(ff_toks)
                jf_edges_at[pos] = [(ff_toks[0], pos + len(tok.decoded_vocab[ff_toks[0]]))]
            else:
                jf_edges_at[pos] = prefix_matching
                for _, nxt in prefix_matching:
                    dp_jf[nxt] += dp_jf[pos]
        else:
            jf_edges_at[pos] = prefix_matching
            for _, nxt in prefix_matching:
                dp_jf[nxt] += dp_jf[pos]

    # Simulate GRPO importance-sampling ratios under deterministic dense logits (old vs slight policy step new)
    rng = np.random.default_rng(seed + L)
    base_logits_by_pos: dict[int, NDArray[np.float64]] = {}
    new_logits_by_pos: dict[int, NDArray[np.float64]] = {}
    for pos in allowed_sets_at:
        z_old = rng.normal(0.0, 1.15, size=tok.vocab_size)
        # Slight actor update delta (||delta|| ~ 0.08 per token, typical 1-step PPO/GRPO inner epoch)
        z_new = z_old + rng.normal(0.0, 0.08, size=tok.vocab_size)
        base_logits_by_pos[pos] = z_old
        new_logits_by_pos[pos] = z_new

    unmasked_ratios: list[float] = []
    unmasked_clips = 0
    consistent_clips = 0
    kl_accum: list[float] = []
    total_tokens_scored = 0

    for _ in range(n_rollouts):
        pos = 0
        seq_log_roll = 0.0
        seq_log_unmasked_new = 0.0
        valid_trace = True
        while pos < L:
            edges = valid_edges_at.get(pos, [])
            allowed = allowed_sets_at.get(pos, [])
            if not edges or not allowed:
                valid_trace = False
                break
            p_full_old = _softmax(base_logits_by_pos[pos])
            p_full_new = _softmax(new_logits_by_pos[pos])

            mask_mass_old = float(np.sum(p_full_old[allowed]))
            mask_mass_new = float(np.sum(p_full_new[allowed]))
            if mask_mass_old <= 0.0 or mask_mass_new <= 0.0:
                valid_trace = False
                break

            # Sample from witness-reaching masked policy to evaluate teacher-forcing IS ratio on valid tool outputs
            edge_tids = [e[0] for e in edges]
            edge_probs = np.array([p_full_old[t] for t in edge_tids], dtype=np.float64)
            edge_probs /= float(np.sum(edge_probs))
            pick_idx = int(rng.choice(len(edges), p=edge_probs))
            tid, nxt_pos = edges[pick_idx]

            q_roll_t = float(p_full_old[tid]) / mask_mass_old
            q_cons_new_t = float(p_full_new[tid]) / mask_mass_new
            pi_unmask_new_t = float(p_full_new[tid])

            r_unmasked_t = pi_unmask_new_t / max(q_roll_t, 1e-300)
            r_cons_t = q_cons_new_t / max(q_roll_t, 1e-300)

            unmasked_ratios.append(r_unmasked_t)
            if abs(r_unmasked_t - 1.0) >= clip_eps:
                unmasked_clips += 1
            if abs(r_cons_t - 1.0) >= clip_eps:
                consistent_clips += 1
            total_tokens_scored += 1

            seq_log_roll += math.log(max(q_roll_t, 1e-300))
            seq_log_unmasked_new += math.log(max(pi_unmask_new_t, 1e-300))
            pos = nxt_pos

        if valid_trace and pos == L:
            kl_accum.append(seq_log_roll - seq_log_unmasked_new)

    denom = max(1, total_tokens_scored)
    return EngineWitnessTrajectoryStats(
        engine=sess.engine_name,
        witness=witness,
        byte_length=L,
        bitmask_valid_bpe_paths=int(dp_bitmask[L]),
        jump_forward_valid_bpe_paths=int(dp_jf[L]) if dp_bitmask[L] > 0 else 0,
        ff_self_contradiction_offsets=ff_contradictions,
        max_bitmask_branching=max_branch,
        root_forced_token_count=root_ff_len,
        grpo_unmasked_mean_is_ratio=round(float(np.mean(unmasked_ratios)) if unmasked_ratios else 1.0, 6),
        grpo_unmasked_clip_saturation_rate=round(unmasked_clips / denom, 4),
        grpo_unmasked_kl_nats=round(float(np.mean(kl_accum)) if kl_accum else 0.0, 4),
        grpo_consistent_clip_saturation_rate=round(consistent_clips / denom, 4),
    )


def run_unicode_and_escape_probes(
    tok: TokenizerBundle,
    backends: tuple[str, ...] = ("xgrammar", "llguidance"),
) -> tuple[list[UnicodeEscapeProbeResult], list[str]]:
    probes: list[tuple[str, dict[str, Any], str, bool]] = [
        (
            "unpaired_high_surrogate_uD800",
            {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"], "additionalProperties": False},
            '{"s":"\\ud800"}',
            False,
        ),
        (
            "unpaired_low_surrogate_uDFFF",
            {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"], "additionalProperties": False},
            '{"s":"\\udfff"}',
            False,
        ),
        (
            "reversed_surrogate_pair_uDE00_uD83D",
            {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"], "additionalProperties": False},
            '{"s":"\\ude00\\ud83d"}',
            False,
        ),
        (
            "valid_emoji_surrogate_pair_maxlen1",
            {
                "type": "object",
                "properties": {"s": {"type": "string", "minLength": 1, "maxLength": 1}},
                "required": ["s"],
                "additionalProperties": False,
            },
            '{"s":"\\ud83d\\ude00"}',
            True,
        ),
        (
            "unicode_escaped_required_key",
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False},
            '{"\\u0061":1}',
            True,
        ),
        (
            "unicode_escaped_enum_literal",
            {
                "type": "object",
                "properties": {"op": {"type": "string", "enum": ["get"]}},
                "required": ["op"],
                "additionalProperties": False,
            },
            '{"op":"\\u0067\\u0065\\u0074"}',
            True,
        ),
    ]

    results: list[UnicodeEscapeProbeResult] = []
    unsound_surrogate_engines: set[str] = set()

    for pname, pschema, payload, is_valid_utf8 in probes:
        sessions = create_backend_sessions(backends, tok, pschema, compact_whitespace=True)
        x_acc: bool | None = None
        l_acc: bool | None = None
        if "xgrammar" in sessions and not isinstance(sessions["xgrammar"], Exception):
            x_acc = sessions["xgrammar"].accepts_string(payload)
            if not is_valid_utf8 and x_acc:
                unsound_surrogate_engines.add("xgrammar")
        if "llguidance" in sessions and not isinstance(sessions["llguidance"], Exception):
            l_acc = sessions["llguidance"].accepts_string(payload)
            if not is_valid_utf8 and l_acc:
                unsound_surrogate_engines.add("llguidance")

        disagree = (x_acc is not None and l_acc is not None and x_acc != l_acc)
        results.append(
            UnicodeEscapeProbeResult(
                probe_name=pname,
                payload=payload,
                rfc8259_valid_utf8_scalar=is_valid_utf8,
                xgrammar_accepted=x_acc,
                llguidance_accepted=l_acc,
                engines_disagree=disagree,
            )
        )

    return results, sorted(unsound_surrogate_engines)


def audit_trajectory_schism(
    schema: dict[str, Any],
    *,
    target_name: str = "schema.json",
    tokenizer_id: str = BUILTIN_TOKENIZER_ID,
    tokenizer: TokenizerBundle | None = None,
    backends: tuple[str, ...] = ("xgrammar", "llguidance"),
    max_witnesses: int = 4,
    include_unicode_probes: bool = True,
) -> TrajectoryAuditReport:
    """Measure cross-engine BPE path-count schism, jump-forward self-contradictions, and GRPO clip collapse."""
    tok = tokenizer or load_tokenizer_bundle(tokenizer_id)
    rep = TrajectoryAuditReport(target_name=target_name, tokenizer_id=tok.tokenizer_id)

    if SchemaOracle.check_schema_syntax(schema) is not None:
        return rep

    oracle = SchemaOracle(schema)
    valid_w, _ = generate_boundary_witnesses(schema, oracle, max_per_class=max(8, max_witnesses * 2))
    # Prefer longer composite JSON witnesses first so multi-token BPE combinatorics are measured cleanly
    ranked_witnesses = sorted(set(valid_w), key=len, reverse=True)[:max_witnesses]

    sessions = create_backend_sessions(backends, tok, schema, compact_whitespace=True)
    active = {k: v for k, v in sessions.items() if not isinstance(v, Exception)}

    for w in ranked_witnesses:
        per_eng_paths: dict[str, int] = {}
        for eng, sess in active.items():
            if not sess.accepts_string(w):
                continue
            st = _measure_witness_bpe_lattice_and_grpo(sess, tok, w)
            rep.witness_stats.append(st)
            per_eng_paths[eng] = st.bitmask_valid_bpe_paths
            if eng == "xgrammar":
                rep.xgrammar_total_ff_contradictions += st.ff_self_contradiction_offsets
            elif eng == "llguidance":
                rep.llguidance_total_ff_contradictions += st.ff_self_contradiction_offsets

        if len(per_eng_paths) >= 2:
            hi = max(per_eng_paths.values())
            lo = max(1, min(per_eng_paths.values()))
            rep.max_support_schism_ratio = max(rep.max_support_schism_ratio, float(hi) / float(lo))

    if include_unicode_probes:
        probes, unsound = run_unicode_and_escape_probes(tok, backends=backends)
        rep.unicode_probes = probes
        rep.unpaired_surrogate_unsound_engines = unsound

    return rep
