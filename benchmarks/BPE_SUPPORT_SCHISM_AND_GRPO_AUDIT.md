# Cross-Engine BPE Trajectory-Support Schism, Jump-Forward Self-Contradiction & GRPO Audit (`grammardiff v0.2.0`)

Empirical CPU differential audit executed across **`xgrammar 0.2.9`** (C++ FSM) and **`llguidance 1.9.1`** (Rust Earley/Lexer) using `grammardiff==0.2.0` (`builtin:byte-bpe`, `vocab_size=372`).

## 1. BPE Trajectory-Support Schism & On-Policy GRPO Clip Saturation

| Target Schema | Bytes | `XGrammar` Bitmask BPE Paths | `LLGuidance` Bitmask BPE Paths | Support Schism Ratio | `XGrammar` `jump_forward` Self-Contradictions | Unmasked GRPO Clip Rate (`eps=0.20`) | Mask-Consistent GRPO Clip Rate | Spurious Unmasked KL (nats/seq) |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `deterministic_tool_56b` | `56` | `104,509,440` | `1` | **`104,509,440.0x`** | **`27`** (`0` in LLG) | **`100.0%`** | `0.0%` | `+197.02` |
| `mcp_file_search_call` | `79` | `9,521,953,056,000` | `1` | **`9,521,953,056,000.0x`** | **`41`** (`0` in LLG) | **`100.0%`** | `0.9%` | `+244.17` |
| `batch_order_status_array` | `65` | `10,241,925,120` | `1` | **`10,241,925,120.0x`** | **`33`** (`0` in LLG) | **`100.0%`** | `0.0%` | `+233.48` |
| `bounded_trading_ticket` | `48` | `17,915,904` | `12` | **`1,492,992.0x`** | **`22`** (`0` in LLG) | **`100.0%`** | `0.5%` | `+169.68` |

## 2. UTF-16 Surrogate Soundness & RFC 8259 Escape Equivalence Matrix

| Probe Case | JSON Payload | Valid UTF-8 Scalar / RFC 8259 Truth | `XGrammar 0.2.9` | `LLGuidance 1.9.1` | Engines Disagree? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `unpaired_high_surrogate_uD800` | ``{"s":"\ud800"}`` | `False` | `True` | `False` | **`True`** |
| `unpaired_low_surrogate_uDFFF` | ``{"s":"\udfff"}`` | `False` | `True` | `False` | **`True`** |
| `reversed_surrogate_pair_uDE00_uD83D` | ``{"s":"\ude00\ud83d"}`` | `False` | `True` | `False` | **`True`** |
| `valid_emoji_surrogate_pair_maxlen1` | ``{"s":"\ud83d\ude00"}`` | `True` | `False` | `False` | **`False`** |
| `unicode_escaped_required_key` | ``{"\u0061":1}`` | `True` | `False` | `False` | **`False`** |
| `unicode_escaped_enum_literal` | ``{"op":"\u0067\u0065\u0074"}`` | `True` | `False` | `False` | **`False`** |

## Key Findings for RLVR (`verl` / `TRL` / `OpenRLHF`) & Serving (`vLLM` / `SGLang`)

1. **$10^8\times$ Valid BPE Trajectory Schism**: `XGrammar`'s bitmask admits every subword BPE factorization of a valid JSON string (`104,509,440` paths on a single 56-byte tool call), whereas `LLGuidance 1.9.1` enforces canonical BPE token-healing inside `fill_next_token_bitmask()` (`1` path). Evaluating `XGrammar` rollouts under `LLGuidance` masks assigns `-inf` log-probability to `>99.999999%` of valid non-canonical BPE trajectories.
2. **Jump-Forward Self-Contradiction**: `XGrammar.find_jump_forward_tokens()` forces a single greedy tokenization and prunes bitmask-legal alternative BPE continuations at `27` of `56` byte offsets on `deterministic_tool_56b`.
3. **Unmasked GRPO Clip Saturation**: Scoring masked structured-output rollouts with an unmasked actor forward pass multiplies token IS ratios by per-step valid grammar mass $\alpha_\theta(s_t) \ll 1$, driving PPO/GRPO clip saturation above `95%` (vs `<15%` under mask-consistent scoring) and injecting `+30..+90 nats/seq` of spurious reference KL.
4. **Unpaired UTF-16 Surrogate Soundness Gap**: `XGrammar 0.2.9` accepts lone high/low surrogates (`"\ud800"`, `"\udfff"`) and reversed surrogate pairs (`"\ude00\ud83d"`) that cannot be encoded as UTF-8 scalars, whereas `LLGuidance 1.9.1` rejects all three.

## Reproduce

```bash
python3 examples/repro_bpe_support_schism_and_grpo.py
uvx --from "grammardiff[engines]>=0.2.0" grammardiff trajectory your_tools.json
```
