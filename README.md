# grammardiff

<p align="center">
  <img src="assets/social-preview.png" alt="grammardiff 500-schema MaskBench and MCPspec CPU differential bitmask audit" width="100%">
</p>

Zero-GPU, zero-PyTorch differential verifier, BPE trajectory-support schism & GRPO clip-collapse auditor, bitmask deadlock detector, and JSON-Schema delta-debugger (`ddmin`) for LLM constrained-decoding engines (`xgrammar` and `llguidance`).

Inference stacks (`vLLM`, `SGLang`, `TensorRT-LLM`, `MLC-LLM`, and `Dynamo`) compile JSON Schemas and MCP tool definitions into pushdown automata or Earley lexers. When an engine silently drops a Draft 2020-12 constraint, accepts unpaired UTF-16 surrogates, exposes `10^12x` divergent BPE trajectory supports during RL rollouts, or hits a 60x compile stall, standard schema linters see nothing because the schema itself is valid JSON Schema. `grammardiff` tests the compiled token-mask automata directly on CPU via DLPack `int32` bitmasks without loading model weights or PyTorch.

## New in `v0.2.0`: BPE Trajectory-Support Schism, Unpaired UTF-16 Surrogates & GRPO Clip Collapse

Two grammar engines accepting the **exact same byte-level JSON string** can admit radically different BPE tokenizations over `V^*` ([benchmarks/BPE_SUPPORT_SCHISM_AND_GRPO_AUDIT.md](benchmarks/BPE_SUPPORT_SCHISM_AND_GRPO_AUDIT.md)):

| Schema Target (`builtin:byte-bpe`, `vocab=372`) | `XGrammar 0.2.9` Valid BPE Paths | `LLGuidance` Valid BPE Paths | `jump_forward` Self-Contradictions | Unmasked vs Masked GRPO Clip (`eps=0.2`) |
| :--- | ---: | ---: | ---: | :--- |
| `mcp_file_search_call` (`79` B) | `9,521,953,056,000` | `1` (`9.52e12x` schism) | `41` (`0` in LLG) | `100.0%` vs `0.9%` (`+244.17` nats/seq KL) |
| `batch_order_status_array` (`65` B) | `10,241,925,120` | `1` (`1.02e10x` schism) | `33` (`0` in LLG) | `100.0%` vs `0.0%` (`+233.48` nats/seq KL) |
| `deterministic_tool_56b` (`56` B) | `104,509,440` | `1` (`1.05e8x` schism) | `27` (`0` in LLG) | `100.0%` vs `0.0%` (`+197.02` nats/seq KL) |
| `bounded_trading_ticket` (`48` B) | `17,915,904` | `12` (`1.49e6x` schism) | `22` (`0` in LLG) | `100.0%` vs `0.5%` (`+169.68` nats/seq KL) |

- **`GD011_TRAJECTORY_SUPPORT_SCHISM`**: Exact DAG dynamic-programming path counter (`grammardiff trajectory`) quantifying cross-engine BPE path-count schisms, intra-engine `find_jump_forward_tokens()` vs `fill_next_token_bitmask()` self-contradictions, and unmasked vs mask-replayed PPO/GRPO importance-sampling clip saturation.
- **`GD012_UNPAIRED_UNICODE_SURROGATE`**: Catches `xgrammar 0.2.9` accepting lone unpaired UTF-16 surrogates (`"\ud800"`, `"\udfff"`) and reversed pairs (`"\ude00\ud83d"`) on JSON strings (crashing downstream UTF-8 encoders and strict JSON parsers), while `llguidance` rejects all three.

## Real Bugs Caught Out of the Box (`xgrammar 0.2.9` and `llguidance`)

| Engine | Schema Pattern | Observed Engine Defect | `grammardiff` Code |
| :--- | :--- | :--- | :--- |
| `xgrammar 0.2.9` | `{"type": "string"}` | Accepts unpaired UTF-16 surrogates (`"\ud800"`, `"\udfff"`, `"\ude00\ud83d"`) violating RFC 7493 I-JSON / UTF-8 interchange | `GD012` |
| `xgrammar 0.2.9` vs `llguidance` | Deterministic MCP / tool-call schemas | `1.49e6x` to `9.52e12x` BPE trajectory-support schism + `22..41` `jump_forward` bitmask self-contradictions | `GD011` |
| `xgrammar 0.2.9` | `{"type": "string", "minLength": 1, "maxLength": 6}` | Unmasks raw ASCII control bytes `0x00..0x1F` (`"\t"`, `"\x00"`, producing illegal RFC 8259 JSON that crashes `json.loads`) while rejecting all valid backslash escapes (`"\n"`, `"\""`) | `GD004`, `GD005`, `GD006` |
| `xgrammar 0.2.9` | `{"type": "string", "maxLength": 6, "pattern": "^[a-z]+$"}` | Silently drops `minLength` and `maxLength` even under `strict_mode=True`, accepting unbounded strings | `GD004`, `GD006` |
| `xgrammar 0.2.9` | `enum`, `const`, or `$ref` with sibling `maximum` / `maxLength` / `pattern` | Silently drops sibling constraints (`30` accepted under `maximum: 10`) | `GD002`, `GD004`, `GD006` |
| `xgrammar 0.2.9` | `uniqueItems: true` or `contains` / `minContains` | Compiles silently with zero enforcement while `llguidance` rejects unimplemented keywords | `GD003`, `GD004` |
| `xgrammar 0.2.9` vs `llguidance` | `{"type": "integer", "minimum": 0}` and `{"type": "string"}` | Lexical RFC 8259 edge asymmetries (`-0` rejected on `minimum: 0` integers in `xgrammar`, `0x7F` DEL rejected in strings in `llguidance`, surfaced via `--strict-lexical`) | `GD006` |

## 500-Schema MaskBench & MCPspec Differential Scoreboard

In a CPU-only 500-schema stratified audit across `guidance-ai/jsonschemabench` (`MCPspec`, `BFCL`, `Glaiveai2K`, `Kubernetes`, `JsonSchemaStore`, `Github_*`, and `Snowplow`) completed in `53.44s` ([benchmarks/MASKBENCH_500_SCOREBOARD.md](benchmarks/MASKBENCH_500_SCOREBOARD.md)):

- **Compile vs Step-Latency Crossover**: `llguidance` is **3.2x faster** at `p95` cold grammar compile (`4.15 ms` vs `13.46 ms`), while `xgrammar 0.2.9` is **9.0x faster** at median `p99` per-step bitmask fill (`9.95 us` vs `89.71 us`, `30.4x` faster at max `p99`).
- **Silent Negative-Lookahead Inversion (`xgrammar 0.2.9`)**: Under `strict_mode=True`, `xgrammar` strips `(?!...)` assertions (`fsm_builder.cc:1330`) without raising an error, accepting explicitly forbidden strings (`"admin"` on `^(?!admin$)[a-z]+$`) and yielding `27 / 500` (`5.4%`) unsound schema acceptances (`0 / 500` in `llguidance`).
- **MCP Protocol Format Failures (`llguidance`)**: `llguidance` fails to compile `10 / 45` (`22.2%`) official `MCPspec` schemas due to `Unknown format: byte` and `Unknown format: uri-template` (`45 / 45` compile in `xgrammar`).
- **Backend-Swap Bitmask Non-Equivalence**: Omitted `additionalProperties` defaults to `false` in `xgrammar` `strict_mode=True` vs Draft 2020-12 `true` in `llguidance`, producing live token-bitmask divergences on `94 / 500` (`18.8%`) schemas (`51.7%` of `Kubernetes`).

## Quickstart

```bash
uv tool install --python 3.12 "grammardiff[engines]"
# or inside an active virtualenv:
pip install "grammardiff[engines]"

# Audit a JSON Schema, MCP tools/list dump, OpenAI function array, or OpenAPI v3 file
grammardiff check path/to/mcp_tools.json --strict-lexical --shrink

# Audit BPE trajectory-support schism, jump_forward pruning, and GRPO clip saturation
grammardiff trajectory path/to/mcp_tools.json --tokenizer Qwen/Qwen3-8B

# Emit SARIF 2.1.0 for GitHub Code Scanning
grammardiff check schemas/ --tokenizer Qwen/Qwen3-8B --shrink --sarif results.sarif
```

## Architecture: Four Verification Surfaces

1. **Surface A (Draft 2020-12 & RFC 8259 Boundary Soundness):** Walks the JSON Schema AST with round-robin property fairness, synthesizing paired valid and 1-edit invalid boundary witnesses (including RFC 8259 `NaN`/`Infinity` rejection, ECMA-262 ASCII `\d/\w` semantics, and UTF-16 surrogate probes) verified by `SchemaOracle`.
2. **Surface B (Rollback Prefix-DAG Explorer & Forced-Byte Canonical-BPE Quotient):** Steps packed `int32` token bitmasks across `xgrammar` (via DLPack NumPy) and `llguidance` (via `unsafe_compute_mask_ptr`) using in-place `rollback(1)`, surfacing semantic divergences (`GD006`), deadlocks (`GD007`), and BPE merge starvation (`GD008`).
3. **Surface C (BPE Trajectory-Lattice & GRPO Importance-Sampling Auditor):** Counts exact valid BPE token trajectories per byte witness via DAG dynamic programming, detects `find_jump_forward_tokens()` self-contradictions (`GD011`), and simulates unmasked vs mask-replayed PPO/GRPO ratio clipping.
4. **Surface D (Latency Profiler & Hierarchical Zeller `ddmin` Shrinker):** Measures cold compile time (ms) and p50/p99/max per-step bitmask latency (us), reducing failing enterprise tool schemas down to a minimal schema and standalone 15-line `repro.py`.

## License

MIT
