# grammardiff

<p align="center">
  <img src="assets/social-preview.png" alt="grammardiff 500-schema MaskBench and MCPspec CPU differential bitmask audit" width="100%">
</p>

Zero-GPU, zero-PyTorch differential verifier, BPE bitmask deadlock detector, and JSON-Schema delta-debugger (`ddmin`) for LLM constrained-decoding engines (`xgrammar` and `llguidance`).

Inference stacks (`vLLM`, `SGLang`, `TensorRT-LLM`, `MLC-LLM`, and `Dynamo`) compile JSON Schemas and MCP tool definitions into pushdown automata or Earley lexers. When an engine silently drops a Draft 2020-12 constraint, corrupts RFC 8259 string escapes, diverges on BPE token bitmasks, or hits a 60x compile stall, standard schema linters see nothing because the schema itself is valid JSON Schema. `grammardiff` tests the compiled token-mask automata directly on CPU via DLPack `int32` bitmasks without loading model weights or PyTorch.

## Real Bugs Caught Out of the Box (`xgrammar 0.2.9` and `llguidance 1.11.0`)

| Engine | Schema Pattern | Observed Engine Defect | `grammardiff` Code |
| :--- | :--- | :--- | :--- |
| `xgrammar 0.2.9` | `{"type": "string", "minLength": 1, "maxLength": 6}` | Unmasks raw ASCII control bytes `0x00..0x1F` (`"\t"`, `"\x00"`, producing illegal RFC 8259 JSON that crashes `json.loads`) while rejecting all valid backslash escapes (`"\n"`, `"\""`) | `GD004`, `GD005`, `GD006` |
| `xgrammar 0.2.9` | `{"type": "string", "maxLength": 6, "pattern": "^[a-z]+$"}` | Silently drops `minLength` and `maxLength` even under `strict_mode=True`, accepting unbounded strings | `GD004`, `GD006` |
| `xgrammar 0.2.9` | `enum`, `const`, or `$ref` with sibling `maximum` / `maxLength` / `pattern` | Silently drops sibling constraints (`30` accepted under `maximum: 10`) | `GD002`, `GD004`, `GD006` |
| `xgrammar 0.2.9` | `uniqueItems: true` or `contains` / `minContains` | Compiles silently with zero enforcement while `llguidance` rejects unimplemented keywords | `GD003`, `GD004` |
| `xgrammar 0.2.9` vs `llguidance 1.11.0` | `{"type": "integer", "minimum": 0}` and `{"type": "string"}` | Lexical RFC 8259 edge asymmetries (`-0` rejected on `minimum: 0` integers in `xgrammar`, `0x7F` DEL rejected in strings in `llguidance`, surfaced via `--strict-lexical`) | `GD006` |

## 500-Schema MaskBench & MCPspec Differential Scoreboard

In a CPU-only 500-schema stratified audit across `guidance-ai/jsonschemabench` (`MCPspec`, `BFCL`, `Glaiveai2K`, `Kubernetes`, `JsonSchemaStore`, `Github_*`, and `Snowplow`) completed in `53.44s` ([benchmarks/MASKBENCH_500_SCOREBOARD.md](benchmarks/MASKBENCH_500_SCOREBOARD.md)):

- **Compile vs Step-Latency Crossover**: `llguidance 1.11.0` is **3.2x faster** at `p95` cold grammar compile (`4.15 ms` vs `13.46 ms`), while `xgrammar 0.2.9` is **9.0x faster** at median `p99` per-step bitmask fill (`9.95 us` vs `89.71 us`, `30.4x` faster at max `p99`).
- **Silent Negative-Lookahead Inversion (`xgrammar 0.2.9`)**: Under `strict_mode=True`, `xgrammar` strips `(?!...)` assertions (`fsm_builder.cc:1330`) without raising an error, accepting explicitly forbidden strings (`"admin"` on `^(?!admin$)[a-z]+$`) and yielding `27 / 500` (`5.4%`) unsound schema acceptances (`0 / 500` in `llguidance`).
- **MCP Protocol Format Failures (`llguidance 1.11.0`)**: `llguidance` fails to compile `10 / 45` (`22.2%`) official `MCPspec` schemas due to `Unknown format: byte` and `Unknown format: uri-template` (`45 / 45` compile in `xgrammar`).
- **Backend-Swap Bitmask Non-Equivalence**: Omitted `additionalProperties` defaults to `false` in `xgrammar` `strict_mode=True` vs Draft 2020-12 `true` in `llguidance`, producing live token-bitmask divergences on `94 / 500` (`18.8%`) schemas (`51.7%` of `Kubernetes`).

## Quickstart

```bash
uv tool install --python 3.12 "grammardiff[engines]"
# or inside an active virtualenv:
pip install "grammardiff[engines]"

# Audit a JSON Schema, MCP tools/list dump, OpenAI function array, or OpenAPI v3 file
grammardiff check path/to/mcp_tools.json --shrink

# Audit against a specific HuggingFace tokenizer and emit SARIF 2.1.0 for GitHub Code Scanning
grammardiff check schemas/ --tokenizer Qwen/Qwen3-8B --shrink --sarif results.sarif
```

## Architecture: Three Verification Surfaces

1. **Surface A (Draft 2020-12 Boundary Soundness & Completeness):** Walks the JSON Schema AST with round-robin property fairness, synthesizing paired valid and 1-edit invalid boundary witnesses verified by an ECMA-262-aligned Draft 2020-12 oracle (`jsonschema`). Any invalid witness accepted by an engine fires `GD004_UNSOUND_ACCEPTANCE` with zero false positives.
2. **Surface B (Rollback Prefix-DAG Explorer & Forced-Byte Canonical-BPE Quotient):** Steps packed `int32` token bitmasks across `xgrammar` (via DLPack NumPy) and `llguidance` (via `unsafe_compute_mask_ptr`) using in-place `rollback(1)`. Factors out benign canonical-BPE fast-forward sub-token pruning (`compute_ff_bytes`) so bitmask XORs reflect true semantic divergences (`GD006`), reachable non-terminating deadlocks (`GD007`), and canonical BPE merge starvation (`GD008`).
3. **Surface C (Latency Profiler & Hierarchical Zeller `ddmin` Shrinker):** Measures cold compile time (ms) and p50/p99/max per-step bitmask latency (us). When `--shrink` is enabled, reduces failing 50-property enterprise tool schemas down to a minimal schema (preserving `$ref` when `$ref` + sibling is the trigger) and emits a standalone 15-line `repro.py` with zero `grammardiff` imports.

## License

MIT
