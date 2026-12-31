# MaskBench & MCPspec 500-Schema Differential Scoreboard (`XGrammar 0.2.9` vs `LLGuidance 1.11.0`)

Reproducible CPU-only differential audit across **500 stratified real-world JSON Schemas** sampled with fixed seed `20261231` from `guidance-ai/jsonschemabench` (`MCPspec`, `BFCL`, `Glaiveai2K`, `Kubernetes`, `JsonSchemaStore`, `Github_trivial`, `Github_easy`, `Github_medium`, `Github_hard`, and `Snowplow`), executed in **53.44 seconds** on a single CPU thread with zero GPU and zero PyTorch dependencies using `grammardiff==0.1.0`.

## Top-Line Engine Comparison (500 Real Schemas)

| Metric | `xgrammar 0.2.9` (`strict_mode=True`) | `llguidance 1.11.0` | Key Mechanism |
| :--- | :--- | :--- | :--- |
| Schemas compiled (`N = 500`) | `493 / 500` (`98.6%`) | `438 / 500` (`87.6%`) | `llguidance` rejects unimplemented formats (`byte`, `uri-template`) and unsupported regex/keywords fast, whereas `xgrammar` compiles and drops several unsupported constraints with C++ stderr warnings |
| Official `MCPspec` compiled (`N = 45`) | `44 / 45` in `< 3s` (`45 / 45` uncapped) | `35 / 45` (`77.8%`) | `llguidance` rejects `10 / 45` (`22.2%`) official Model Context Protocol schemas on `Unknown format: byte` (8) and `Unknown format: uri-template` (2) |
| `BFCL` tool-calling parity (`N = 75`) | `75 / 75` (`100%`) | `75 / 75` (`100%`) | `75 / 75` clean parity with `0` bitmask or boundary divergences on simple flat function schemas |
| Unsound acceptance (`GD004`) | `27 / 500` schemas (`5.4%`) | `0 / 500` schemas (`0.0%`) | `xgrammar` accepts invalid JSON when stripping negative lookaheads `(?!...)`, `uniqueItems`, `oneOf`/`dependencies`, or `minLength`+`pattern` |
| Omitted `additionalProperties` rejection (`GD005`) | `301 / 500` schemas (`60.2%`) | `28 / 500` schemas (`5.6%`) | `xgrammar` `strict_mode=True` forces omitted `additionalProperties` to `false`, whereas Draft 2020-12 and `llguidance` default to `true` |
| Live token-bitmask divergence (`GD006`) | `94 / 500` schemas (`18.8%`) | `94 / 500` schemas (`18.8%`) | Swapping backends in `vLLM`, `SGLang`, or `Dynamo` changes next-token masks on `51.7%` of `Kubernetes` (`31/60`) and `26.7%` of `JsonSchemaStore` (`16/60`) schemas |
| Cold compile latency (`p50` / `p95` / `max`) | `1.22 ms` / `13.46 ms` / `61.77 ms` | `1.29 ms` / `4.15 ms` / `16.97 ms` | Tied at median, `llguidance` is `3.2x` faster at `p95` cold compile |
| Per-step bitmask fill `p99` (`median` / `p95` / `max`) | `9.95 us` / `38.51 us` / `106.34 us` | `89.71 us` / `161.53 us` / `3,230.36 us` | `xgrammar` is `9.0x` faster at median `p99` step fill and `30.4x` faster at tail `p99` via precomputed PDA token tables |

## Per-Suite Breakdown

| Suite | Schemas | `xgrammar` Compiled | `llguidance` Compiled | Compile Asymmetry (`GD003`) | Unsound Accept (`GD004`) | Incomplete Reject (`GD005`) | Bitmask Divergence (`GD006`) | Clean Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MCPspec` | 45 | 44 | 35 | 11 | 0 | 41 | 0 | 1 |
| `BFCL` | 75 | 75 | 75 | 0 | 0 | 0 | 0 | 75 |
| `Glaiveai2K` | 70 | 70 | 68 | 2 | 0 | 70 | 0 | 0 |
| `Kubernetes` | 60 | 60 | 57 | 3 | 0 | 59 | 31 | 1 |
| `JsonSchemaStore` | 60 | 57 | 34 | 25 | 12 | 29 | 16 | 11 |
| `Github_trivial` | 50 | 50 | 47 | 3 | 6 | 20 | 17 | 21 |
| `Github_easy` | 50 | 50 | 48 | 2 | 0 | 38 | 14 | 11 |
| `Github_medium` | 40 | 38 | 33 | 9 | 6 | 21 | 9 | 9 |
| `Github_hard` | 25 | 25 | 16 | 9 | 2 | 12 | 4 | 6 |
| `Snowplow` | 25 | 24 | 25 | 1 | 1 | 11 | 3 | 13 |

## Notable Production Failure Modes Exposed

1. **Silent Negative-Lookahead Inversion Under `strict_mode=True` (`xgrammar 0.2.9`, `cpp/fsm_builder.cc:1330`)**: On schemas using negative lookahead blocklists (such as `^(?!org\.bukkit\.)...` and `^(?!io\.papermc\.)...` in plugin/package manifests, or minimal `{"type": "string", "pattern": "^(?!admin$)[a-z]+$"}`), `compile_json_schema(..., strict_mode=True)` does not raise an exception. Instead, it strips the `(?!...)` assertion and accepts the explicitly forbidden string (`"admin"`, `"org.bukkit.Plugin"`).
2. **Model Context Protocol (`MCPspec`) Format Failures (`llguidance 1.11.0`)**: `llguidance 1.11.0` hard-rejects `10 / 45` (`22.2%`) official MCP protocol schemas (`CallToolResult`, `ClientRequest`, `ClientResult`, `CompleteRequest`, `CreateMessageRequest`, `CreateMessageResult`, `GetPromptResult`, `ReadResourceResult`, `ServerRequest`, `ServerResult`) because `format: "byte"` (RFC 4648 base64) and `format: "uri-template"` (RFC 6570) raise `Unknown format`.
3. **Backend-Swap Non-Equivalence on Omitted `additionalProperties`**: On `301 / 500` schemas (`60.2%`, including `41 / 45` `MCPspec` and `59 / 60` `Kubernetes`), `xgrammar` `strict_mode=True` closes objects that omit `additionalProperties`, while `llguidance` leaves them open per Draft 2020-12. Serving stacks treating the two engines as drop-in replacements produce different token bitmasks on `18.8%` of schemas even when all declared required fields match.
4. **Silent `uniqueItems`, `multipleOf`, and `dependencies` Drops (`xgrammar 0.2.9`)**: On `JsonSchemaStore---lefthook.json` (`{"colors":true,"skip_output":["meta","meta"]}`), `JsonSchemaStore---backportrc.json`, and `JsonSchemaStore---rust-toolchain.json` (`{"toolchain":{}}`), `xgrammar` compiles without raising in `strict_mode=True` and accepts Draft 2020-12 invalid payloads.

## Reproduce

```bash
uvx --from "grammardiff[engines]" grammardiff check path/to/maskbench_slice/ --shrink
```
