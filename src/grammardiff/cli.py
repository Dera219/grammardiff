"""Command-line interface for grammardiff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from grammardiff.explorer import AuditConfig, audit_schema, extract_schema_targets
from grammardiff.models import AuditReport, Severity, reports_to_sarif
from grammardiff.shrinker import shrink_finding
from grammardiff.tokenizer_bridge import BUILTIN_TOKENIZER_ID, load_tokenizer_bundle


def _collect_json_files(path_str: str) -> list[Path]:
    p = Path(path_str)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.rglob("*.json") if f.is_file())
    raise FileNotFoundError(f"Target path does not exist: {path_str}")


def _print_tty_reports(reports: list[AuditReport]) -> None:
    total_errors = 0
    total_warnings = 0

    for rep in reports:
        errs = sum(1 for f in rep.findings if f.severity == Severity.ERROR)
        warns = sum(1 for f in rep.findings if f.severity == Severity.WARNING)
        total_errors += errs
        total_warnings += warns

        status = "FAIL" if errs > 0 else ("WARN" if warns > 0 else "PASS")
        print(f"[{status}] {rep.target_name} (tokenizer={rep.tokenizer_id})")
        print(
            f"  witnesses: +{rep.valid_witnesses_tested} / -{rep.invalid_witnesses_tested} | "
            f"prefix_states: {rep.prefix_states_visited} | benign_bpe_ff_pruned: {rep.benign_bpe_ff_pruned}"
        )
        for cs in rep.compile_statuses:
            if not cs.compiled:
                print(f"  compile [{cs.engine:10s}]: REJECTED ({cs.error})")
        for prof in rep.profiles:
            print(
                f"  profile [{prof.engine:10s}]: compile={prof.compile_ms:7.2f} ms | "
                f"mask_p50={prof.mask_p50_us:6.1f} us | mask_p99={prof.mask_p99_us:6.1f} us | "
                f"steps={prof.steps_measured}"
            )
        for f in rep.findings:
            tag = f.severity.value.upper()
            print(f"  {tag:7s} {f.kind.value} [{f.engine}]: {f.message}")
            if f.minimal_schema is not None:
                compact_min = json.dumps(f.minimal_schema, separators=(",", ":"), ensure_ascii=False)
                print(f"          minimal_schema: {compact_min}")
            if f.repro_script is not None:
                indented = "\n".join("            " + ln for ln in f.repro_script.strip().splitlines())
                print(f"          repro.py:\n{indented}")
        print()

    print(
        f"Summary: {len(reports)} target(s) audited, {total_errors} error(s), {total_warnings} warning(s)."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grammardiff",
        description="Differential soundness, BPE bitmask deadlock, and latency verifier for constrained decoding.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chk = sub.add_parser("check", help="Audit JSON Schema, MCP tool list, or OpenAPI files.")
    chk.add_argument("paths", nargs="+", help="One or more .json files or directories.")
    chk.add_argument(
        "--tokenizer",
        default=BUILTIN_TOKENIZER_ID,
        help="HuggingFace model ID, tokenizer.json path, or builtin:byte-bpe (default).",
    )
    chk.add_argument(
        "--backends",
        default="xgrammar,llguidance",
        help="Comma-separated backends to verify (default: xgrammar,llguidance).",
    )
    chk.add_argument(
        "--flexible-whitespace",
        action="store_true",
        help="Compile with unbounded JSON whitespace instead of compact JSON.",
    )
    chk.add_argument(
        "--any-order",
        action="store_true",
        help="Test arbitrary object property key ordering.",
    )
    chk.add_argument(
        "--lenient",
        action="store_true",
        help="Enable lenient mode (allow engines to ignore unsupported keywords and expose unsoundness).",
    )
    chk.add_argument(
        "--strict-lexical",
        action="store_true",
        help="Surface RFC 8259 lexical edge asymmetries ('-0' on minimum=0 integers and 0x7F DEL in strings).",
    )
    chk.add_argument(
        "--shrink",
        action="store_true",
        help="Delta-debug failing schemas to a minimal schema and standalone Python reproducer.",
    )
    chk.add_argument(
        "--max-compile-ms",
        type=float,
        default=1000.0,
        help="Warn if cold grammar compilation exceeds this threshold in milliseconds.",
    )
    chk.add_argument(
        "--max-states",
        type=int,
        default=64,
        help="Maximum prefix-DAG states to explore per schema (default: 64).",
    )
    chk.add_argument("--json", dest="json_out", action="store_true", help="Emit JSON report to stdout.")
    chk.add_argument("--sarif", dest="sarif_out", help="Write SARIF 2.1.0 report to file path.")
    chk.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Exit non-zero on warnings as well as errors.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        backends = tuple(b.strip() for b in args.backends.split(",") if b.strip())
        cfg = AuditConfig(
            backends=backends,
            tokenizer_id=args.tokenizer,
            compact_whitespace=not args.flexible_whitespace,
            any_order=args.any_order,
            lenient=args.lenient,
            strict_lexical=args.strict_lexical,
            max_compile_ms=args.max_compile_ms,
            max_prefix_states=args.max_states,
        )
        tok = load_tokenizer_bundle(cfg.tokenizer_id)
        reports: list[AuditReport] = []

        for p_arg in args.paths:
            for file_path in _collect_json_files(p_arg):
                payload = json.loads(file_path.read_text(encoding="utf-8"))
                for tname, schema in extract_schema_targets(payload, str(file_path)):
                    rep = audit_schema(schema, target_name=tname, config=cfg, tokenizer=tok)
                    if args.shrink and rep.findings:
                        shrunk_list = []
                        for f in rep.findings:
                            if f.severity == Severity.ERROR:
                                shrunk_list.append(shrink_finding(schema, f, config=cfg, tokenizer=tok))
                            else:
                                shrunk_list.append(f)
                        rep.findings = shrunk_list
                    reports.append(rep)

        if args.sarif_out:
            sarif_doc = reports_to_sarif(reports)
            Path(args.sarif_out).write_text(json.dumps(sarif_doc, indent=2), encoding="utf-8")

        if args.json_out:
            print(json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False))
        else:
            _print_tty_reports(reports)

        has_err = any(r.has_errors for r in reports)
        has_warn = any(any(f.severity == Severity.WARNING for f in r.findings) for r in reports)
        if has_err or (args.fail_on_warnings and has_warn):
            return 1
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
