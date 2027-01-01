"""Core data models and SARIF / JSON serialization for grammardiff."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class FindingKind(str, Enum):
    INVALID_SCHEMA = "GD001_INVALID_SCHEMA"
    UNSATISFIABLE_SCHEMA = "GD002_UNSATISFIABLE_SCHEMA"
    COMPILE_ASYMMETRY = "GD003_COMPILE_ASYMMETRY"
    UNSOUND_ACCEPTANCE = "GD004_UNSOUND_ACCEPTANCE"
    INCOMPLETE_REJECTION = "GD005_INCOMPLETE_REJECTION"
    BITMASK_DIVERGENCE = "GD006_BITMASK_DIVERGENCE"
    REACHABLE_DEADLOCK = "GD007_REACHABLE_DEADLOCK"
    BPE_MERGE_STARVATION = "GD008_BPE_MERGE_STARVATION"
    COMPILE_LATENCY_SPIKE = "GD009_COMPILE_LATENCY_SPIKE"
    STRUCTURAL_TAG_DIVERGENCE = "GD010_STRUCTURAL_TAG_DIVERGENCE"
    TRAJECTORY_SUPPORT_SCHISM = "GD011_TRAJECTORY_SUPPORT_SCHISM"
    UNPAIRED_UNICODE_SURROGATE = "GD012_UNPAIRED_UNICODE_SURROGATE"


@dataclass(frozen=True)
class EngineCompileStatus:
    engine: str
    compiled: bool
    compile_ms: float
    error: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineProfile:
    engine: str
    compile_ms: float
    rss_delta_kib: int
    steps_measured: int
    mask_p50_us: float
    mask_p99_us: float
    mask_max_us: float


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    severity: Severity
    engine: str
    message: str
    witness: str | None = None
    prefix_bytes: str | None = None
    token_id: int | None = None
    token_repr: str | None = None
    minimal_schema: dict[str, Any] | None = None
    repro_script: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["kind"] = self.kind.value
        raw["severity"] = self.severity.value
        return raw


@dataclass
class AuditReport:
    target_name: str
    tokenizer_id: str
    schema: dict[str, Any]
    compile_statuses: list[EngineCompileStatus] = field(default_factory=list)
    profiles: list[EngineProfile] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    valid_witnesses_tested: int = 0
    invalid_witnesses_tested: int = 0
    prefix_states_visited: int = 0
    benign_bpe_ff_pruned: int = 0

    @property
    def has_errors(self) -> bool:
        return any(f.severity == Severity.ERROR for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "tokenizer_id": self.tokenizer_id,
            "has_errors": self.has_errors,
            "valid_witnesses_tested": self.valid_witnesses_tested,
            "invalid_witnesses_tested": self.invalid_witnesses_tested,
            "prefix_states_visited": self.prefix_states_visited,
            "benign_bpe_ff_pruned": self.benign_bpe_ff_pruned,
            "compile_statuses": [asdict(cs) for cs in self.compile_statuses],
            "profiles": [asdict(p) for p in self.profiles],
            "findings": [f.to_dict() for f in self.findings],
        }


def reports_to_sarif(reports: list[AuditReport], version: str = "0.2.0") -> dict[str, Any]:
    """Export findings in SARIF 2.1.0 format for GitHub Code Scanning."""
    rules_seen: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    level_map = {
        Severity.ERROR: "error",
        Severity.WARNING: "warning",
        Severity.INFO: "note",
    }

    for rep in reports:
        for finding in rep.findings:
            rule_id = finding.kind.value
            if rule_id not in rules_seen:
                rules_seen[rule_id] = {
                    "id": rule_id,
                    "shortDescription": {"text": finding.kind.name.replace("_", " ").title()},
                }
            results.append(
                {
                    "ruleId": rule_id,
                    "level": level_map[finding.severity],
                    "message": {
                        "text": f"[{rep.target_name}] ({finding.engine}) {finding.message}"
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": rep.target_name.split("#")[0]},
                            }
                        }
                    ],
                }
            )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "grammardiff",
                        "version": version,
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }
