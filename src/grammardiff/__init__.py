"""grammardiff: Differential verifier and AST shrinker for constrained-decoding engines."""

from grammardiff.explorer import AuditConfig, audit_schema, extract_schema_targets
from grammardiff.models import (
    AuditReport,
    EngineCompileStatus,
    EngineProfile,
    Finding,
    FindingKind,
    Severity,
)
from grammardiff.shrinker import build_minimal_repro, shrink_finding, shrink_schema
from grammardiff.trajectory_audit import (
    EngineWitnessTrajectoryStats,
    TrajectoryAuditReport,
    UnicodeEscapeProbeResult,
    audit_trajectory_schism,
    run_unicode_and_escape_probes,
)

__version__ = "0.2.1"

__all__ = [
    "AuditConfig",
    "AuditReport",
    "EngineCompileStatus",
    "EngineProfile",
    "EngineWitnessTrajectoryStats",
    "Finding",
    "FindingKind",
    "Severity",
    "TrajectoryAuditReport",
    "UnicodeEscapeProbeResult",
    "__version__",
    "audit_schema",
    "audit_trajectory_schism",
    "build_minimal_repro",
    "extract_schema_targets",
    "run_unicode_and_escape_probes",
    "shrink_finding",
    "shrink_schema",
]
