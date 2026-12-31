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

__version__ = "0.1.0"

__all__ = [
    "AuditConfig",
    "AuditReport",
    "EngineCompileStatus",
    "EngineProfile",
    "Finding",
    "FindingKind",
    "Severity",
    "__version__",
    "audit_schema",
    "build_minimal_repro",
    "extract_schema_targets",
    "shrink_finding",
    "shrink_schema",
]
