"""What the evidence tools returned during one run.

The tools write to it; the Evidence Agent reads it when the run ends, keeping only the
documents and passages the tools really returned. A citation to anything else is
reported as unknown, never passed on.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvidenceStore:
    """Documents and passages seen in one run, keyed by their IDs."""

    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    passages: dict[str, dict[str, Any]] = field(default_factory=dict)
