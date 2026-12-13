"""The design layer: a declarative design document plus a lazy session around it.

Editing a design never runs a backend. A DesignSession turns the document into
a feature graph (cheap: it only builds Feature objects and their content-hash
keys) and reports each node as computed / cached / stale / not computed. Work
happens only in DesignSession.execute(), and only for the requested nodes whose
results are not already in memory or in the disk cache.
"""

from .document import (
    SCHEMA,
    DesignDocument,
    DesignError,
    MDSpec,
    ScaleLevelSpec,
    ScalesSpec,
    StabilitySpec,
    StructureSpec,
    Target,
    Variant,
)
from .registry import BackendRegistry
from .session import DesignSession, NodeInfo

__all__ = [
    "SCHEMA",
    "BackendRegistry",
    "DesignDocument",
    "DesignError",
    "DesignSession",
    "MDSpec",
    "NodeInfo",
    "ScaleLevelSpec",
    "ScalesSpec",
    "StabilitySpec",
    "StructureSpec",
    "Target",
    "Variant",
]
