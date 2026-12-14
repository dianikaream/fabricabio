"""The parametric feature graph.

A Feature is one node: a named computation with parameters and upstream inputs.
Inputs must exist before the node that uses them, so the graph is a DAG by
construction and cycles cannot be created.

Two layers avoid redundant work:

* In-memory memoization: evaluating a node twice runs it once. Editing a node
  (set_params) invalidates it and everything downstream of it, and nothing else.
* Optional DiskCache: results are stored under a content hash, so identical
  work is reused across sessions and across separately built graphs. On a
  cache hit the node's upstream inputs are not evaluated at all.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Callable, Iterable
from typing import Any

from .cache import DiskCache
from .result import Result

# compute(params, upstream_results) -> Result
ComputeFn = Callable[[dict[str, Any], list[Result]], Result]


class Feature:
    def __init__(
        self,
        name: str,
        kind: str,
        compute: ComputeFn,
        params: dict[str, Any] | None = None,
        inputs: Iterable[Feature] = (),
        version: str = "1",
    ) -> None:
        """Create a node.

        name: label for humans (feature-tree display, logs).
        kind: what sort of node this is, e.g. "sequence", "structure", "md".
        params: JSON-serializable parameters; they are part of the cache key.
        inputs: upstream features whose results are passed to compute.
        version: bump this whenever the compute logic changes, so old cached
            results stop matching.
        """
        self.name = name
        self.kind = kind
        self.version = version
        self.params: dict[str, Any] = dict(params or {})
        self.inputs: tuple[Feature, ...] = tuple(inputs)
        self._compute = compute
        self._dependents: list[Feature] = []
        self._key: str | None = None
        self._result: Result | None = None
        for upstream in self.inputs:
            upstream._dependents.append(self)

    # -- identity ---------------------------------------------------------

    def key(self) -> str:
        """Content hash covering kind, version, params and all upstream keys."""
        if self._key is None:
            payload = json.dumps(
                {
                    "kind": self.kind,
                    "version": self.version,
                    "params": self.params,
                    "inputs": [i.key() for i in self.inputs],
                },
                sort_keys=True,
            )
            self._key = hashlib.sha256(payload.encode()).hexdigest()
        return self._key

    # -- editing ----------------------------------------------------------

    def set_params(self, **updates: Any) -> None:
        """Change parameters; invalidates this node and its dependents."""
        changed = {k: v for k, v in updates.items() if self.params.get(k, _MISSING) != v}
        if not changed:
            return
        self.params.update(changed)
        self._invalidate()

    def _invalidate(self) -> None:
        self._key = None
        self._result = None
        for dependent in self._dependents:
            dependent._invalidate()

    # -- evaluation -------------------------------------------------------

    @property
    def is_fresh(self) -> bool:
        """True if a result is held in memory and not invalidated."""
        return self._result is not None

    def peek(self) -> Result | None:
        """The in-memory result, or None. Never computes or reads the disk cache."""
        return self._result

    def evaluate(self, cache: DiskCache | None = None) -> Result:
        if self._result is not None:
            return self._result

        result = cache.get(self.key()) if cache is not None else None
        if result is None:
            upstream = [i.evaluate(cache) for i in self.inputs]
            result = self._compute(self.params, upstream)
            if not isinstance(result, Result):
                raise TypeError(
                    f"compute for {self.name!r} must return Result, got {type(result).__name__}"
                )
            if cache is not None:
                try:
                    cache.put(self.key(), result)
                except (TypeError, ValueError) as error:
                    # Never lose a computed result because it cannot be cached.
                    warnings.warn(f"result of {self.name!r} was not cached: {error}", stacklevel=2)

        self._result = result
        return result


_MISSING = object()
