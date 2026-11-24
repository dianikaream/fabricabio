"""Content-addressed disk cache for node results.

Keys are SHA-256 hex digests computed by Feature.key(). Because a key covers a
node's kind, version, parameters and the keys of all its inputs, a change
anywhere upstream produces a different key, so stale results are never served.

Results are stored with pickle. Only load a cache directory you created
yourself: unpickling untrusted files can execute arbitrary code.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

from .result import Result


class DiskCache:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Two-character fan-out keeps directories small.
        return self.root / key[:2] / f"{key}.pkl"

    def __contains__(self, key: str) -> bool:
        return self._path(key).exists()

    def get(self, key: str) -> Result | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as f:
                result = pickle.load(f)
        except Exception:
            # A truncated or corrupt entry is treated as a miss and recomputed.
            return None
        return result if isinstance(result, Result) else None

    def put(self, key: str, result: Result) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file, then rename, so readers never see a partial file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
