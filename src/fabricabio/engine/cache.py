"""Content-addressed disk cache for node results (safe format, no pickle).

Keys are SHA-256 hex digests computed by Feature.key(). A key covers a node's
kind, version, parameters and the keys of all its inputs, so a change anywhere
upstream produces a different key and stale results are never served.

Each entry is a small folder:

    <root>/<key[:2]>/<key>/manifest.json   structure and scalars (JSON)
    <root>/<key[:2]>/<key>/arrays.npz      numeric arrays (never pickled)

Loading only rebuilds dataclasses from the `fabricabio` package (see
serialization.py), so a damaged or tampered entry fails to load rather than
running code. Anything that fails to load is treated as a cache miss.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .result import Result
from .serialization import decode, encode

FORMAT_VERSION = 1


class DiskCache:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, key: str) -> Path:
        # Two-character fan-out keeps directories small.
        return self.root / key[:2] / key

    def _manifest_path(self, key: str) -> Path:
        return self._entry_dir(key) / "manifest.json"

    def __contains__(self, key: str) -> bool:
        return self._manifest_path(key).is_file()

    def get(self, key: str) -> Result | None:
        entry = self._entry_dir(key)
        try:
            manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
            with np.load(entry / "arrays.npz", allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            result = decode(manifest["value"], arrays)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
            return None  # missing, truncated, tampered or unrecognized: recompute
        return result if isinstance(result, Result) else None

    def put(self, key: str, result: Result) -> None:
        """Store a result. Raises TypeError if it contains something unsupported."""
        final = self._entry_dir(key)
        if (final / "manifest.json").is_file():
            return  # content-addressed: the same key always holds the same result
        arrays: dict[str, np.ndarray] = {}
        manifest = {"format": FORMAT_VERSION, "key": key, "value": encode(result, arrays)}

        final.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=final.parent, prefix=".tmp-"))
        try:
            np.savez(staging / "arrays.npz", **arrays)
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            try:
                os.replace(staging, final)  # atomic: readers never see a partial entry
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)  # another writer got there first
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def migrate_legacy(self) -> dict[str, int]:
        """Convert old pickle entries (<root>/<xx>/<key>.pkl) to the safe format.

        This is the ONLY place pickle is still used. Run it only on a cache
        directory you created yourself, because unpickling a file someone else
        made can execute code. Original files are left in place; delete them
        once you have checked the migration.
        """
        counts = {"migrated": 0, "skipped": 0, "failed": 0}
        for path in sorted(self.root.glob("*/*.pkl")):
            key = path.stem
            if key in self:
                counts["skipped"] += 1
                continue
            try:
                with path.open("rb") as f:
                    result = pickle.load(f)
                if not isinstance(result, Result):
                    raise TypeError("not a Result")
                self.put(key, result)
                counts["migrated"] += 1
            except Exception:
                counts["failed"] += 1
        return counts
