"""Pickle-free serialization of node results.

A Result (and the dataclasses inside it) is turned into plain JSON plus numpy
arrays. Loading rebuilds only dataclasses that live inside the `fabricabio`
package, so a tampered or corrupted cache file can fail to load but cannot make
Python run arbitrary code, which is the risk with pickle.

Supported: None, bool, int, float, str, list, tuple, dict with string keys,
numpy arrays (numeric dtypes only) and numpy scalars, and dataclasses defined in
`fabricabio.*`. Anything else raises TypeError, so an unsupported result is
reported instead of being stored in an unsafe way.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Any

import numpy as np

ALLOWED_MODULE_PREFIX = "fabricabio."


def encode(obj: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Convert `obj` to JSON-compatible data; numpy arrays are collected in `arrays`."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return encode(obj.item(), arrays)
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind not in "biufc":
            raise TypeError(f"cannot cache a numpy array of dtype {obj.dtype}")
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {"__ndarray__": key}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode(item, arrays) for item in obj]}
    if isinstance(obj, list):
        return [encode(item, arrays) for item in obj]
    if isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise TypeError("only dicts with string keys can be cached")
        return {"__dict__": {k: encode(v, arrays) for k, v in obj.items()}}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        if not cls.__module__.startswith(ALLOWED_MODULE_PREFIX) or "." in cls.__qualname__:
            raise TypeError(f"cannot cache {cls.__module__}.{cls.__qualname__}: not a fabricabio dataclass")
        return {
            "__dc__": f"{cls.__module__}:{cls.__qualname__}",
            "fields": {
                f.name: encode(getattr(obj, f.name), arrays) for f in dataclasses.fields(obj) if f.init
            },
        }
    raise TypeError(f"cannot cache an object of type {type(obj).__name__}")


def _resolve(name: str) -> type:
    module_name, _, qualname = name.partition(":")
    if not module_name.startswith(ALLOWED_MODULE_PREFIX) or not qualname or "." in qualname:
        raise ValueError(f"refusing to load type {name!r}")
    cls = getattr(importlib.import_module(module_name), qualname, None)
    if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        raise ValueError(f"{name!r} is not a dataclass")
    return cls


def decode(node: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Inverse of encode. Raises ValueError on anything it does not recognize."""
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, list):
        return [decode(item, arrays) for item in node]
    if isinstance(node, dict):
        if "__ndarray__" in node:
            return arrays[node["__ndarray__"]]
        if "__tuple__" in node:
            return tuple(decode(item, arrays) for item in node["__tuple__"])
        if "__dict__" in node:
            return {k: decode(v, arrays) for k, v in node["__dict__"].items()}
        if "__dc__" in node:
            cls = _resolve(node["__dc__"])
            return cls(**{k: decode(v, arrays) for k, v in node["fields"].items()})
    raise ValueError("unrecognized cache content")
