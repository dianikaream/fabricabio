"""Launch the design workspace: python -m fabricabio.gui [design.json]."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..design.document import DesignDocument
from ..design.registry import BackendRegistry
from ..design.session import DesignSession
from ..engine import DiskCache
from .server import Workspace, make_server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fabricabio design workspace (local web UI)")
    p.add_argument("design", nargs="?", default="designs/gb1_demo.json")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", default=".", help="project root (predictions/, calibration paths)")
    p.add_argument("--cache", default="cache", help="disk cache folder ('' for none)")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for OpenMM work")
    args = p.parse_args(argv)

    path = Path(args.design)
    doc = DesignDocument.load(path)
    root = Path(args.root)
    cache = DiskCache(root / args.cache) if args.cache else None
    session = DesignSession(doc, BackendRegistry(root, threads=args.threads), cache)
    ws = Workspace(session, path.resolve(), path.resolve().parent)
    server = make_server(ws, args.host, args.port)
    print(f"Fabricabio design workspace: http://{args.host}:{server.server_address[1]}/")
    print(f"design {path} - nothing computes until you press Run. Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
