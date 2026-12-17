"""Milestone 2 region-only MD on GB1: the data behind validation/m2_region_md.py.

Runs, in parallel worker processes, two kinds of jobs and puts every result in the
content-hashed disk cache (so the validation script and the adaptive replay only read):

  region   region_only_md_feature on (structure, region of 8 residues): the region plus a
           6 A buffer, ACE/NME caps, buffer heavy atoms restrained (1 kcal/mol/A^2),
           amber14/GBn2, 10 ps equilibration + 40 ps production, seed 0 - the settings of
           the cached full-structure runs of scripts/run_m2_calibration_md.py
  full     the full-structure md node with the same settings at a NEW seed (2), timed in
           the same pool with the same thread count, so its wall time is the fair
           denominator for the region speedup (the cached full runs were timed under a
           different pool layout), and its RMSF is a third replica

    python scripts/run_m2_region_md.py --pairs-file pairs.json --full WT T25A D22A \
        --workers 8 --threads 1 --log run.jsonl

Every job is timed with time.perf_counter() around the node evaluation (total), and the
backends also report setup / equilibration / production separately.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from run_m2_calibration_md import GB1, WT, build_nodes, md_settings  # noqa: F401

PARAMS = {"equilibration_ps": 10.0, "production_ps": 40.0, "report_interval_ps": 0.5}
REGION_SIZE = 8
BUFFER_ANGSTROM = 6.0
RESTRAINT_KCAL = 1.0
FULL_SEED = 2


def region_node(variant: str, region: int, threads: int | None = None, seed: int = 0,
                buffer_angstrom: float = BUFFER_ANGSTROM,
                restraint: float = RESTRAINT_KCAL, predictions: str = "predictions"):
    from fabricabio.backends.md_region_openmm import OpenMMRegionBackend
    from fabricabio.features.md_region import region_label, region_only_md_feature

    fold, _, _ = build_nodes(variant, md_settings(PARAMS, seed), predictions)
    residues = list(range(REGION_SIZE * region, REGION_SIZE * region + REGION_SIZE))
    backend = OpenMMRegionBackend(buffer_angstrom=buffer_angstrom,
                                  restraint_kcal_per_a2=restraint, threads=threads)
    return region_only_md_feature(f"{variant}/md[{region_label(residues)}]", fold, residues,
                                  backend, md_settings(PARAMS, seed))


def _job(kind: str, variant: str, arg: int, cache_dir: str, threads: int,
         predictions: str) -> dict:
    from fabricabio.engine import DiskCache

    cache = DiskCache(cache_dir)
    if kind == "region":
        node = region_node(variant, arg, threads, predictions=predictions)
    else:
        _, _, node = build_nodes(variant, md_settings(PARAMS, arg), predictions,
                                 threads=threads)
    cached = node.key() in cache
    t = time.perf_counter()
    result = node.evaluate(cache)
    total = time.perf_counter() - t
    run = result.meta.get("run", {})
    return {"kind": kind, "variant": variant, "arg": arg, "cached": bool(cached),
            "job_seconds": round(total, 2), "production_seconds": run.get("wall_seconds"),
            "backend_total_seconds": run.get("total_seconds"), "n_atoms": run.get("n_atoms"),
            "threads": threads}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs-file", required=True,
                   help="JSON list of [variant, region index] pairs, in run order")
    p.add_argument("--full", nargs="*", default=[], help="variants for timed full runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cache", default="cache")
    p.add_argument("--predictions", default="predictions")
    p.add_argument("--log", default=None)
    args = p.parse_args()
    pairs = [tuple(x) for x in json.loads(Path(args.pairs_file).read_text())]
    jobs = [("full", v, FULL_SEED) for v in args.full] + [("region", v, r) for v, r in pairs]
    log = Path(args.log) if args.log else None
    t0 = time.perf_counter()
    print(f"{len(jobs)} jobs, {args.workers} workers x {args.threads} threads", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_job, k, v, a, args.cache, args.threads, args.predictions):
                (k, v, a) for k, v, a in jobs}
        for done, fut in enumerate(as_completed(futs), 1):
            k, v, a = futs[fut]
            try:
                info = fut.result()
            except Exception as error:
                info = {"kind": k, "variant": v, "arg": a,
                        "error": f"{type(error).__name__}: {error}"}
            info["elapsed_total_s"] = round(time.perf_counter() - t0, 1)
            print(f"[{done}/{len(jobs)}] {json.dumps(info)}", flush=True)
            if log:
                with log.open("a") as fh:
                    fh.write(json.dumps(info) + "\n")
    print(f"all done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
