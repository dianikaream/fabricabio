"""Milestone 2 calibration data: real OpenMM MD for GB1 wild type + Nisthal 2019 mutants.

Runs (or reuses from the disk cache) one implicit-solvent (amber14/GBn2) MD node per
(structure, replica seed), exactly the md_feature nodes the rest of the package uses,
so the results land in the content-hashed cache and are reused by
validation/m2_calibration.py and by later runs with the same settings.

    python scripts/run_m2_calibration_md.py                     # defaults below
    python scripts/run_m2_calibration_md.py --workers 4 --threads 2 --log run.log

Jobs run in parallel worker processes (OpenMM CPU platform, --threads each). The thread
count does not change results, so it is not part of the cache key. Every finished job
is logged with its wall time; rerunning skips what is already cached.

CPU only, this is slow: GB1 (855 atoms) runs at roughly 2-10 ns/day per process on the
dev box, so the default production length is short (see validation/m2_calibration.md).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

GB1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
# Alanine scan subset of the Nisthal 2019 benchmark (data/benchmark/gb1_nisthal2019_ddg.csv),
# uncensored, spread along the chain: strands, helix, loops, core and surface.
DEFAULT_VARIANTS = (
    "T2A", "L5A", "K10A", "T16A", "D22A", "T25A", "F30A",
    "Y33A", "G38A", "D46A", "V54A",
)
WT = "WT"


def md_settings(args_or_dict, seed: int):
    from fabricabio.backends.md_base import MDSettings

    a = args_or_dict if isinstance(args_or_dict, dict) else vars(args_or_dict)
    return MDSettings.implicit_defaults(
        equilibration_ps=a["equilibration_ps"], production_ps=a["production_ps"],
        report_interval_ps=a["report_interval_ps"], seed=seed,
    )


def build_nodes(variant: str, settings, predictions: str = "predictions",
                threads: int | None = None):
    """(structure, gnm, md) nodes for one structure. variant: "WT" or e.g. "T25A"."""
    from fabricabio.backends.folder import FolderStructureBackend
    from fabricabio.backends.md_openmm import OpenMMBackend
    from fabricabio.features import mutation_feature, sequence_feature
    from fabricabio.features.gnm import gnm_feature
    from fabricabio.features.md import md_feature
    from fabricabio.features.mutant_structure import mutant_structure_feature
    from fabricabio.features.structure import structure_feature

    wt = sequence_feature("gb1", GB1, "protein")
    fold = structure_feature("wt_fold", wt, FolderStructureBackend(predictions))
    if variant != WT:
        mut = mutation_feature(f"{variant}/seq", wt, [variant])
        fold = mutant_structure_feature(f"{variant}/fold", mut, fold)
    gnm = gnm_feature(f"{variant}/gnm", fold)
    md = md_feature(f"{variant}/md", fold, OpenMMBackend(threads=threads), settings)
    return fold, gnm, md


def _job(variant: str, seed: int, params: dict, cache_dir: str, threads: int) -> dict:
    from fabricabio.engine import DiskCache

    cache = DiskCache(cache_dir)
    _, gnm, md = build_nodes(variant, md_settings(params, seed), threads=threads)
    started = time.time()
    cached = md.key() in cache
    result = md.evaluate(cache)
    gnm.evaluate(cache)
    return {
        "variant": variant, "seed": seed, "cached": bool(cached),
        "wall_s": round(time.time() - started, 1),
        "md_wall_s": result.meta.get("run", {}).get("wall_seconds"),
        "ns_per_day": result.meta.get("run", {}).get("ns_per_day"),
        "mean_rmsf": result.value.mean_rmsf,
        "convergence": result.meta.get("convergence"),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    p.add_argument("--equilibration-ps", type=float, default=10.0)
    p.add_argument("--production-ps", type=float, default=40.0)
    p.add_argument("--report-interval-ps", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--cache", default="cache")
    p.add_argument("--log", default=None, help="append JSON lines per finished job here")
    args = p.parse_args()
    params = {"equilibration_ps": args.equilibration_ps, "production_ps": args.production_ps,
              "report_interval_ps": args.report_interval_ps}
    jobs = [(v, s) for s in args.seeds for v in [WT, *args.variants]]
    log = Path(args.log) if args.log else None
    t0 = time.time()
    print(f"{len(jobs)} MD jobs, {args.workers} workers x {args.threads} threads, {params}",
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_job, v, s, params, args.cache, args.threads): (v, s) for v, s in jobs
        }
        for done, fut in enumerate(as_completed(futures), 1):
            v, s = futures[fut]
            try:
                info = fut.result()
            except Exception as error:  # keep going; report the failure
                info = {"variant": v, "seed": s, "error": f"{type(error).__name__}: {error}"}
            info["elapsed_total_s"] = round(time.time() - t0, 1)
            print(f"[{done}/{len(jobs)}] {json.dumps(info, default=float)}", flush=True)
            if log:
                with log.open("a") as fh:
                    fh.write(json.dumps(info, default=float) + "\n")
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
