"""Milestone 2: region-only MD on GB1 - does per-residue mode now save compute?

validation/m2_peresidue.py found that spending MD per residue region beats spending it
per structure at the same residue budget, but its regions were READ OUT of full-structure
MD (masked executor), so no compute was saved. backends/md_region_openmm.py now simulates
only the region plus a buffer shell (ACE/NME caps at the cuts, buffer heavy atoms
restrained). This script measures, on real MD run by scripts/run_m2_region_md.py:

  (a) accuracy: region-only RMSF vs full-structure RMSF for the same residues, next to
      the full-structure replica noise (seed 0 vs seed 1) on those residues; the bias,
      and whether a simple correction removes it out of sample
  (b) cost: per-region speedup (production and whole-job wall time, time.perf_counter,
      same worker pool and thread count as fresh full runs), and total MD wall time of
      per-residue vs per-structure mode at the same residue budget
  (c) whether the per-residue advantage of m2_peresidue survives when the regions are
      real region-only MD

It never runs MD unless the loop asks for a (structure, region) that was not
precomputed; then the run is made (and recorded in the report). Reproduce:

    python scripts/run_m2_region_md.py --pairs-file pairs.json --full WT T25A D22A \
        --workers 8 --threads 1 --log jobs.jsonl
    python validation/m2_region_md.py --jobs jobs.jsonl

Protocol (fixed before the region runs finished):

  * Settings: as the cached full runs (amber14/GBn2, 10 ps equilibration, 40 ps
    production, 0.5 ps frames, seed 0); region 8 residues, buffer 6 A (residues with a
    heavy atom within 6 A of a region heavy atom, gaps of <= 2 residues filled), restraint
    1 kcal/mol/A^2 on buffer and cap heavy atoms. Pairs run: every (structure, region)
    the std-ranked loop picked in any of the 20 orders of the read-out replay, plus
    (WT, region 3) so every region index is covered at least once.
  * (a) Per residue: region-only seed 0 vs full seed 1 (an independent replica; region
    seed 0 shares only the seed number with full seed 0 - different system, different
    trajectory), compared with full seed 0 vs full seed 1 on the same residues. Excess
    error = RMS(region - full1) - RMS(full0 - full1); 95% interval by cluster bootstrap
    over structures. Bias = mean(region - (full0 + full1) / 2). Corrections: y = b * x
    and y = a + b * x, fitted on full seed 0 of the other structures (leave one
    structure out), scored on the held-out structure against full seed 1.
  * (b) Speedup per pair = mean full-run time / region-run time, full runs = seed 2 of
    WT, T25A, D22A run in the same pool (8 workers x 1 thread). Production time from the
    backend meta, whole-job time measured around the node evaluation. Mode cost at the
    budget: per-structure = 6 full runs; per-residue = 2 full seed runs + the regions the
    loop actually picked, each at its measured time.
  * (c) The m2_peresidue protocol (budget 336 of 672 residues, 2 seeds, regions of 8,
    7 regions per round, threshold 0, 20 orders with rng seed 0, cluster bootstrap) with
    each region's MD node replaced by the region-only node: the loop trains on the
    region-only RMSF. Primary metric (the one of m2_peresidue): a surrogate trained on
    every label collected predicts the residues without MD; pooled RMSE vs full seed-0
    MD. Survives only if the 95% interval of (region-only per-residue - per-structure)
    is entirely below 0. Secondary: the assembled 672-residue answer (MD residues take
    their MD value - full seed 0 or region-only - the rest the surrogate) vs full seed-1
    MD, which also charges the region-only label error. Reported beside: the read-out
    per-residue run on the same orders, and an equal-compute run (per-residue gets as
    many regions as fit in the 4 non-seed full runs' time at the mean measured region
    cost).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "validation"))

from m2_peresidue import (  # noqa: E402  (also memoizes SurrogateModel.fit)
    GBT,
    Replay,
    _r,
    bootstrap_diff,
    load,
    pooled,
)
from run_m2_calibration_md import DEFAULT_VARIANTS, WT, build_nodes, md_settings  # noqa: E402
from run_m2_region_md import (  # noqa: E402
    BUFFER_ANGSTROM,
    FULL_SEED,
    PARAMS,
    REGION_SIZE,
    RESTRAINT_KCAL,
    region_node,
)

from fabricabio.engine import DiskCache, Feature  # noqa: E402
from fabricabio.features.surrogate import SurrogateModel  # noqa: E402
from fabricabio.fidelity import Candidate  # noqa: E402


def _cluster_ci(values_by_structure, stat, n_boot=2000, seed=0):
    """Point and 95% cluster-bootstrap interval of stat(list of per-structure items)."""
    S = sorted(values_by_structure)
    rng = np.random.default_rng(seed)
    point = stat([values_by_structure[v] for v in S])
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(S), size=len(S))
        b = stat([values_by_structure[S[i]] for i in pick])
        if np.isfinite(b):
            boots.append(b)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": _r(point), "bootstrap95": [_r(lo), _r(hi)], "n_boot": len(boots)}


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


class RegionReplay(Replay):
    """Replay whose per-residue regions are region-only MD nodes (cache, else computed)."""

    def __init__(self, found, structures, cache, region_only=True):
        super().__init__(found, structures, cache)
        self.region_only = region_only
        self.region_results: dict[tuple[str, int], object] = {}
        self.lazy: list[dict] = []
        self.full_seen: list[str] = []
        self.picked: list[tuple[str, int]] = []
        self.smoke = False
        self.scale: dict[str, float] | None = None  # LOSO scale correction of region labels
        self.smoke_substituted: list[tuple[str, int]] = []

    def candidates(self, order):
        out = super().candidates(order)
        if not self.region_only:
            return out
        return [Candidate(c.name, c.gnm, c.md,
                          region_md=lambda res, v=c.name: region_node(v, res[0] // REGION_SIZE))
                for c in out]

    def evaluate(self, feature: Feature):
        if feature.kind == "md":
            self.full_seen.append(feature.name.split("/")[0])
            return super().evaluate(feature)
        if feature.kind == "md_region":
            v = feature.name.split("/")[0]
            r = feature.params["residues"][0] // REGION_SIZE
            self.picked.append((v, r))
            if not self.region_only:  # masked read-out: the full run behind it is not a seed
                full = feature.inputs[0]
                res = self.cache.get(full.key())
                if res is None:
                    raise RuntimeError("full MD not precomputed")
                full._result = res  # noqa: SLF001
                return feature.evaluate()
            res = self.cache.get(feature.key())
            if res is None and self.smoke:  # plumbing check only: stand in the read-out
                full = feature.inputs[0]
                md = self.found[(v, 0)]["md"]
                md._result = self.found[(v, 0)]["result"]  # noqa: SLF001
                from fabricabio.features.md_region import region_md_feature

                res = region_md_feature(feature.name, md, feature.params["residues"]).evaluate()
                self.smoke_substituted.append((v, r))
                del full
            elif res is None:
                if getattr(self, "collect_missing", False):
                    self.lazy.append({"variant": v, "region": r})
                    # stand-in so the loop can continue ranking; values unused for the list
                    full = self.found[(v, 0)]["result"]
                    from fabricabio.features.md_region import region_md_feature
                    md = self.found[(v, 0)]["md"]
                    md._result = full  # noqa: SLF001
                    res = region_md_feature(feature.name, md, feature.params["residues"]).evaluate()
                    print("missing region", v, r, flush=True)
                else:
                    t = time.perf_counter()
                    res = feature.evaluate(self.cache)
                    self.lazy.append({"variant": v, "region": r,
                                      "job_seconds": round(time.perf_counter() - t, 2)})
                    print("computed missing region", v, r, flush=True)
            feature._result = res  # noqa: SLF001
            self.region_results[(v, r)] = res
            return res
        return super().evaluate(feature)

    def run_tracked(self, order, mode, budget_structures, budget_override=None):
        self.full_seen, self.picked = [], []
        rep, labels = self.run(order, mode, budget_structures, REGION_SIZE,
                               budget_override=budget_override)
        return rep, labels, list(dict.fromkeys(self.full_seen)), list(self.picked)

    def label_values(self, v, full_md, picked):
        """The MD value the loop received for each labeled residue of v."""
        y = np.full(self.n, np.nan)
        if v in full_md:
            y[:] = self.found[(v, 0)]["y"]
        for pv, r in picked:
            if pv != v:
                continue
            idx = list(range(REGION_SIZE * r, REGION_SIZE * r + REGION_SIZE))
            if self.region_only:
                vals = np.asarray(self.region_results[(v, r)].value.rmsf_angstrom, dtype=float)
                y[idx] = vals * (self.scale[v] if self.scale else 1.0)
            else:
                y[idx] = self.found[(v, 0)]["y"][idx]
        return y

    def assess(self, labels, full_md, picked):
        X, Y = [], []
        lab = {}
        for v in self.S:
            y = self.label_values(v, full_md, picked)
            m = np.isfinite(y)
            lab[v] = (y, m)
            if m.any():
                X.append(self.found[(v, 0)]["x"][m])
                Y.append(y[m])
        model = SurrogateModel(**GBT).fit(np.vstack(X), np.concatenate(Y))
        unl, whole = {}, {}
        for v in self.S:
            y, m = lab[v]
            pred = model.predict(self.found[(v, 0)]["x"])[0]
            y0, y1 = self.found[(v, 0)]["y"], self.found[(v, 1)]["y"]
            unl[v] = {"mask": ~m, "se0": (pred - y0) ** 2, "se1": (pred - y1) ** 2}
            answer = np.where(m, y, pred)
            whole[v] = {"mask": np.ones(self.n, dtype=bool), "se1": (answer - y1) ** 2}
        return unl, whole


def load_regions(cache, structures):
    out = {}
    for v in structures:
        for r in range(7):
            res = cache.get(region_node(v, r).key())
            if res is not None:
                out[(v, r)] = res
    return out


def load_full_seed2(cache):
    out = {}
    for v in [WT, *DEFAULT_VARIANTS]:
        _, _, md = build_nodes(v, md_settings(PARAMS, FULL_SEED), str(ROOT / "predictions"))
        res = cache.get(md.key())
        if res is not None:
            out[v] = res
    return out


def read_jobs(path):
    jobs = {}
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            j = json.loads(line)
            if "error" not in j and not j.get("cached"):
                jobs[(j["kind"], j["variant"], j["arg"])] = j
    return jobs


def accuracy(found, regions, full2, S):
    rows = []
    per_s: dict[str, list] = {}
    for (v, r), res in sorted(regions.items()):
        idx = list(range(REGION_SIZE * r, REGION_SIZE * r + REGION_SIZE))
        x = np.array(res.value.rmsf_angstrom, dtype=float)
        f0, f1 = found[(v, 0)]["y"][idx], found[(v, 1)]["y"][idx]
        f2 = (np.array(full2[v].value.rmsf_angstrom, dtype=float)[idx] if v in full2
              else None)
        meta = res.meta
        row = {"variant": v, "region": r, "residues_1based": [idx[0] + 1, idx[-1] + 1],
               "rms_region_vs_full1": _r(rms(x - f1)), "rms_full0_vs_full1": _r(rms(f0 - f1)),
               "rms_region_vs_full0": _r(rms(x - f0)),
               "bias_vs_full_mean": _r(np.mean(x - (f0 + f1) / 2)),
               "rms_region_vs_full2": None if f2 is None else _r(rms(x - f2)),
               "rms_full0_vs_full2": None if f2 is None else _r(rms(f0 - f2)),
               "n_atoms": meta["run"].get("n_atoms"),
               "n_atoms_full": meta["run"].get("n_atoms_full"),
               "n_kept_residues": len(meta["selection"]["kept"]),
               "caps": meta["selection"]["caps"]}
        rows.append(row)
        per_s.setdefault(v, []).append((x, f0, f1, r))

    def excess(items):
        a = np.concatenate([x - f1 for it in items for x, f0, f1, r in it])
        b = np.concatenate([f0 - f1 for it in items for x, f0, f1, r in it])
        return rms(a) - rms(b)

    def ratio(items):
        a = np.concatenate([x - f1 for it in items for x, f0, f1, r in it])
        b = np.concatenate([f0 - f1 for it in items for x, f0, f1, r in it])
        return rms(a) / rms(b)

    def bias(items):
        return float(np.mean(np.concatenate([x - (f0 + f1) / 2 for it in items
                                             for x, f0, f1, r in it])))

    def rel_bias(items):
        xs = np.concatenate([x for it in items for x, f0, f1, r in it])
        fs = np.concatenate([(f0 + f1) / 2 for it in items for x, f0, f1, r in it])
        return float(xs.mean() / fs.mean() - 1)

    allx = np.concatenate([x for it in per_s.values() for x, f0, f1, r in it])
    allf0 = np.concatenate([f0 for it in per_s.values() for x, f0, f1, r in it])
    allf1 = np.concatenate([f1 for it in per_s.values() for x, f0, f1, r in it])
    by_region = {}
    for r in range(7):
        its = [(x, f0, f1) for it in per_s.values() for x, f0, f1, rr in it if rr == r]
        if not its:
            continue
        xs = np.concatenate([a for a, _, _ in its])
        f0s = np.concatenate([b for _, b, _ in its])
        f1s = np.concatenate([c for _, _, c in its])
        by_region[r] = {"pairs": len(its), "residues_1based": [8 * r + 1, 8 * r + 8],
                        "rms_region_vs_full1": _r(rms(xs - f1s)),
                        "rms_full0_vs_full1": _r(rms(f0s - f1s)),
                        "bias_vs_full_mean": _r(np.mean(xs - (f0s + f1s) / 2)),
                        "mean_full_rmsf": _r(np.mean((f0s + f1s) / 2))}

    # corrections, leave one structure out: fit on others' (region, full seed 0),
    # score the held-out structure against full seed 1
    corr = {"none": [], "scale": [], "linear": []}
    loso_scale: dict[str, float] = {}
    fitted = {"scale": [], "linear": []}
    for v in per_s:
        tr = [it for w, its in per_s.items() if w != v for it in its]
        xt = np.concatenate([x for x, f0, f1, r in tr])
        yt = np.concatenate([f0 for x, f0, f1, r in tr])
        b_scale = float(xt @ yt / (xt @ xt))
        A = np.vstack([np.ones_like(xt), xt]).T
        a_lin, b_lin = np.linalg.lstsq(A, yt, rcond=None)[0]
        fitted["scale"].append(b_scale)
        loso_scale[v] = b_scale
        fitted["linear"].append([float(a_lin), float(b_lin)])
        for x, _f0, f1, _ in per_s[v]:
            corr["none"].append((v, x - f1))
            corr["scale"].append((v, b_scale * x - f1))
            corr["linear"].append((v, a_lin + b_lin * x - f1))
    corr_out = {}
    for k, items in corr.items():
        d = {}
        for v, e in items:
            d.setdefault(v, []).append(e)
        corr_out[k] = _cluster_ci(d, lambda its: rms(np.concatenate([e for it in its
                                                                       for e in it])))
    corr_out["fitted_scale_range"] = [_r(min(fitted["scale"])), _r(max(fitted["scale"]))]
    corr_out["fitted_linear_ranges"] = {
        "a": [_r(min(f[0] for f in fitted["linear"])), _r(max(f[0] for f in fitted["linear"]))],
        "b": [_r(min(f[1] for f in fitted["linear"])), _r(max(f[1] for f in fitted["linear"]))]}
    pear = float(np.corrcoef(allx, (allf0 + allf1) / 2)[0, 1])
    pear01 = float(np.corrcoef(allf0, allf1)[0, 1])
    return {
        "pairs": len(rows), "structures": len(per_s), "residues_compared": int(allx.size),
        "rms_region_vs_full1": _r(rms(allx - allf1)),
        "rms_region_vs_full0": _r(rms(allx - allf0)),
        "rms_full0_vs_full1_same_residues": _r(rms(allf0 - allf1)),
        "excess_rms_over_replica_noise": _cluster_ci(per_s, excess),
        "ratio_to_replica_noise": _cluster_ci(per_s, ratio),
        "bias_vs_full_mean": _cluster_ci(per_s, bias),
        "relative_bias_of_mean_rmsf": _cluster_ci(per_s, rel_bias),
        "mean_rmsf_region_only": _r(allx.mean()),
        "mean_rmsf_full": _r(((allf0 + allf1) / 2).mean()),
        "pearson_region_vs_full_mean": _r(pear, 3),
        "pearson_full0_vs_full1": _r(pear01, 3),
        "by_region": by_region,
        "correction_out_of_sample_rms_vs_full1": corr_out,
        "loso_scale_by_structure": {v: _r(b) for v, b in loso_scale.items()},
        "pairs_detail": rows,
    }


def costs(regions, full2, jobs, found_found_cached_full_wall):
    full = []
    for v, res in full2.items():
        j = jobs.get(("full", v, FULL_SEED), {})
        full.append({"variant": v, "production_seconds": res.meta["run"].get("wall_seconds"),
                     "job_seconds": j.get("job_seconds"), "n_atoms": None})
    full_prod = float(np.mean([f["production_seconds"] for f in full]))
    jt = [f["job_seconds"] for f in full if f["job_seconds"] is not None]
    full_job = float(np.mean(jt)) if jt else None
    per = {}
    for (v, r), res in regions.items():
        run = res.meta["run"]
        j = jobs.get(("region", v, r), {})
        per[(v, r)] = {"variant": v, "region": r,
                       "production_seconds": run.get("wall_seconds"),
                       "backend_total_seconds": run.get("total_seconds"),
                       "job_seconds": j.get("job_seconds"),
                       "n_atoms": run.get("n_atoms"),
                       "speedup_production": _r(full_prod / run["wall_seconds"], 3),
                       "speedup_job": (None if full_job is None or not j else
                                       _r(full_job / j["job_seconds"], 3))}
    by_s: dict[str, list] = {}
    for (v, _), p in per.items():
        by_s.setdefault(v, []).append(p)

    def mean_speed(key):
        return lambda its: float(np.mean([p[key] for it in its for p in it
                                          if p[key] is not None]))

    def frac(key, full_cost):
        src = "production_seconds" if key == "production" else "job_seconds"
        return lambda its: float(np.mean([p[src] for it in its for p in it
                                          if p[src] is not None])) / full_cost

    by_region = {}
    for r in range(7):
        ps = [p for (v, rr), p in per.items() if rr == r]
        if ps:
            by_region[r] = {"pairs": len(ps),
                            "n_atoms_mean": _r(np.mean([p["n_atoms"] for p in ps]), 1),
                            "speedup_production_mean": _r(np.mean(
                                [p["speedup_production"] for p in ps]), 3),
                            "speedup_job_mean": (None if full_job is None else _r(np.mean(
                                [p["speedup_job"] for p in ps if p["speedup_job"]]), 3))}
    out = {
        "full_runs": full, "full_production_seconds_mean": _r(full_prod, 1),
        "full_job_seconds_mean": _r(full_job, 1),
        "cached_full_runs_production_seconds_mean_other_layout": _r(
            found_found_cached_full_wall, 1),
        "region_pairs": len(per),
        "region_production_seconds_mean": _r(np.mean([p["production_seconds"]
                                                      for p in per.values()]), 1),
        "region_job_seconds_mean": (_r(np.mean([p["job_seconds"] for p in per.values()
                                                 if p["job_seconds"]]), 1)
                                    if any(p["job_seconds"] for p in per.values()) else None),
        "speedup_production": _cluster_ci(by_s, mean_speed("speedup_production")),
        "region_cost_fraction_production": _cluster_ci(by_s, frac("production", full_prod)),
        "by_region": by_region,
    }
    if full_job is not None and any(p["job_seconds"] for p in per.values()):
        out["speedup_job"] = _cluster_ci(by_s, mean_speed("speedup_job"))
        out["region_cost_fraction_job"] = _cluster_ci(by_s, frac("job", full_job))
    out["pairs_detail"] = [per[k] for k in sorted(per)]
    return out, per, full_prod, full_job


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--jobs", default=None, help="jobs log of scripts/run_m2_region_md.py")
    ap.add_argument("--orders", type=int, default=20)
    ap.add_argument("--budget-structures", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "validation" / "m2_region_md"))
    ap.add_argument("--markdown-only", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="plumbing check before all region runs exist: missing regions use "
                         "the read-out value; never for a report")
    ap.add_argument("--list-missing", action="store_true",
                    help="print (variant, region) pairs the loop needs that are not cached, "
                         "then exit without writing a report")
    args = ap.parse_args()
    out = Path(args.out)
    if args.markdown_only:
        out.with_suffix(".md").write_text(markdown(json.loads(out.with_suffix(".json")
                                                              .read_text())))
        print("wrote", out.with_suffix(".md"))
        return
    t0 = time.perf_counter()
    cache = DiskCache(args.cache)
    found = load(cache)
    S = [v for v in [WT, *DEFAULT_VARIANTS] if (v, 0) in found and (v, 1) in found]
    regions = load_regions(cache, S)
    full2 = load_full_seed2(cache)
    jobs = read_jobs(args.jobs)
    if args.smoke and not full2:
        full2 = {WT: found[(WT, 0)]["result"]}
    if not regions or not full2:
        raise SystemExit("run scripts/run_m2_region_md.py first")
    n = len(found[(S[0], 0)]["y"])
    cached_wall = float(np.mean([found[(v, s)]["result"].meta["run"]["wall_seconds"]
                                 for v in S for s in (0, 1)]))
    report: dict = {
        "schema": "fabricabio.m2_region_md/1", "structures": S, "n_residues_per_structure": n,
        "settings": {**PARAMS, "region_size": REGION_SIZE, "buffer_angstrom": BUFFER_ANGSTROM,
                     "restraint_kcal_per_a2": RESTRAINT_KCAL, "region_seed": 0,
                     "full_timing_seed": FULL_SEED, "forcefield": "amber14-all + GBn2",
                     "pool": "8 worker processes x 1 OpenMM CPU thread"},
        "replica_noise_rmse_all_residues": _r(np.sqrt(np.mean(np.concatenate(
            [(found[(v, 0)]["y"] - found[(v, 1)]["y"]) ** 2 for v in S])))),
    }
    report["accuracy"] = accuracy(found, regions, full2, S)
    print("accuracy done", round(time.perf_counter() - t0, 1), "s", flush=True)

    # -- (c) the loop with region-only regions ---------------------------------------------
    rng = np.random.default_rng(0)
    orders = [list(rng.permutation(S)) for _ in range(args.orders)]
    ro = RegionReplay(found, S, cache, region_only=True)
    ro.smoke = args.smoke
    ro.collect_missing = args.list_missing
    rc = RegionReplay(found, S, cache, region_only=True)  # same, labels scale-corrected
    rc.smoke = args.smoke
    rc.collect_missing = args.list_missing
    rc.scale = dict(report["accuracy"]["loso_scale_by_structure"])
    for v in S:  # structures with no region pair: no region labels to correct anyway
        rc.scale.setdefault(v, 1.0)
    rd = RegionReplay(found, S, cache, region_only=False)
    runs = {k: {"unl": [], "whole": [], "picked": [], "full": []}
            for k in ("structure", "residue_region_only", "residue_region_only_corrected",
                      "residue_readout", "residue_region_only_equal_compute")}

    def record(k, rp, order, mode, budget_override=None):
        rep, labels, full_md, picked = rp.run_tracked(order, mode, args.budget_structures,
                                                      budget_override)
        if mode == "structure":
            full_md = [v for v in labels]
        unl, whole = rp.assess(labels, full_md, picked)
        runs[k]["unl"].append(unl)
        runs[k]["whole"].append(whole)
        runs[k]["picked"].append(picked)
        runs[k]["full"].append(full_md)
        return rep

    for order in orders:
        record("structure", ro, order, "structure")
        record("residue_region_only", ro, order, "residue")
        record("residue_readout", rd, order, "residue")
        record("residue_region_only_corrected", rc, order, "residue")
    print("main loop done", round(time.perf_counter() - t0, 1), "s", flush=True)

    # costs with whatever regions exist now (lazy runs included)
    regions = load_regions(cache, S)
    cost, per, full_prod, full_job = costs(regions, full2, jobs, cached_wall)
    full_cost = full_job if full_job is not None else full_prod
    use = "job_seconds" if full_job is not None else "production_seconds"
    mean_region = float(np.mean([p[use] for p in per.values() if p[use]]))
    n_seed = 2
    eq_regions = int((args.budget_structures - n_seed) * full_cost // mean_region)
    eq_budget = n_seed * n + REGION_SIZE * eq_regions
    for order in orders:
        record("residue_region_only_equal_compute", ro, order, "residue", eq_budget)
    print("equal-compute loop done", round(time.perf_counter() - t0, 1), "s", flush=True)
    if args.list_missing:
        need = sorted({(x["variant"], x["region"]) for x in ro.lazy + rc.lazy})
        print(json.dumps(need))
        Path("/workspace/fabricabio-runs/region_pairs_extra.json").write_text(
            json.dumps(need) + "\n")
        print("wrote", len(need), "extra pairs", flush=True)
        return
    regions = load_regions(cache, S)
    cost, per, full_prod, full_job = costs(regions, full2, jobs, cached_wall)

    def mode_seconds(k, src):
        fc = full_job if src == "job_seconds" else full_prod
        tot = []
        for full_md, picked in zip(runs[k]["full"], runs[k]["picked"], strict=True):
            t = len(full_md) * fc
            if k != "structure":
                if k == "residue_readout":
                    t += len({v for v, _ in picked}) * fc  # one full run behind each
                else:
                    for p in picked:
                        val = per[p][src] if p in per else None
                        t += val if val is not None else mean_region
            tot.append(t)
        return {"mean": _r(np.mean(tot), 1), "min": _r(min(tot), 1), "max": _r(max(tot), 1),
                "full_run_equivalents": _r(np.mean(tot) / fc, 2)}

    mode_cost = {}
    for src in ("production_seconds", "job_seconds"):
        if src == "job_seconds" and full_job is None:
            continue
        mode_cost[src] = {k: mode_seconds(k, src) for k in runs}
    cost["mode_md_seconds"] = mode_cost
    cost["equal_compute"] = {"regions": eq_regions, "budget_residues": eq_budget,
                             "basis": use, "mean_region_cost_seconds": _r(mean_region, 1),
                             "full_run_cost_seconds": _r(full_cost, 1)}
    report["cost"] = cost

    def summary(k):
        return {"rmse_unlabeled_vs_seed0": _r(np.mean([pooled(e, "se0", S)
                                                       for e in runs[k]["unl"]])),
                "rmse_unlabeled_vs_seed1": _r(np.mean([pooled(e, "se1", S)
                                                       for e in runs[k]["unl"]])),
                "rmse_whole_answer_vs_seed1": _r(np.mean([pooled(e, "se1", S)
                                                          for e in runs[k]["whole"]])),
                "regions_run_mean": _r(np.mean([len(p) for p in runs[k]["picked"]]), 2),
                "structures_touched_mean": _r(np.mean([len(set(f) | {v for v, _ in p})
                                                       for f, p in zip(runs[k]["full"],
                                                                       runs[k]["picked"],
                                                                       strict=True)]), 2)}

    def diff(a, b):
        return {"unlabeled_vs_seed0": bootstrap_diff(runs[a]["unl"], runs[b]["unl"], "se0", S,
                                                     args.n_boot),
                "unlabeled_vs_seed1": bootstrap_diff(runs[a]["unl"], runs[b]["unl"], "se1", S,
                                                     args.n_boot),
                "whole_answer_vs_seed1": bootstrap_diff(runs[a]["whole"], runs[b]["whole"],
                                                        "se1", S, args.n_boot)}

    comp = {"region_only_minus_structure": diff("residue_region_only", "structure"),
            "corrected_minus_structure": diff("residue_region_only_corrected", "structure"),
            "readout_minus_structure": diff("residue_readout", "structure"),
            "region_only_minus_readout": diff("residue_region_only", "residue_readout"),
            "equal_compute_minus_structure": diff("residue_region_only_equal_compute",
                                                  "structure")}
    survives = comp["region_only_minus_structure"]["unlabeled_vs_seed0"]["bootstrap95"][1] < 0
    report["loop"] = {
        "orders": args.orders, "budget_residues": args.budget_structures * n,
        "strategies": {k: summary(k) for k in runs}, "comparisons": comp,
        "advantage_survives": bool(survives),
        "rule": "95% interval of (region-only per-residue - per-structure), unlabeled "
                "residues vs seed-0 MD, entirely below 0",
        "regions_computed_during_replay": ro.lazy,
        "reference_m2_peresidue_difference": -0.0448,
    }
    if args.smoke:
        report["SMOKE_TEST_NOT_A_RESULT"] = sorted(set(ro.smoke_substituted))
    report["analysis_seconds"] = round(time.perf_counter() - t0, 1)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(report))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".md"),
          round(time.perf_counter() - t0, 1), "s")


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(d, signed=True, nd=4):
    lo, hi = d["bootstrap95"]
    v = d.get("value", d.get("mean_difference"))
    s = "+" if signed else ""
    return f"{v:{s}.{nd}f} [95% {lo:{s}.{nd}f}, {hi:{s}.{nd}f}]"


def markdown(r: dict) -> str:
    a, c, lp = r["accuracy"], r["cost"], r["loop"]
    st, cm = lp["strategies"], lp["comparisons"]
    L = ["# Milestone 2 region-only MD report (GB1, real MD)", ""]
    L += ["Generated by validation/m2_region_md.py from MD run by scripts/run_m2_region_md.py "
          "and the full-structure MD cached by scripts/run_m2_calibration_md.py. The numbers "
          "below are as measured. The sample is small: one 56-residue protein, "
          f"{len(r['structures'])} structures, 40 ps per run.", ""]
    s = r["settings"]
    L += ["## Setup", "",
          f"- Region-only runs: {a['pairs']} (structure, region) pairs, regions of "
          f"{s['region_size']} residues. Each run keeps the region plus a {s['buffer_angstrom']} A "
          "buffer (residues with a heavy atom within that distance of a region heavy atom, "
          "gaps of up to 2 residues filled). The cuts get ACE/NME caps, and the buffer and "
          f"cap heavy atoms are restrained at {s['restraint_kcal_per_a2']} kcal/mol/A^2. "
          f"{s['forcefield']}, {s['equilibration_ps']} ps equilibration, "
          f"{s['production_ps']} ps production, seed {s['region_seed']}.",
          f"- Timing: {s['pool']}. Each time is time.perf_counter() around the node evaluation "
          "(job), plus the backend's own production time. Fresh full-structure runs "
          f"(seed {s['full_timing_seed']}, WT/T25A/D22A) ran in the same pool and serve as "
          "the denominator.", ""]
    L += ["## (a) Accuracy against full-structure MD", "",
          f"On the {a['residues_compared']} residues covered by region-only runs:", "",
          "| comparison | per-residue RMS difference (A) |", "| --- | --- |",
          f"| region-only seed 0 vs full seed 1 | {_f(a['rms_region_vs_full1'])} |",
          f"| region-only seed 0 vs full seed 0 | {_f(a['rms_region_vs_full0'])} |",
          f"| full seed 0 vs full seed 1 (replica noise, same residues) | "
          f"{_f(a['rms_full0_vs_full1_same_residues'])} |", "",
          f"- Excess over the replica noise, RMS(region - full1) - RMS(full0 - full1): "
          f"{_ci(a['excess_rms_over_replica_noise'])} A. The ratio is "
          f"{_ci(a['ratio_to_replica_noise'], False, 2)}.",
          f"- Bias, mean(region - full mean): {_ci(a['bias_vs_full_mean'])} A. Mean RMSF is "
          f"{_f(a['mean_rmsf_region_only'], 3)} A region-only vs {_f(a['mean_rmsf_full'], 3)} A "
          f"full, a relative bias of {_ci(a['relative_bias_of_mean_rmsf'], True, 3)}.",
          "- Pearson correlation with the full-run mean: "
          f"{_f(a['pearson_region_vs_full_mean'], 3)}. "
          f"Full seed 0 vs seed 1 gives {_f(a['pearson_full0_vs_full1'], 3)}.", "",
          "By region (all pairs that were run):", "",
          "| region (residues) | pairs | RMS region vs full1 | RMS full0 vs full1 | bias | "
          "mean full RMSF |", "| --- | --- | --- | --- | --- | --- |"]
    for k, b in a["by_region"].items():
        L.append(f"| {k} ({b['residues_1based'][0]}-{b['residues_1based'][1]}) | {b['pairs']} | "
                 f"{_f(b['rms_region_vs_full1'])} | {_f(b['rms_full0_vs_full1'])} | "
                 f"{b['bias_vs_full_mean']:+.4f} | {_f(b['mean_full_rmsf'], 3)} |")
    co = a["correction_out_of_sample_rms_vs_full1"]
    L += ["", "Corrections, fitted leave-one-structure-out on full seed 0 and scored on the "
          "held-out structure against full seed 1 (RMS, A):", "",
          f"- none: {_ci(co['none'], False)}",
          f"- y = b x: {_ci(co['scale'], False)} (b ranged over {co['fitted_scale_range']})",
          f"- y = a + b x: {_ci(co['linear'], False)} (a ranged over "
          f"{co['fitted_linear_ranges']['a']}, b over {co['fitted_linear_ranges']['b']})", ""]
    L += ["## (b) Compute", "",
          "- Full-structure run (fresh, same pool): production "
          f"{_f(c['full_production_seconds_mean'], 1)} s, "
          f"whole job {_f(c['full_job_seconds_mean'], 1)} s (mean of {len(c['full_runs'])}).",
          f"- Region-only run: production {_f(c['region_production_seconds_mean'], 1)} s, "
          f"whole job {_f(c['region_job_seconds_mean'], 1)} s (mean of {c['region_pairs']}).",
          f"- Speedup per region, production: {_ci(c['speedup_production'], False, 2)}x."
          + (f" Whole job: {_ci(c['speedup_job'], False, 2)}x." if "speedup_job" in c else ""),
          f"- One region costs {_ci(c['region_cost_fraction_production'], False, 3)} of a full "
          "run (production)"
          + (f", {_ci(c['region_cost_fraction_job'], False, 3)} (whole job)."
             if "region_cost_fraction_job" in c else "."), "",
          "| region (residues) | pairs | atoms (mean) | production speedup | job speedup |",
          "| --- | --- | --- | --- | --- |"]
    for k, b in c["by_region"].items():
        rk = 8 * int(k)
        L.append(f"| {k} ({rk + 1}-{rk + 8}) | {b['pairs']} | {b['n_atoms_mean']} | "
                 f"{_f(b['speedup_production_mean'], 2)} | {_f(b['speedup_job_mean'], 2)} |")
    names = {"structure": "per-structure (default)",
             "residue_region_only": "per-residue, region-only MD",
             "residue_region_only_corrected": "per-residue, region-only, LOSO scale-corrected",
             "residue_readout": "per-residue, masked read-out (no saving)",
             "residue_region_only_equal_compute": "per-residue, region-only, equal compute"}
    L += ["", f"Total MD wall time per mode at the budget of {lp['budget_residues']} residues "
          f"(mean over {lp['orders']} orders; full-run equivalents in brackets):", "",
          "| mode | regions run | production s | whole-job s |", "| --- | --- | --- | --- |"]
    mc = c["mode_md_seconds"]
    for k, nm in names.items():
        p = mc["production_seconds"][k]
        j = mc.get("job_seconds", {}).get(k)
        L.append(f"| {nm} | {st[k]['regions_run_mean']} | "
                 f"{p['mean']} ({p['full_run_equivalents']}) | "
                 + (f"{j['mean']} ({j['full_run_equivalents']})" if j else "n/a") + " |")
    eq = c["equal_compute"]
    L += ["", f"The equal-compute run gets {eq['regions']} regions (budget {eq['budget_residues']} "
          f"residues): the 4 non-seed full runs' time ({eq['basis']}, "
          f"{eq['full_run_cost_seconds']} s each) divided by the mean region cost "
          f"({eq['mean_region_cost_seconds']} s).", ""]
    L += ["## (c) Does the per-residue advantage survive?", "",
          "| strategy | unlabeled vs seed-0 MD | unlabeled vs seed-1 | whole answer vs seed-1 | "
          "structures touched |", "| --- | --- | --- | --- | --- |"]
    for k, nm in names.items():
        x = st[k]
        L.append(f"| {nm} | {_f(x['rmse_unlabeled_vs_seed0'])} | "
                 f"{_f(x['rmse_unlabeled_vs_seed1'])} | "
                 f"{_f(x['rmse_whole_answer_vs_seed1'])} | {x['structures_touched_mean']} |")
    L += ["", "Differences (mean over orders, cluster-bootstrap 95%; negative means the first "
          "is better):", ""]
    for k, nm in (("region_only_minus_structure", "region-only per-residue - per-structure"),
                  ("corrected_minus_structure", "scale-corrected region-only - per-structure"),
                  ("readout_minus_structure", "read-out per-residue - per-structure"),
                  ("region_only_minus_readout", "region-only - read-out"),
                  ("equal_compute_minus_structure", "equal-compute region-only - per-structure")):
        d = cm[k]
        L.append(f"- {nm}: unlabeled vs seed 0 {_ci(d['unlabeled_vs_seed0'])}; whole answer vs "
                 f"seed 1 {_ci(d['whole_answer_vs_seed1'])}.")
    L += ["", f"Advantage survives: **{'yes' if lp['advantage_survives'] else 'no'}** (rule: "
          f"{lp['rule']}; m2_peresidue reported {lp['reference_m2_peresidue_difference']:+.4f} A "
          "with read-out regions). Note that a structure in per-structure mode counts its MD "
          "residues as exact on the unlabeled metric, so label error only shows in the "
          "whole-answer column.", ""]
    if lp["regions_computed_during_replay"]:
        L.append(f"Regions the replay asked for that had not been precomputed (run on demand "
                 f"in the analysis process, so timed differently): "
                 f"{lp['regions_computed_during_replay']}.")
        L.append("")
    L += ["## Interpretation", ""] + [f"- {x}" for x in interpretation(r)] + [""]
    L += ["## Limitations", "",
          "- One small protein (GB1, 56 residues, 855 atoms with hydrogens), point mutants of "
          "one fold, 40 ps runs, implicit solvent. GBn2 cost grows about with the square of "
          "the atom count, so the saving per region should grow with protein size. That is "
          "not tested here.",
          "- Restraining the buffer at 1 kcal/mol/A^2 and the 6 A buffer were fixed up front "
          "and not tuned. A stiffer or thinner shell trades accuracy for speed differently.",
          "- Region pairs were chosen from the read-out loop's picks, so region 3 (residues "
          "25-32) has one pair and some regions are over-represented in (a).",
          "- Timings come from 8 concurrent single-thread processes on one 8-core box. Jobs "
          "that ran while the queue drained had less contention. Speedups are ratios within "
          "the same pool, but absolute seconds are box-specific.",
          "- The surrogate's cheap features are identical across these 12 structures, so the "
          "loop's 'learning' is mostly per-position averaging (as in m2_peresidue).",
          "- Region-only MD is implemented for implicit solvent and single-chain proteins only.",
          ""]
    return "\n".join(L)


def interpretation(r: dict) -> list[str]:
    a, c, lp = r["accuracy"], r["cost"], r["loop"]
    out = []
    ex = a["excess_rms_over_replica_noise"]
    if ex["bootstrap95"][0] > 0:
        out.append(f"Region-only RMSF is measurably further from full MD than a second full "
                   f"replica is (excess {ex['value']:+.4f} A, interval above 0).")
    else:
        out.append(f"Region-only RMSF is within replica noise of full MD (excess "
                   f"{ex['value']:+.4f} A, interval includes 0).")
    b = a["bias_vs_full_mean"]
    if b["bootstrap95"][1] < 0:
        out.append(f"It is biased low (mean {b['value']:+.4f} A), as expected when the shell "
                   "around the region is held near its start.")
    elif b["bootstrap95"][0] > 0:
        out.append(f"It is biased high (mean {b['value']:+.4f} A).")
    co = a["correction_out_of_sample_rms_vs_full1"]
    best = min(("scale", "linear"), key=lambda k: co[k]["value"])
    if co[best]["value"] < co["none"]["value"]:
        out.append(f"The {best} correction lowers the out-of-sample RMS from "
                   f"{co['none']['value']:.4f} to {co[best]['value']:.4f} A. It was fitted on "
                   "GB1 itself, so a new protein would need its own calibration runs.")
    else:
        out.append("Neither correction helps out of sample, so none is applied.")
    sp = c["speedup_production"]
    out.append(f"A region run is {sp['value']:.2f}x faster than a full run (production), so "
               f"one region costs about {c['region_cost_fraction_production']['value']:.2f} of a "
               "full run.")
    mc = c["mode_md_seconds"].get("job_seconds", c["mode_md_seconds"]["production_seconds"])
    s_, r_ = mc["structure"]["mean"], mc["residue_region_only"]["mean"]
    if r_ > s_:
        out.append(f"At the same residue budget, per-residue mode with region-only MD still "
                   f"uses MORE MD wall time than per-structure mode ({r_:.0f} s vs {s_:.0f} s). "
                   "Many small regions cost more than a few whole structures because each "
                   "region carries its buffer and per-run overhead.")
    else:
        out.append(f"At the same residue budget, per-residue mode with region-only MD uses "
                   f"less MD wall time than per-structure mode ({r_:.0f} s vs {s_:.0f} s).")
    d = lp["comparisons"]["region_only_minus_structure"]["unlabeled_vs_seed0"]
    out.append(f"With real region-only regions the accuracy difference is "
               f"{d['mean_difference']:+.4f} A [{d['bootstrap95'][0]:+.4f}, "
               f"{d['bootstrap95'][1]:+.4f}], so the advantage "
               + ("survives." if lp["advantage_survives"] else "does not survive the rule."))
    e = lp["comparisons"]["equal_compute_minus_structure"]["unlabeled_vs_seed0"]
    out.append(f"At equal MD wall time ({c['equal_compute']['regions']} regions), per-residue "
               f"minus per-structure is {e['mean_difference']:+.4f} A "
               f"[{e['bootstrap95'][0]:+.4f}, {e['bootstrap95'][1]:+.4f}].")
    out.append("The default allocation stays per structure, and the read-out executor stays "
               "the default region executor.")
    return out


if __name__ == "__main__":
    main()
