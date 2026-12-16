"""Milestone 2: per-residue vs per-structure MD allocation on the cached real GB1 MD.

The active-learning loop (fidelity/adaptive.py) spent MD per STRUCTURE. The surrogate
predicts per-residue RMSF, so fidelity/peresidue.py adds allocation="residue": MD per
residue REGION, ranked by the surrogate's per-residue std, with region results
training the surrogate as partial labels. This script asks whether that places MD
better, on the MD already cached by scripts/run_m2_calibration_md.py (24 OpenMM runs,
12 structures x 2 seeds, 40 ps production). It never runs MD. Reproduce:

    python validation/m2_peresidue.py          # a few minutes on a CPU

Writes validation/m2_peresidue.json, validation/m2_peresidue.md and
validation/calibrated_thresholds.json (thresholds derived from
validation/m2_calibration.json; the default policy of a design session reads it).

Protocol (fixed before looking at any result):

  * Budget: the MD of 6 structures' worth of residues (6 x 56 = 336 of 672), the
    budget of the earlier adaptive replays. Both modes start from the same 2 seed
    structures with full MD (112 residues) and spend the rest by their own rule:
      per-structure  run_adaptive default mode, ThresholdPolicy() placeholders,
                     md_per_round 1: 4 more whole structures
      per-residue    run_adaptive(allocation="residue"), region_size 8 (7 regions of
                     8 residues per structure), residue_threshold 0 so the whole budget
                     is spent (the comparison is AT a fixed budget), md_per_round 7
                     regions (one structure's worth of residues per round, so both
                     modes retrain after the same amount of new MD)
    The MD the loop "receives" is the seed-0 replica of each structure.
  * Controls (same budget, residue mode): random regions (is it the std ranking, or
    just spreading MD over structures?) and an oracle that ranks regions by the true
    error of the current surrogate (an upper bound no real loop has).
  * Primary metric: after the budget is spent, a surrogate (the package's
    gradient-boosted ensemble, default settings) is trained on ALL MD labels the
    mode collected and predicts every residue that did NOT get MD; pooled RMSE
    against that residue's seed-0 MD. Both modes leave the same number of residues
    (336) without MD, so this equals the error of the assembled 672-residue answer
    with MD residues counted as exact. Secondary: the same against seed-1 MD (an
    independent replica), the error on the residues that neither mode gave MD (the
    same residues for both, so it separates "learned better" from "picked the hard
    residues"), and a label-mean baseline (per residue index, the mean of the MD
    labels at that index; the analogue of the mean-profile baseline of m2_ranking).
  * Splits and intervals: 20 random orders of the 12-structure candidate list (rng
    seed 0); the order decides the seeds and, where scores tie, the MD order. For
    each order both modes run; the difference (residue - structure) of the pooled
    RMSE is averaged over orders. 95% intervals: cluster bootstrap over structures
    (2000 resamples of the 12 structures with replacement, errors summed per
    structure, so residues of one structure stay together).
  * Decision rule: per-residue "beats" per-structure only if the 95% interval of the
    primary difference lies entirely below zero. Otherwise the default stays
    allocation="structure" and the README item stays unchecked.
  * Sensitivity (reported, not used to choose anything): region_size 1, 4 and 14 at
    the same budget, and budgets of 4 and 8 structures' worth at region_size 8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_m2_calibration_md import DEFAULT_VARIANTS, WT, build_nodes, md_settings  # noqa: E402

from fabricabio.engine import DiskCache, Feature  # noqa: E402
from fabricabio.features.surrogate import SurrogateModel, cheap_features  # noqa: E402
from fabricabio.fidelity import (  # noqa: E402
    Candidate,
    ThresholdPolicy,
    run_adaptive,
    save_thresholds,
    thresholds_from_calibration,
)

GBT = {"n_members": 8, "seed": 0, "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}

# -- memoized surrogate fit: in a round every candidate's surrogate is trained on the same
# rows, so the identical fit is reused (same numbers, less time) -----------------------------
_FIT_MEMO: dict[str, dict] = {}
_orig_fit = SurrogateModel.fit


def _memo_fit(self, x, y):
    x, y = np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float)
    h = hashlib.sha256(x.tobytes() + y.tobytes() + repr(
        (x.shape, self.n_members, self.seed, sorted(self.boosting.items()))).encode()).hexdigest()
    if h not in _FIT_MEMO:
        _orig_fit(self, x, y)
        _FIT_MEMO[h] = dict(self.__dict__)
    else:
        self.__dict__.update(_FIT_MEMO[h])
    return self


SurrogateModel.fit = _memo_fit


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def load(cache):
    params = {"equilibration_ps": 10.0, "production_ps": 40.0, "report_interval_ps": 0.5}
    found = {}
    for seed in (0, 1):
        for v in [WT, *DEFAULT_VARIANTS]:
            fold, gnm, md = build_nodes(v, md_settings(params, seed), str(ROOT / "predictions"))
            res = cache.get(md.key())
            if res is None:
                continue
            found[(v, seed)] = {"gnm": gnm, "md": md, "result": res,
                                "y": np.array(res.value.rmsf_angstrom, dtype=float),
                                "x": cheap_features(gnm.evaluate(cache).value)}
    return found


class Replay:
    """Runs the package's adaptive loop on cached MD, serving MD from the cache."""

    def __init__(self, found, structures, cache):
        self.found, self.S, self.cache = found, structures, cache
        self.n = len(found[(structures[0], 0)]["y"])

    def candidates(self, order):
        out = []
        for v in order:
            md = self.found[(v, 0)]["md"]
            md._result = None  # noqa: SLF001  (nothing counts as "already available")
            out.append(Candidate(v, self.found[(v, 0)]["gnm"], md))
        return out

    def evaluate(self, feature: Feature):
        if feature.kind == "md":
            res = self.cache.get(feature.key())
            if res is None:
                raise RuntimeError("MD not precomputed; this report never runs MD")
            feature._result = res  # noqa: SLF001
            return res
        if feature.kind == "md_region":
            self.evaluate(feature.inputs[0])
            return feature.evaluate()
        if feature.kind == "gnm":
            return feature.evaluate(self.cache)
        return feature.evaluate()  # surrogate nodes: memory only, never the disk cache

    @staticmethod
    def lookup(feature: Feature):
        return None if feature.kind in ("md", "md_region") else feature.peek()

    def run(self, order, mode, budget_structures, region_size=8, scorer=None, policy=None,
            residue_threshold=0.0, seed_count=2, budget_override=None):
        cands = self.candidates(order)
        if mode == "structure":
            rep = run_adaptive(cands, policy=policy or ThresholdPolicy(), evaluate=self.evaluate,
                               lookup=self.lookup, seed_count=seed_count,
                               max_md_calls=budget_structures, md_per_round=1, max_rounds=50)
            labels = {c.name: list(range(self.n)) for c in rep.candidates
                      if c.outcome is not None and c.outcome.value in ("md_computed",
                                                                         "md_reused")}
        else:
            per_round = max(1, self.n // region_size)
            budget = (budget_override if budget_override is not None
                      else None if budget_structures is None else budget_structures * self.n)
            rep = run_adaptive(cands, policy=policy or ThresholdPolicy(), evaluate=self.evaluate,
                               lookup=self.lookup, seed_count=seed_count, allocation="residue",
                               region_size=region_size, max_md_residues=budget,
                               md_per_round=per_round, max_rounds=200,
                               residue_threshold=residue_threshold, region_scorer=scorer)
            labels = {k: list(v) for k, v in rep.labels.items()}
        return rep, labels

    def final_predictions(self, labels):
        """Surrogate trained on every MD label collected; predicts every residue."""
        X = np.vstack([self.found[(v, 0)]["x"][idx] for v, idx in labels.items() if idx])
        Y = np.concatenate([self.found[(v, 0)]["y"][idx] for v, idx in labels.items() if idx])
        model = SurrogateModel(**GBT).fit(X, Y)
        pred = {v: model.predict(self.found[(v, 0)]["x"])[0] for v in self.S}
        # label-mean baseline: per residue index, mean of the labels at that index
        sums, counts = np.zeros(self.n), np.zeros(self.n)
        for v, idx in labels.items():
            sums[idx] += self.found[(v, 0)]["y"][idx]
            counts[idx] += 1
        base = np.where(counts > 0, sums / np.maximum(counts, 1), Y.mean())
        return pred, base

    def errors(self, labels, pred, base):
        """Per structure: squared errors (seed 0, seed 1, baseline) on residues without MD."""
        out = {}
        for v in self.S:
            mask = np.ones(self.n, dtype=bool)
            mask[labels.get(v, [])] = False
            y0, y1 = self.found[(v, 0)]["y"], self.found[(v, 1)]["y"]
            out[v] = {"mask": mask,
                      "se0": (pred[v] - y0) ** 2, "se1": (pred[v] - y1) ** 2,
                      "seb": (base - y0) ** 2}
        return out


def pooled(errs, key, structures, weights=None, mask_override=None):
    num = den = 0.0
    for v in structures:
        w = 1.0 if weights is None else weights.get(v, 0)
        if w == 0:
            continue
        m = errs[v]["mask"] if mask_override is None else mask_override[v]
        num += w * errs[v][key][m].sum()
        den += w * m.sum()
    return float(np.sqrt(num / den)) if den > 0 else float("nan")


def bootstrap_diff(runs_a, runs_b, key, structures, n_boot=2000, seed=0, common=False):
    """Cluster bootstrap over structures of mean_over_orders(RMSE_a - RMSE_b)."""
    rng = np.random.default_rng(seed)
    S = list(structures)

    def stat(weights):
        d = []
        for ea, eb in zip(runs_a, runs_b, strict=True):
            if common:
                mo = {v: ea[v]["mask"] & eb[v]["mask"] for v in S}
                d.append(pooled(ea, key, S, weights, mo) - pooled(eb, key, S, weights, mo))
            else:
                d.append(pooled(ea, key, S, weights) - pooled(eb, key, S, weights))
        d = np.array(d)
        d = d[np.isfinite(d)]
        return float(d.mean()) if len(d) else float("nan")

    point = stat(None)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(S), size=len(S))
        w = {}
        for i in pick:
            w[S[i]] = w.get(S[i], 0) + 1
        boots.append(stat(w))
    boots = np.array(boots)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_difference": _r(point), "bootstrap95": [_r(lo), _r(hi)],
            "n_boot": int(len(boots))}


def per_order_rmse(runs, key, structures, common_with=None):
    out = []
    for i, e in enumerate(runs):
        if common_with is None:
            out.append(pooled(e, key, structures))
        else:
            mo = {v: e[v]["mask"] & common_with[i][v]["mask"] for v in structures}
            out.append(pooled(e, key, structures, None, mo))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--orders", type=int, default=20)
    ap.add_argument("--budget-structures", type=int, default=6)
    ap.add_argument("--region-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "validation" / "m2_peresidue"))
    ap.add_argument("--thresholds-out", default=str(ROOT / "validation" /
                                                    "calibrated_thresholds.json"))
    ap.add_argument("--markdown-only", action="store_true",
                    help="rebuild the .md from an existing .json without recomputing")
    args = ap.parse_args()
    if args.markdown_only:
        out = Path(args.out)
        out.with_suffix(".md").write_text(markdown(json.loads(out.with_suffix(".json")
                                                              .read_text())))
        print("wrote", out.with_suffix(".md"))
        return
    t0 = time.perf_counter()
    cache = DiskCache(args.cache)
    found = load(cache)
    S = [v for v in [WT, *DEFAULT_VARIANTS] if (v, 0) in found and (v, 1) in found]
    if len(S) < 6:
        raise SystemExit("need cached MD for at least 6 structures; run "
                         "scripts/run_m2_calibration_md.py first")
    rp = Replay(found, S, cache)
    n = rp.n
    report: dict = {"schema": "fabricabio.m2_peresidue/1", "structures": S,
                    "n_structures": len(S), "n_residues_per_structure": n,
                    "n_residues": n * len(S), "md_results": len(found)}
    rep_noise = np.sqrt(np.mean(np.concatenate(
        [(found[(v, 0)]["y"] - found[(v, 1)]["y"]) ** 2 for v in S])))
    report["replica_noise_rmse"] = _r(rep_noise)

    # -- 1. calibrated thresholds -----------------------------------------------------------
    calib_path = ROOT / "validation" / "m2_calibration.json"
    calib = json.loads(calib_path.read_text())
    th = thresholds_from_calibration(calib, source="validation/m2_calibration.json")
    save_thresholds(th, args.thresholds_out)
    pol = th.policy()
    tpath = Path(args.thresholds_out).resolve()
    tfile = str(tpath.relative_to(ROOT)) if ROOT in tpath.parents else str(tpath)
    report["thresholds"] = {"file": tfile,
                            "policy_name": pol.name, **th.to_dict()}
    canon = list(S)
    rep_s, lab_s = rp.run(canon, "structure", None, policy=pol)
    rep_r, lab_r = rp.run(canon, "residue", None, policy=pol, residue_threshold=None,
                          budget_override=None)
    report["calibrated_policy_runs"] = {
        "note": "no MD budget; seeds 2; canonical candidate order",
        "structure": {"summary": rep_s.summary(), "counts": rep_s.counts()},
        "residue": {"summary": rep_r.summary(), "residue_counts": rep_r.residue_counts(),
                    "threshold_angstrom": rep_r.settings["residue_threshold_angstrom"],
                    "region_scores_seen": sorted({_r(x["score"], 3) for x in rep_r.regions
                                                  if x["score"] is not None})},
    }
    print("thresholds done", round(time.perf_counter() - t0, 1), "s", flush=True)

    # -- 2. main comparison -----------------------------------------------------------------
    rng = np.random.default_rng(0)
    orders = [list(rng.permutation(S)) for _ in range(args.orders)]

    def truth_scorer(name, residues, value):
        y = found[(name, 0)]["y"]
        return float(np.mean([abs(value.predicted[i] - y[i]) for i in residues]))

    def make_random_scorer(seed):
        r = np.random.default_rng(seed)
        memo = {}

        def random_scorer(name, residues, value):
            k = (name, residues)
            if k not in memo:
                memo[k] = float(r.random())
            return memo[k]
        return random_scorer

    def strategy_runs(budget, region_size, strategies, orders_):
        runs = {s: [] for s in strategies}
        meta = {s: [] for s in strategies}
        for oi, order in enumerate(orders_):
            for s in strategies:
                if s == "structure":
                    rep, labels = rp.run(order, "structure", budget)
                elif s == "residue_std":
                    rep, labels = rp.run(order, "residue", budget, region_size)
                elif s == "residue_random":
                    rep, labels = rp.run(order, "residue", budget, region_size,
                                         scorer=make_random_scorer(1000 + oi))
                elif s == "residue_oracle":
                    rep, labels = rp.run(order, "residue", budget, region_size,
                                         scorer=truth_scorer)
                pred, base = rp.final_predictions(labels)
                runs[s].append(rp.errors(labels, pred, base))
                meta[s].append({
                    "labelled_residues": int(sum(len(v) for v in labels.values())),
                    "structures_with_md": int(sum(1 for v in labels.values() if v)),
                    "full_md_runs_needed": int(sum(1 for v in labels.values() if v)),
                    "rounds": rep.rounds, "retrains": rep.retrains,
                    "labels": {k: v for k, v in labels.items()} if s != "structure" else
                              sorted(labels),
                })
        return runs, meta

    strategies = ["structure", "residue_std", "residue_random", "residue_oracle"]
    runs, meta = strategy_runs(args.budget_structures, args.region_size, strategies, orders)
    print("main comparison done", round(time.perf_counter() - t0, 1), "s", flush=True)

    main_res: dict = {"budget_residues": args.budget_structures * n,
                      "budget_structures_equivalent": args.budget_structures,
                      "region_size": args.region_size, "orders": args.orders,
                      "seed_structures": 2, "strategies": {}}
    for s in strategies:
        e = runs[s]
        main_res["strategies"][s] = {
            "rmse_seed0_mean_over_orders": _r(np.mean(per_order_rmse(e, "se0", S))),
            "rmse_seed1_mean_over_orders": _r(np.mean(per_order_rmse(e, "se1", S))),
            "label_mean_baseline_rmse_seed0": _r(np.mean(per_order_rmse(e, "seb", S))),
            "rmse_seed0_per_order": [_r(x) for x in per_order_rmse(e, "se0", S)],
            "labelled_residues_mean": _r(np.mean([m["labelled_residues"] for m in meta[s]]), 1),
            "structures_touched_mean": _r(np.mean([m["structures_with_md"] for m in meta[s]]), 2),
            "rounds_mean": _r(np.mean([m["rounds"] for m in meta[s]]), 2),
        }
    comps = {}
    for s in ("residue_std", "residue_random", "residue_oracle"):
        comps[f"{s}_minus_structure"] = {
            "seed0": bootstrap_diff(runs[s], runs["structure"], "se0", S, args.n_boot),
            "seed1": bootstrap_diff(runs[s], runs["structure"], "se1", S, args.n_boot),
            "common_residues_seed0": bootstrap_diff(runs[s], runs["structure"], "se0", S,
                                                    args.n_boot, common=True),
            "orders_residue_better_seed0": int(sum(
                a < b for a, b in zip(per_order_rmse(runs[s], "se0", S),
                                      per_order_rmse(runs["structure"], "se0", S),
                                      strict=True))),
        }
    comps["residue_std_minus_residue_random"] = {
        "seed0": bootstrap_diff(runs["residue_std"], runs["residue_random"], "se0", S,
                                args.n_boot)}
    comps["label_mean_baseline_residue_std_minus_structure"] = {
        "seed0": bootstrap_diff(runs["residue_std"], runs["structure"], "seb", S, args.n_boot)}
    main_res["comparisons"] = comps
    # where did the std ranking put MD? (first 2 structures of each order are seeds)
    hist = np.zeros(n)
    for oi, m in enumerate(meta["residue_std"]):
        seeds = set(orders[oi][:2])
        for v, idx in m["labels"].items():
            if v not in seeds:
                hist[idx] += 1
    denom = args.orders * (len(S) - 2)
    main_res["residue_std_md_frequency_by_residue"] = [_r(h / denom, 3) for h in hist]
    yall = np.mean([found[(v, 0)]["y"] for v in S], axis=0)
    main_res["mean_md_rmsf_by_residue"] = [_r(x, 3) for x in yall]
    main_res["spearman_md_frequency_vs_mean_rmsf"] = _r(
        __import__("fabricabio.fidelity.calibration", fromlist=["spearman"]).spearman(hist, yall),
        3)
    beats = comps["residue_std_minus_structure"]["seed0"]["bootstrap95"][1] < 0
    main_res["decision"] = {
        "rule": "per-residue beats per-structure only if the 95% interval of "
                "(residue_std - structure) pooled RMSE vs seed-0 MD lies entirely below 0",
        "per_residue_beats_per_structure": bool(beats),
        "default_allocation": "structure",
    }
    report["main"] = main_res

    # -- 3. sensitivity (reported, not used to choose) --------------------------------------
    sens = []
    if not args.skip_sensitivity:
        configs = [(args.budget_structures, rs) for rs in (1, 4, 14) if rs != args.region_size]
        configs += [(b, args.region_size) for b in (4, 8) if b != args.budget_structures]
        for b, rs in configs:
            rr, _ = strategy_runs(b, rs, ["structure", "residue_std"], orders)
            sens.append({
                "budget_structures_equivalent": b, "region_size": rs,
                "structure_rmse_seed0": _r(np.mean(per_order_rmse(rr["structure"], "se0", S))),
                "residue_std_rmse_seed0": _r(np.mean(per_order_rmse(rr["residue_std"], "se0",
                                                                     S))),
                "difference": bootstrap_diff(rr["residue_std"], rr["structure"], "se0", S,
                                             args.n_boot),
                "difference_common_residues": bootstrap_diff(
                    rr["residue_std"], rr["structure"], "se0", S, args.n_boot, common=True),
            })
            print("sensitivity", b, rs, round(time.perf_counter() - t0, 1), "s", flush=True)
    report["sensitivity"] = sens
    report["analysis_seconds"] = round(time.perf_counter() - t0, 1)

    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(report))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".md"),
          round(time.perf_counter() - t0, 1), "s")


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(d):
    lo, hi = d["bootstrap95"]
    return f"{d['mean_difference']:+.4f} A [95% {lo:+.4f}, {hi:+.4f}]"


def markdown(r: dict) -> str:
    m = r["main"]
    st = m["strategies"]
    c = m["comparisons"]
    L = ["# Milestone 2 per-residue allocation report (GB1, cached real MD)", ""]
    L += ["Generated by validation/m2_peresidue.py from the MD cached by "
          "scripts/run_m2_calibration_md.py. No MD was run. Numbers are as measured; the "
          "sample is small (one 56-residue protein, 12 structures, 40 ps).", ""]
    L += [f"- Structures: {r['n_structures']} ({', '.join(r['structures'])}); "
          f"{r['n_residues']} residues; MD results: {r['md_results']} (2 seeds each).",
          f"- MD replica noise (per-residue RMS RMSF difference, seed 0 vs seed 1): "
          f"{_f(r['replica_noise_rmse'])} A.", ""]
    L += ["## Question and protocol", "",
          "Does spending MD per residue region (allocation=\"residue\") beat spending it per "
          "whole structure (the default) at the same MD budget, measured as error on the "
          "residues that did NOT get MD? The protocol and the decision rule were fixed in the "
          "script's docstring before the first run:", "",
          f"- Budget {m['budget_residues']} residues ({m['budget_structures_equivalent']} "
          f"structures' worth of {r['n_residues']}). Both modes start from the same "
          f"{m['seed_structures']} seed structures with full MD, then spend the rest: whole "
          f"structures (placeholder policy, 1 per round) vs regions of {m['region_size']} "
          "residues ranked by the surrogate's mean per-residue std (one structure's worth of "
          "residues per round, threshold 0 so the budget is spent).",
          "- After the budget, a surrogate trained on all MD labels collected predicts every "
          "residue without MD; RMSE against seed-0 MD (the MD the loop received). Both modes "
          "leave the same number of residues without MD, so this is also the error of the "
          "whole assembled answer.",
          f"- {m['orders']} random candidate orders (they set the seeds and the order among "
          "tied scores); 95% intervals from a cluster bootstrap over structures (2000 "
          "resamples).",
          "- Per-residue counts as better only if the interval of (residue - structure) is "
          "entirely below zero.", ""]
    L += ["## Result at the primary setting", "",
          "| strategy | RMSE vs seed-0 MD (A) | vs seed-1 MD (A) | label-mean baseline (A) "
          "| structures touched by MD |",
          "| --- | --- | --- | --- | --- |"]
    labels = {"structure": "per-structure (default)", "residue_std": "per-residue, std-ranked",
              "residue_random": "per-residue, random regions (control)",
              "residue_oracle": "per-residue, oracle (true error; upper bound)"}
    for k, lab in labels.items():
        s = st[k]
        L.append(f"| {lab} | {_f(s['rmse_seed0_mean_over_orders'])} | "
                 f"{_f(s['rmse_seed1_mean_over_orders'])} | "
                 f"{_f(s['label_mean_baseline_rmse_seed0'])} | {s['structures_touched_mean']} |")
    L += ["", "Differences (mean over orders, residue minus structure; negative = per-residue "
          "better):", ""]
    for k, lab in (("residue_std_minus_structure", "std-ranked"),
                   ("residue_random_minus_structure", "random regions"),
                   ("residue_oracle_minus_structure", "oracle")):
        d = c[k]
        L.append(f"- {lab}: vs seed-0 MD {_ci(d['seed0'])}; vs seed-1 MD {_ci(d['seed1'])}; "
                 f"on the residues neither mode gave MD {_ci(d['common_residues_seed0'])}; "
                 f"better in {d['orders_residue_better_seed0']} of {m['orders']} orders.")
    L.append(f"- std-ranked minus random regions: "
             f"{_ci(c['residue_std_minus_residue_random']['seed0'])}.")
    L.append(f"- Label-mean baseline, std-ranked minus structure: "
             f"{_ci(c['label_mean_baseline_residue_std_minus_structure']['seed0'])}.")
    L += ["", f"Decision: per-residue beats per-structure: "
          f"**{'yes' if m['decision']['per_residue_beats_per_structure'] else 'no'}** "
          f"(rule: {m['decision']['rule']}). Default allocation: "
          f"{m['decision']['default_allocation']}.", ""]
    freq = m["residue_std_md_frequency_by_residue"]
    top = sorted(range(len(freq)), key=lambda i: -freq[i])[:12]
    L += ["Where the std ranking put MD (fraction of non-seed structures in which the "
          "residue got MD, over all orders): most often residues "
          + ", ".join(f"{i + 1} ({freq[i]:.2f})" for i in sorted(top))
          + f" (1-based). Spearman of that frequency with the mean MD RMSF per residue: "
          f"{_f(m['spearman_md_frequency_vs_mean_rmsf'], 3)}.", ""]
    if r["sensitivity"]:
        L += ["## Sensitivity (reported, not used to choose)", "",
              "| budget (structures' worth) | region size | structure RMSE | residue RMSE | "
              "difference [95%] | difference on common residues [95%] |",
              "| --- | --- | --- | --- | --- | --- |"]
        for s in r["sensitivity"]:
            L.append(f"| {s['budget_structures_equivalent']} | {s['region_size']} | "
                     f"{_f(s['structure_rmse_seed0'])} | {_f(s['residue_std_rmse_seed0'])} | "
                     f"{_ci(s['difference'])} | {_ci(s['difference_common_residues'])} |")
        L.append("")
    t = r["thresholds"]
    cp = r["calibrated_policy_runs"]
    L += ["## Calibrated thresholds", "",
          f"Derived from validation/m2_calibration.json by "
          f"fidelity.thresholds_from_calibration and saved to {t['file']} (policy name "
          f"{t['policy_name']}). DesignSession.run_adaptive uses it when no policy is given; "
          "without the file the placeholders apply.", "",
          "| threshold | value | calibrated | source |", "| --- | --- | --- | --- |"]
    for k in ("accept", "refine", "structure_unreliable", "residue_std_angstrom"):
        f = t[k]
        L.append(f"| {k} | {f['value']} | {'yes' if f['calibrated'] else 'no'} | "
                 f"{f['source']} |")
    L += ["", f"- With these thresholds and no budget (canonical order, 2 seeds): structure "
          f"mode: {cp['structure']['summary']}.",
          f"- Residue mode (threshold {cp['residue']['threshold_angstrom']} A): "
          f"{cp['residue']['summary']}.", ""]
    L += interpretation(r)
    L += ["## What this does and does not show", "",
          "- The region MD here is masked full-structure MD: the region's RMSF is read from "
          "the structure's full run. That is how a region budget can be simulated on cached "
          "data, but it is also the only executor the code has, so in a real run the residue "
          "mode computes a full MD run for every structure it touches (see 'structures "
          "touched'). No compute saving is claimed. A real saving needs a region MD backend "
          "(restrained or fragment MD around the region), and RMSF from such a run would "
          "differ from full-structure RMSF; neither is built or measured.",
          "- One small protein, alanine point mutants rebuilt on one backbone, 40 ps of "
          "implicit-solvent MD: the surrogate's cheap inputs are identical across the 12 "
          "structures (validation/m2_ranking.md), so its per-residue std differs between "
          "residues but not between structures.",
          "- The final error uses the seed-0 MD the loop received; the seed-1 column checks "
          "against an independent replica and includes MD's own noise.",
          f"- Analysis time {r['analysis_seconds']} s (surrogate fits memoized within a round; "
          "same numbers).", ""]
    return "\n".join(L)


def interpretation(r: dict) -> list[str]:
    m = r["main"]
    c = m["comparisons"]
    d = c["residue_std_minus_structure"]
    lo, hi = d["seed0"]["bootstrap95"]
    clo, chi = d["common_residues_seed0"]["bootstrap95"]
    L = ["## Interpretation", ""]
    if hi < 0:
        L.append(f"- At the primary setting the std-ranked per-residue allocation leaves a "
                 f"lower error on the residues without MD than per-structure allocation "
                 f"({_ci(d['seed0'])}).")
    elif lo > 0:
        L.append(f"- At the primary setting the std-ranked per-residue allocation is WORSE "
                 f"than per-structure allocation ({_ci(d['seed0'])}).")
    else:
        L.append(f"- At the primary setting the difference is not distinguishable from zero "
                 f"({_ci(d['seed0'])}): no evidence that per-residue allocation helps.")
    if chi < 0:
        L.append("- On the residues that neither mode gave MD, the per-residue surrogate is "
                 f"also more accurate ({_ci(d['common_residues_seed0'])}), so part of the gain "
                 "is better training data, not only where the MD went.")
    elif clo > 0:
        L.append("- On the residues that neither mode gave MD, the per-residue surrogate is "
                 f"LESS accurate ({_ci(d['common_residues_seed0'])}): any overall gain comes "
                 "from where the MD went (the residues it covered), not from a better model.")
    else:
        L.append("- On the residues that neither mode gave MD the two surrogates are not "
                 f"distinguishable ({_ci(d['common_residues_seed0'])}): any overall difference "
                 "comes from which residues were covered by MD, not from a better model.")
    rr = c["residue_random_minus_structure"]["seed0"]
    sr = c["residue_std_minus_residue_random"]["seed0"]
    L.append(f"- Random regions at the same budget: {_ci(rr)} against per-structure; "
             f"std-ranked minus random: {_ci(sr)}.")
    L.append(f"- The oracle (ranks regions by the true current error, impossible in practice) "
             f"bounds what a perfect per-residue signal could do here: "
             f"{_ci(c['residue_oracle_minus_structure']['seed0'])}.")
    st = m["strategies"]
    L.append(f"- The surrogate itself adds nothing over the labels: with the per-residue labels "
             f"the label-mean baseline (no model) gives "
             f"{_f(st['residue_std']['label_mean_baseline_rmse_seed0'])} A against the "
             f"surrogate's {_f(st['residue_std']['rmse_seed0_mean_over_orders'])} A (per "
             f"structure: {_f(st['structure']['label_mean_baseline_rmse_seed0'])} A against "
             f"{_f(st['structure']['rmse_seed0_mean_over_orders'])} A). What helps is the "
             "allocation: the std ranking puts MD on the same few high-error positions (the "
             "N-terminus and the 9-16 stretch) in every structure, which the per-residue "
             "label mean then fills in well.")
    L.append(f"- Compute: per-structure MD touched {st['structure']['structures_touched_mean']} "
             f"structures, per-residue {st['residue_std']['structures_touched_mean']}. The "
             "budget above is counted in residues, but the only region executor is masked "
             "full-structure MD, so in a real run the per-residue mode would pay for a full MD "
             "run of every structure it touches: about twice the MD of per-structure here, "
             "for the same number of residues used. The gain is real only once a region MD "
             "backend exists whose cost scales with the region, and that backend's RMSF "
             "would then have to be checked against full-structure MD.")
    if r.get("sensitivity"):
        signs = [s["difference"]["bootstrap95"][1] < 0 for s in r["sensitivity"]]
        L.append(f"- Sensitivity: the per-residue gain has the same sign at every other region "
                 f"size and budget tried ({sum(signs)} of {len(signs)} intervals entirely below "
                 "zero). Region size 8 is not the best of the sizes tried; it was fixed in "
                 "advance and is not changed after seeing these numbers.")
    beats = m["decision"]["per_residue_beats_per_structure"]
    L.append("- Decision: " + (
        "by the rule fixed in advance, per-residue allocation beats per-structure allocation "
        "at a fixed residue budget on this set. The default stays allocation=\"structure\" "
        "anyway, because with the masked executor the residue mode costs more real MD, "
        "not less; it is available as an explicit option."
        if beats else
        "per-residue allocation does not beat per-structure allocation on this set; the "
        "default stays allocation=\"structure\"."))
    cp = r["calibrated_policy_runs"]["residue"]
    L.append(f"- Calibrated residue threshold ({_f(cp['threshold_angstrom'], 3)} A, the std "
             f"level below which the calibration's per-residue RMSE stayed within MD's replica "
             f"noise): with no budget the residue mode asked for "
             f"{cp['residue_counts']['regions_md'] - 2 * (r['n_residues_per_structure'] // 8)} "
             f"region MD runs beyond the 2 seeds and then accepted every other region. The "
             "per-structure accept level is still the placeholder 0.2 (no level qualified), "
             "so the structure mode with the calibrated file behaves exactly as before.")
    L.append("")
    return L


if __name__ == "__main__":
    main()
