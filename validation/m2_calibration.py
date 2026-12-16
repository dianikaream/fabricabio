"""Milestone 2 calibration report: surrogate vs held-out real MD, MD convergence vs replicas,
data-driven thresholds and an adaptive run on real GB1 MD.

Reads MD that scripts/run_m2_calibration_md.py put in the disk cache; it never runs MD
itself (a missing structure is skipped and listed). Reproduce:

    python scripts/run_m2_calibration_md.py --log md_jobs.jsonl     # hours on a CPU
    python validation/m2_calibration.py --jobs-log md_jobs.jsonl    # seconds

Writes validation/m2_calibration.json and validation/m2_calibration.md.

What is evaluated:
  1. Surrogate, leave-one-structure-out: for each structure, the surrogate
     (features/surrogate.py, default settings) is trained on the MD of all OTHER
     structures and predicts the held-out structure's per-residue RMSF; compared
     with that structure's own MD (replica seed 0, and seed 1 as a second check).
  2. Calibration of the surrogate std (fidelity/calibration.py).
  3. MD's own noise floor: per-residue RMSF difference between the two replicas
     (seeds 0 and 1) of the same structure, and whether the md node's split-half
     convergence number tracks it.
  4. Thresholds: tolerance = the replica noise floor (a surrogate that disagrees
     with an MD run no more than two MD runs disagree with each other is as good
     as another short run). Suggested per-residue std level and per-structure
     accept level for the predictive_spread signal.
  5. run_adaptive on the real set (replica seed 0), MD served from the cache: the
     loop decides which structures "need" MD; its counts are reported together with
     the measured error of every surrogate value it kept, against that structure's
     real MD, which the loop never saw.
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

from run_m2_calibration_md import DEFAULT_VARIANTS, WT, build_nodes, md_settings  # noqa: E402

from fabricabio.engine import DiskCache, Feature  # noqa: E402
from fabricabio.features.surrogate import SurrogateModel, cheap_features  # noqa: E402
from fabricabio.fidelity import Candidate, ThresholdPolicy, run_adaptive  # noqa: E402
from fabricabio.fidelity.calibration import (  # noqa: E402
    calibration_metrics,
    pearson,
    spearman,
    suggest_accept_threshold,
    suggest_std_threshold,
)


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def load(args, cache):
    """{(variant, seed): (gnm_feature, md_feature, gnm_result, md_result)} for cached MD."""
    params = {"equilibration_ps": args.equilibration_ps, "production_ps": args.production_ps,
              "report_interval_ps": args.report_interval_ps}
    found, missing = {}, []
    for seed in args.seeds:
        for v in [WT, *args.variants]:
            _, gnm, md = build_nodes(v, md_settings(params, seed), str(ROOT / "predictions"))
            md_result = cache.get(md.key())
            if md_result is None:
                missing.append(f"{v}/seed{seed}")
                continue
            gnm_result = gnm.evaluate(cache)  # cheap; computes the structure if needed
            found[(v, seed)] = (gnm, md, gnm_result, md_result)
    return found, missing, params


def loso(found, structures, train_seeds, test_seed):
    """Leave-one-structure-out predictions for every structure with test_seed MD."""
    rows = {}
    for held in structures:
        if (held, test_seed) not in found:
            continue
        xs, ys = [], []
        for v in structures:
            if v == held:
                continue
            for s in train_seeds:
                if (v, s) in found:
                    _, _, g, m = found[(v, s)]
                    xs.append(cheap_features(g.value))
                    ys.append(np.array(m.value.rmsf_angstrom))
        model = SurrogateModel(n_members=8, seed=0, n_estimators=100, learning_rate=0.1,
                               max_depth=3).fit(np.vstack(xs), np.concatenate(ys))
        _, _, g, m = found[(held, test_seed)]
        mean, std, ood = model.predict(cheap_features(g.value))
        observed = np.array(m.value.rmsf_angstrom)
        score = min(1.0, float(np.mean(std) / model.spread)) if model.spread > 0 else 1.0
        rows[held] = {"predicted": mean, "std": std, "ood": ood, "observed": observed,
                      "score": score, "spread": model.spread, "n_train_structures": len(xs)}
    return rows


def pooled(rows):
    p = np.concatenate([r["predicted"] for r in rows.values()])
    s = np.concatenate([r["std"] for r in rows.values()])
    o = np.concatenate([r["observed"] for r in rows.values()])
    return p, s, o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--equilibration-ps", type=float, default=10.0)
    ap.add_argument("--production-ps", type=float, default=40.0)
    ap.add_argument("--report-interval-ps", type=float, default=0.5)
    ap.add_argument("--jobs-log", default=None, help="JSON lines from run_m2_calibration_md.py")
    ap.add_argument("--adaptive-budget", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "validation" / "m2_calibration"))
    args = ap.parse_args()
    t0 = time.time()
    cache = DiskCache(args.cache)
    found, missing, params = load(args, cache)
    structures = [v for v in [WT, *args.variants] if (v, 0) in found]
    report: dict = {"schema": "fabricabio.m2_calibration/1", "md_settings": params,
                    "md": "OpenMM 8.6.1, amber14-all + implicit/gbn2 (GBn2), 300 K, Langevin, "
                          "2 fs, HBonds constraints, CPU platform",
                    "structures": structures, "missing_md": missing,
                    "n_md_results": len(found)}

    # -- MD bookkeeping -------------------------------------------------------------------
    jobs = []
    if args.jobs_log and Path(args.jobs_log).exists():
        jobs = [json.loads(line) for line in Path(args.jobs_log).read_text().splitlines()
                if line.strip()]
    md_wall = {(v, s): f[3].meta.get("run", {}).get("wall_seconds") for (v, s), f in found.items()}
    report["md_runs"] = {
        "count": len(found),
        "production_wall_seconds_sum": _r(sum(w for w in md_wall.values() if w), 1),
        "ns_per_day": sorted(_r(f[3].meta.get("run", {}).get("ns_per_day"), 2)
                             for f in found.values()),
        "job_wall_seconds_sum": _r(sum(j.get("wall_s", 0) for j in jobs if "error" not in j), 1)
        if jobs else None,
        "jobs_elapsed_seconds": _r(max((j.get("elapsed_total_s", 0) for j in jobs),
                                       default=0), 1) if jobs else None,
        "failed_jobs": [j for j in jobs if "error" in j],
    }

    # -- 3. replica noise floor and MD convergence ------------------------------------------
    rep_rows, conv = [], []
    for v in structures:
        if (v, 1) not in found:
            continue
        r0 = np.array(found[(v, 0)][3].value.rmsf_angstrom)
        r1 = np.array(found[(v, 1)][3].value.rmsf_angstrom)
        diff = r0 - r1
        rel = float(np.mean(np.abs(diff)) / np.mean((r0 + r1) / 2))
        rep_rows.append(diff)
        for s in (0, 1):
            c = found[(v, s)][3].meta["convergence"]
            conv.append({"structure": v, "seed": s,
                         "split_half_rmsf_change": c["split_half_rmsf_change"],
                         "split_half_rmsd_change": c["split_half_rmsd_change"],
                         "md_uncertainty": c["md_uncertainty"],
                         "replica_rel_rmsf_diff": rel,
                         "replica_rmsf_rmse": float(np.sqrt(np.mean(diff**2)))})
    replica = None
    if rep_rows:
        d = np.concatenate(rep_rows)
        sh = [c["split_half_rmsf_change"] for c in conv]
        rr = [c["replica_rel_rmsf_diff"] for c in conv]
        replica = {
            "n_structures": len(rep_rows), "n_residues": int(len(d)),
            "per_residue_rmse_angstrom": float(np.sqrt(np.mean(d**2))),
            "per_residue_mae_angstrom": float(np.mean(np.abs(d))),
            "convergence": conv,
            "split_half_vs_replica": {
                "n": len(conv), "pearson": pearson(sh, rr) if len(conv) > 2 else None,
                "spearman": spearman(sh, rr) if len(conv) > 2 else None,
                "mean_split_half_rmsf_change": float(np.mean(sh)),
                "mean_replica_rel_rmsf_diff": float(np.mean(rr)),
            },
            "md_uncertainty_values": sorted({_r(c["md_uncertainty"]) for c in conv}),
        }
    report["replicas"] = replica
    tolerance = replica["per_residue_rmse_angstrom"] if replica else None

    # -- 1-2. surrogate leave-one-structure-out ----------------------------------------------
    lo = loso(found, structures, train_seeds=args.seeds, test_seed=0)
    p, s, o = pooled(lo)
    m0 = calibration_metrics(p, s, o)
    lo1 = loso(found, structures, train_seeds=args.seeds, test_seed=1)
    m1 = calibration_metrics(*pooled(lo1)) if len(lo1) >= 2 else None
    # trivial baseline: predict every held-out structure with the mean profile of the others
    base_err = []
    for held, row in lo.items():
        others = [np.array(found[(v, sd)][3].value.rmsf_angstrom) for v in structures
                  if v != held for sd in args.seeds if (v, sd) in found]
        base_err.append(np.mean(others, axis=0) - row["observed"])
    be = np.concatenate(base_err)
    per_structure = []
    for v, row in lo.items():
        err = row["predicted"] - row["observed"]
        per_structure.append({
            "structure": v, "rmse": float(np.sqrt(np.mean(err**2))),
            "pearson": pearson(row["predicted"], row["observed"]),
            "mean_std": float(np.mean(row["std"])), "score_predictive_spread": row["score"],
            "reference_spread": row["spread"], "n_out_of_domain": int(row["ood"].sum()),
            "frac_within_1sigma": float(np.mean(np.abs(err) <= row["std"])),
            "n_train_structures_x_replicas": row["n_train_structures"],
        })
    report["surrogate_loso"] = {
        "setup": "train on all replicas of the other structures, test on the held-out "
                 "structure's seed-0 MD (and separately its seed-1 MD); default surrogate "
                 "settings (8 members x 100 trees, depth 3, lr 0.1)",
        "n_structures": len(lo), "n_residues": m0.n,
        "vs_seed0": m0.to_dict(),
        "vs_seed1": None if m1 is None else m1.to_dict(),
        "baseline_mean_profile_of_others": {"rmse": float(np.sqrt(np.mean(be**2))),
                                            "mae": float(np.mean(np.abs(be)))},
        "per_structure": per_structure,
        "n_out_of_domain_residues": int(sum(r["ood"].sum() for r in lo.values())),
    }

    # -- 4. thresholds -------------------------------------------------------------------------
    thresholds: dict = {"tolerance_angstrom": tolerance,
                        "tolerance_source": "per-residue RMS RMSF difference between replica "
                                            "seeds 0 and 1 (MD's own run-to-run noise)"}
    if tolerance:
        thresholds["per_residue_std"] = suggest_std_threshold(s, o - p, tolerance).to_dict()
        scores = [r["score_predictive_spread"] for r in per_structure]
        rmses = [r["rmse"] for r in per_structure]
        thresholds["per_structure_accept"] = suggest_accept_threshold(
            scores, rmses, tolerance).to_dict()
        thresholds["per_structure_scores"] = sorted(_r(x) for x in scores)
        thresholds["score_vs_rmse_spearman"] = spearman(scores, rmses)
    report["thresholds"] = thresholds

    # -- 5. adaptive run on the real set -------------------------------------------------------
    adaptive = {}
    policies = {"default": ThresholdPolicy()}
    if tolerance and thresholds["per_structure_accept"]["threshold"] is not None:
        acc = thresholds["per_structure_accept"]["threshold"]
        policies["suggested"] = ThresholdPolicy(accept=acc, refine=max(acc, 0.6))
    real = [v for v in structures if (v, 0) in found]
    for label, policy in policies.items():
        nodes = {}
        for v in real:
            found[(v, 0)][1]._result = None  # noqa: SLF001 - each policy starts without MD
            gnm, md = found[(v, 0)][0], found[(v, 0)][1]
            nodes[v] = Candidate(v, gnm, md)
        served = []

        def evaluate(feature: Feature, served=served) -> object:
            if feature.kind == "md":
                result = cache.get(feature.key())
                if result is None:
                    raise RuntimeError("MD not precomputed; this report never runs MD")
                served.append(feature.name)
                feature._result = result  # noqa: SLF001 - keep it in memory like evaluate()
                return result
            return feature.evaluate(cache)

        rep = run_adaptive([nodes[v] for v in real], policy=policy, evaluate=evaluate,
                           lookup=Feature.peek, seed_count=2,
                           max_md_calls=args.adaptive_budget, md_per_round=1)
        kept = []
        for c in rep.candidates:
            if c.outcome is not None and c.outcome.value in ("surrogate", "deferred"):
                kept.append(c.name)
        # measured error of what the loop kept, against the real MD it never saw
        md_names = [c.name for c in rep.candidates if c.outcome is not None
                    and c.outcome.value in ("md_computed", "md_reused")]
        kept_err = {}
        if kept and len(md_names) >= 1:
            xs = [cheap_features(found[(v, 0)][2].value) for v in md_names]
            ys = [np.array(found[(v, 0)][3].value.rmsf_angstrom) for v in md_names]
            model = SurrogateModel(n_members=8, seed=0, n_estimators=100, learning_rate=0.1,
                                   max_depth=3).fit(np.vstack(xs), np.concatenate(ys))
            for v in kept:
                mean, _, _ = model.predict(cheap_features(found[(v, 0)][2].value))
                obs = np.array(found[(v, 0)][3].value.rmsf_angstrom)
                kept_err[v] = float(np.sqrt(np.mean((mean - obs) ** 2)))
        spent = sum(md_wall[(v, 0)] or 0 for v in md_names)
        everything = sum(md_wall[(v, 0)] or 0 for v in real)
        adaptive[label] = {
            "policy": {"accept": policy.accept, "refine": policy.refine},
            "settings": rep.settings, "counts": rep.counts(), "summary": rep.summary(),
            "md_served_from_cache": len(served),
            "outcomes": {c.name: None if c.outcome is None else c.outcome.value
                         for c in rep.candidates},
            "kept_without_md_rmse_vs_real_md": kept_err,
            "md_production_wall_seconds": {"loop_requested": _r(spent, 1),
                                           "md_on_everything": _r(everything, 1)},
            "md_followup_count": len(rep.md_followup),
        }
    report["adaptive"] = adaptive
    report["analysis_seconds"] = _r(time.time() - t0, 1)

    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float))
    out.with_suffix(".md").write_text(markdown(report))
    print(out.with_suffix(".md").read_text())


def markdown(r: dict) -> str:
    sl = r["surrogate_loso"]
    m = sl["vs_seed0"]
    rep = r["replicas"]
    th = r["thresholds"]
    lines = [
        "# Milestone 2 calibration report (GB1, real MD)",
        "",
        "Generated by validation/m2_calibration.py from MD made by "
        "scripts/run_m2_calibration_md.py. Numbers are as measured; sample sizes are small.",
        "",
        f"- MD: {r['md']}; equilibration {r['md_settings']['equilibration_ps']} ps, production "
        f"{r['md_settings']['production_ps']} ps, frames every "
        f"{r['md_settings']['report_interval_ps']} ps.",
        f"- Structures: {len(r['structures'])} ({', '.join(r['structures'])}); "
        f"MD results: {r['n_md_results']}; missing: {r['missing_md'] or 'none'}.",
        f"- MD production wall time (sum over runs): "
        f"{r['md_runs']['production_wall_seconds_sum']} s.",
        "",
        "## Surrogate vs held-out MD (leave one structure out)",
        "",
        f"{sl['n_structures']} structures, {sl['n_residues']} residues, test = seed-0 MD.",
        "",
        f"- RMSE {m['rmse']:.3f} A, MAE {m['mae']:.3f} A, bias {m['bias']:+.3f} A, "
        f"Pearson {_fmt(m['pearson'])}, Spearman {_fmt(m['spearman'])}.",
        f"- Baseline (mean RMSF profile of the other structures): RMSE "
        f"{sl['baseline_mean_profile_of_others']['rmse']:.3f} A.",
        f"- Within 1 sigma: {m['frac_within_1sigma']:.3f} (Gaussian 0.683); within 2 sigma: "
        f"{m['frac_within_2sigma']:.3f} (0.954).",
        f"- z = error/std: mean {m['z_mean']:+.2f}, std {m['z_std']:.2f}, quantiles "
        + ", ".join(f"{k} {v:+.2f}" for k, v in m["z_quantiles"].items()) + ".",
        f"- RMS(error/std) {m['rms_error_over_std']:.2f}; factor to reach 68% coverage "
        f"{m['scale_factor_68']:.2f}; Spearman(std, |error|) {_fmt(m['std_error_spearman'])}.",
        f"- Verdict: {m['verdict']}.",
        "",
        "Reliability (equal-count std bins):",
        "",
        "| std range (A) | n | RMS std | observed RMSE |",
        "| --- | --- | --- | --- |",
    ]
    for b in m["reliability"]:
        lines.append(f"| {b['std_low']:.3f}-{b['std_high']:.3f} | {b['count']} | "
                     f"{b['rms_std']:.3f} | {b['observed_rmse']:.3f} |")
    if sl["vs_seed1"]:
        m1 = sl["vs_seed1"]
        lines += ["", f"Against seed-1 MD instead: RMSE {m1['rmse']:.3f} A, Pearson "
                  f"{_fmt(m1['pearson'])}, within 1 sigma {m1['frac_within_1sigma']:.3f}, "
                  f"within 2 sigma {m1['frac_within_2sigma']:.3f}."]
    lines += ["", "| structure | RMSE (A) | Pearson | mean std | score | within 1 sigma |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s in sl["per_structure"]:
        lines.append(f"| {s['structure']} | {s['rmse']:.3f} | {_fmt(s['pearson'])} | "
                     f"{s['mean_std']:.3f} | {s['score_predictive_spread']:.3f} | "
                     f"{s['frac_within_1sigma']:.2f} |")
    if rep:
        sv = rep["split_half_vs_replica"]
        lines += [
            "", "## MD noise floor and convergence", "",
            f"- Replica (seed 0 vs seed 1) per-residue RMSF difference over "
            f"{rep['n_structures']} structures ({rep['n_residues']} residues): RMSE "
            f"{rep['per_residue_rmse_angstrom']:.3f} A, "
            f"MAE {rep['per_residue_mae_angstrom']:.3f} A.",
            f"- Split-half RMSF change vs replica relative RMSF difference (n = {sv['n']} runs): "
            f"Pearson {_fmt(sv['pearson'])}, Spearman {_fmt(sv['spearman'])}; means "
            f"{sv['mean_split_half_rmsf_change']:.3f} vs {sv['mean_replica_rel_rmsf_diff']:.3f}.",
            f"- md_uncertainty values seen: {rep['md_uncertainty_values']} (the sampling-length "
            "floor dominates at this run length).",
        ]
    lines += ["", "## Thresholds", "",
              f"- Tolerance: {_fmt(th.get('tolerance_angstrom'))} A ({th['tolerance_source']})."]
    if "per_residue_std" in th:
        pr, ps = th["per_residue_std"], th["per_structure_accept"]
        lines += [
            f"- Per-residue std level: {_fmt(pr['threshold'])} A "
            f"(covers {pr['covered']}/{pr['n']} residues, "
            f"RMSE below {_fmt(pr['observed_error_below'])}).",
            f"- Per-structure accept on predictive_spread: {_fmt(ps['threshold'])} "
            f"(covers {ps['covered']}/{ps['n']} structures); "
            f"scores seen {th['per_structure_scores']}; "
            f"Spearman(score, RMSE) {_fmt(th['score_vs_rmse_spearman'])}.",
        ]
    th2 = th.get("per_structure_accept") or {}
    lines += [
        "", "## Threshold decision", "",
        ("- Per-structure accept threshold: NOT changed. "
         f"No score level qualified ({th2.get('rule', 'n/a')}), so ThresholdPolicy keeps its "
         "placeholders (accept 0.2, refine 0.6, structure flag at mean pLDDT < 50).")
        if th2.get("threshold") is None else
        ("- Per-structure accept threshold suggested by the data: "
         f"{_fmt(th2['threshold'])} ({th2['rule']}); see the JSON for the evidence."),
        "- Evidence: "
        f"{len(r['structures'])} structures x {len(r['md_settings']) and r['n_md_results']} MD "
        "runs (2 replica seeds each). A dozen structures of one small protein at tens of "
        "picoseconds is a small sample: these numbers are evidence, not a law.",
        "",
        "## What this does and does not show",
        "",
        "- The MD is short (tens of ps). Per-residue RMSF from such a run is dominated by fast "
        "local motion; the replica comparison above measures how much even that varies between "
        "two seeds.",
        "- Leave-one-structure-out here holds out a point mutant of the SAME protein, so the "
        "structures are nearly identical. It says nothing about a new protein.",
        "- Compare the surrogate's RMSE with the baseline row above before reading anything into "
        "the correlation: predicting the mean profile of the other structures is a strong "
        "baseline when every structure is a point mutant of one another.",
        "- No accuracy or compute-saving claim is made from the adaptive counts; the wall-time "
        "numbers are the measured production time of the MD runs involved, nothing more.",
        "",
    ]
    lines += ["", "## Adaptive run on the real set (MD served from the cache)", ""]
    for label, a in r["adaptive"].items():
        lines += [
            f"- {label} policy (accept {a['policy']['accept']}, refine {a['policy']['refine']}): "
            f"{a['summary']}.",
            f"  MD production wall time the loop asked for: "
            f"{a['md_production_wall_seconds']['loop_requested']} s vs "
            f"{a['md_production_wall_seconds']['md_on_everything']} s for MD on everything.",
            "  Left without MD (surrogate or deferred), surrogate RMSE vs their real MD: "
            + (", ".join(f"{k} {v:.3f} A" for k, v in a["kept_without_md_rmse_vs_real_md"].items())
               or "none") + ".",
        ]
    return "\n".join(lines) + "\n"


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


if __name__ == "__main__":
    main()
