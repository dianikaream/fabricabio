"""Validate the stability pipeline against experimental GB1 ddG (Nisthal 2019).

Runs scripts/run_gb1_stability.py's pipeline for a pre-registered, stratified
subset of the benchmark (validation/stability_criteria.json fixes its size and
seed), then reports Spearman/Pearson with bootstrap intervals, a leave-one-out
calibrated RMSE, error-bar coverage and a PASS/FAIL against the criteria. The
published Rosetta predictions on the same mutants are scored for context.

    python scripts/validate_gb1_stability.py                      # dev MD (tiny)
    python scripts/validate_gb1_stability.py --production-ps 200 --snapshots 20 --frames 10
    python scripts/validate_gb1_stability.py --rosetta-only       # no simulation

Writes validation/results/stability_predictions.csv, stability_report.json and
validation/gb1_stability_calibration.json (feed the latter to
run_gb1_stability.py --calibration). WT MD is shared and everything is cached,
so an interrupted run resumes where it stopped.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fabricabio.validation.stability import (  # noqa: E402
    StabilityCriteria,
    judge,
    load_benchmark,
    score,
    select_subset,
    write_report,
)

BENCHMARK = "data/benchmark/gb1_nisthal2019_ddg.csv"


def fmt(s):
    line = (f"{s.label}: n={s.n}  Spearman {s.spearman:+.2f} [{s.spearman_ci[0]:+.2f}, {s.spearman_ci[1]:+.2f}]"
            f"  Pearson {s.pearson:+.2f} [{s.pearson_ci[0]:+.2f}, {s.pearson_ci[1]:+.2f}]")
    if s.loo_rmse_kcal is not None:
        line += f"  LOO-RMSE {s.loo_rmse_kcal:.2f} kcal/mol"
    if s.coverage_1sigma is not None:
        line += f"  coverage 1s/2s {s.coverage_1sigma:.0%}/{s.coverage_2sigma:.0%}"
    return line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--criteria", default="validation/stability_criteria.json")
    p.add_argument("--benchmark", default=BENCHMARK)
    p.add_argument("--limit", type=int, default=None, help="only the first N subset mutants (smoke test)")
    p.add_argument("--rosetta-only", action="store_true")
    p.add_argument("--equilibration-ps", type=float, default=2.0)
    p.add_argument("--production-ps", type=float, default=8.0)
    p.add_argument("--report-interval-ps", type=float, default=2.0)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="validation/results")
    args = p.parse_args()

    crit_data = json.loads(Path(args.criteria).read_text())
    criteria = StabilityCriteria.from_json(args.criteria)
    entries = load_benchmark(args.benchmark)
    subset = select_subset(entries, crit_data["subset_size"], crit_data["subset_seed"],
                           crit_data.get("exclude_proline", True))
    if args.limit:
        subset = subset[: args.limit]
    print("subset:", " ".join(f"{e.mutation}({e.ddg_kcal:+.2f})" for e in subset))

    scores = []
    full = [e for e in entries if not e.censored and e.rosetta is not None]
    scores.append(score("rosetta (published, all non-censored)", [e.rosetta for e in full],
                        [e.ddg_kcal for e in full], calibrate=False))
    ros = [e for e in subset if e.rosetta is not None]
    if len(ros) >= 4:
        scores.append(score("rosetta (published, subset)", [e.rosetta for e in ros], [e.ddg_kcal for e in ros]))
    for s in scores:
        print(fmt(s))
    if args.rosetta_only:
        return

    from run_gb1_stability import build_pipeline

    from fabricabio.backends.md_base import MDSettings
    from fabricabio.backends.stability_lra import LRAStabilityEstimator
    from fabricabio.engine import DiskCache

    settings = MDSettings.implicit_defaults(equilibration_ps=args.equilibration_ps,
                                            production_ps=args.production_ps,
                                            report_interval_ps=args.report_interval_ps)
    estimator = LRAStabilityEstimator(max_frames=args.frames, threads=args.threads)
    cache = DiskCache(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, e in enumerate(subset, 1):
        print(f"[{i}/{len(subset)}] {e.mutation} ...", flush=True)
        try:
            _, _, node = build_pipeline([e.mutation], settings, args.snapshots, estimator, threads=args.threads)
            r = node.evaluate(cache)
        except Exception as error:  # report and continue; failures are listed, not hidden
            print(f"   FAILED: {error}")
            rows.append({"mutation": e.mutation, "experiment": e.ddg_kcal, "raw": "", "sigma": "", "error": str(error)})
            continue
        rows.append({"mutation": e.mutation, "experiment": e.ddg_kcal, "raw": r.value.raw_ddg,
                     "sigma": r.value.sampling_sigma_kcal, "error": ""})
        print(f"   raw {r.value.raw_ddg:+.2f} +/- {r.value.sampling_sigma_kcal:.2f}  exp {e.ddg_kcal:+.2f}")

    with (out / "stability_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["raw"] != ""]
    if len(ok) < 4:
        print(f"only {len(ok)} successful predictions; not enough to score")
        return
    ours = score("fabricabio lra-gbn2", [r["raw"] for r in ok], [r["experiment"] for r in ok],
                 sigma=[r["sigma"] for r in ok])
    scores.append(ours)
    passed, reasons = judge(ours, criteria)
    print("\n" + fmt(ours))
    print("verdict vs pre-registered criteria:", "PASS" if passed else "FAIL")
    for reason in reasons:
        print("  -", reason)
    md = {"equilibration_ps": args.equilibration_ps, "production_ps": args.production_ps,
          "snapshots": args.snapshots, "frames": args.frames, "solvent": "implicit"}
    write_report(out / "stability_report.json", scores,
                 {"passed": passed, "reasons": reasons, "md": md, "n_failed": len(rows) - len(ok)})
    Path("validation/gb1_stability_calibration.json").write_text(json.dumps({
        "slope": ours.slope, "intercept": ours.intercept, "model_rmse_kcal": ours.loo_rmse_kcal,
        "n": ours.n, "md": md, "note": "linear fit of raw LRA scores to Nisthal 2019; model error = LOO RMSE"},
        indent=1))
    print(f"wrote {out}/stability_report.json, stability_predictions.csv, validation/gb1_stability_calibration.json")


if __name__ == "__main__":
    main()
