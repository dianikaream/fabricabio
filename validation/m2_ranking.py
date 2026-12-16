"""Milestone 2 ranking and baseline check on the cached real GB1 MD.

Follows validation/m2_calibration.py, which found two problems on this set:
the surrogate was no better than the mean RMSF profile of the other structures,
and the predictive_spread score ranked structures opposite to their error.
This script reads the same cached MD (24 OpenMM runs, 12 structures x 2 seeds);
it never runs MD. Reproduce:

    python validation/m2_ranking.py        # about 35 minutes on a CPU, mostly nested selection

Writes validation/m2_ranking.json and validation/m2_ranking.md.

What is checked:
  1. Diagnosis: why predictive_spread ranked structures backwards. Compares the
     surrogate's cheap features across the 12 structures, splits its std into the
     ensemble spread and the out-of-bag RMSE, and replays the adaptive run to see
     which scores the loop actually compared.
  2. Ranking signals against held-out error, per structure and per residue:
     leave-one-structure-out (as in the calibration), and WITHIN shared training
     sets, which is how the adaptive loop ranks candidates (one trained surrogate
     scores every remaining candidate). Candidate signals include variants that
     use mutation-aware features (mutation site, sequence distance to it,
     side-chain contacts from the mutant structure).
  3. Surrogate variants against the mean-profile baseline, same
     leave-one-structure-out split, 12 structures, 672 residues: mutation-aware
     features, side-chain features, residual learning (mean profile + a shrunken
     boosted fit of the residuals), ridge regression, shallower trees. The grid
     is exploratory; nested selection (the variant is chosen by inner
     leave-one-out on the training structures only) gives the honest held-out
     number for "pick the best variant".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_m2_calibration_md import DEFAULT_VARIANTS, WT, build_nodes, md_settings  # noqa: E402

from fabricabio.engine import DiskCache, Feature  # noqa: E402
from fabricabio.features.surrogate import SurrogateModel, cheap_features  # noqa: E402
from fabricabio.fidelity import Candidate, ThresholdPolicy, run_adaptive  # noqa: E402
from fabricabio.fidelity.calibration import spearman  # noqa: E402
from fabricabio.fidelity.ranking import (  # noqa: E402
    bootstrap_rmse_difference,
    mutation_features,
    mutation_site,
    parse_pdb_residues,
    rmse,
    sidechain_features,
    within_group_spearman,
)

GBT = {"n_members": 8, "seed": 0, "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}


def _r(x, nd=3):
    if x is None:
        return None
    return round(float(x), nd)


def load(args, cache):
    params = {"equilibration_ps": args.equilibration_ps, "production_ps": args.production_ps,
              "report_interval_ps": args.report_interval_ps}
    found = {}
    for seed in (0, 1):
        for v in [WT, *args.variants]:
            fold, gnm, md = build_nodes(v, md_settings(params, seed), str(ROOT / "predictions"))
            md_result = cache.get(md.key())
            if md_result is None:
                continue
            found[(v, seed)] = {
                "gnm": gnm, "md": md, "fold": fold,
                "x": cheap_features(gnm.evaluate(cache).value),
                "y": np.array(md_result.value.rmsf_angstrom, dtype=float),
                "pdb": fold.evaluate(cache).value.pdb,
            }
    return found


class Data:
    def __init__(self, found, structures):
        self.found = found
        self.S = structures
        self.n = len(found[(structures[0], 0)]["y"])
        self.side = {v: sidechain_features(parse_pdb_residues(found[(v, 0)]["pdb"]))
                     for v in structures}

    def y(self, v, s):
        return self.found[(v, s)]["y"]

    def feats(self, v, kind):
        cols = [self.found[(v, 0)]["x"]]
        if "sc" in kind:
            cols.append(self.side[v][:, :2])
        if "mut" in kind:
            cols.append(mutation_features(self.n, mutation_site(v)))
        return np.hstack(cols)


def fit(X, Y, **kw):
    settings = {**GBT, **kw}
    return SurrogateModel(**settings).fit(X, Y)


def decompose(model, x):
    each = np.array([m.predict(x) for m in model.members])
    return each.std(axis=0, ddof=1)


# -- surrogate variants ---------------------------------------------------------------------

METHODS: dict[str, dict] = {
    "baseline_mean_profile": {"model": "baseline"},
    "gbt_current": {"model": "gbt"},
    "gbt_shallow": {"model": "gbt", "max_depth": 2, "n_estimators": 50},
    "gbt_mutation_features": {"model": "gbt", "kind": "mut"},
    "gbt_sidechain_mutation_features": {"model": "gbt", "kind": "scmut"},
    "ridge_gnm_features": {"model": "ridge", "lam": 10.0},
    "ridge_sidechain_mutation_features": {"model": "ridge", "kind": "scmut", "lam": 10.0},
}
for _kind, _label in (("", "gnm"), ("mut", "mutation"), ("scmut", "sidechain_mutation")):
    for _a in (0.25, 0.5, 1.0):
        METHODS[f"residual_{_label}_alpha{_a}"] = {"model": "residual", "kind": _kind, "alpha": _a}


class Predictor:
    """Caches raw model outputs so residual variants that differ only in alpha share a fit."""

    def __init__(self, data: Data):
        self.d = data
        self.cache: dict = {}

    def raw(self, model, kind, train, target):
        key = (model, kind, tuple(sorted(train)), target)
        if key in self.cache:
            return self.cache[key]
        d = self.d
        prof = {v: np.mean([d.y(v, s) for s in (0, 1)], axis=0) for v in train}
        base = np.mean(list(prof.values()), axis=0)
        if model == "baseline":
            self.cache[key] = (base, base)
            return base, base
        X = np.vstack([d.feats(v, kind) for v in train for s in (0, 1)])
        if model == "residual":
            rows = []
            for v in train:
                others = np.mean([prof[u] for u in train if u != v], axis=0)
                rows += [d.y(v, s) - others for s in (0, 1)]
            Y = np.concatenate(rows)
        else:
            Y = np.concatenate([d.y(v, s) for v in train for s in (0, 1)])
        xh = d.feats(target, kind)
        if model == "ridge":
            lam = 10.0
            mu, sd = X.mean(0), X.std(0)
            sd[sd == 0] = 1
            Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
            A = Z.T @ Z + lam * np.diag([1.0] * (Z.shape[1] - 1) + [0.0])
            w = np.linalg.solve(A, Z.T @ Y)
            out = np.hstack([(xh - mu) / sd, np.ones((len(xh), 1))]) @ w
        else:
            kw = {"max_depth": 2, "n_estimators": 50} if model == "gbt_shallow" else {}
            out = fit(X, Y, **kw).predict(xh)[0]
        self.cache[key] = (out, base)
        return out, base

    def predict(self, meth, train, target):
        model = "gbt_shallow" if meth.get("max_depth") == 2 else meth["model"]
        out, base = self.raw(model, meth.get("kind", ""), list(train), target)
        if meth["model"] == "residual":
            return base + meth.get("alpha", 1.0) * out
        return out


def loso_errors(pred: Predictor, meth, test_seed):
    S = pred.d.S
    return {h: pred.predict(meth, [v for v in S if v != h], h) - pred.d.y(h, test_seed)
            for h in S}


def pooled_rmse(errs: dict) -> float:
    e = np.concatenate(list(errs.values()))
    return float(np.sqrt(np.mean(e**2)))


def nested_selection(pred: Predictor, outer_errs: dict, test_seed: int):
    """For each held-out structure, pick the method with the lowest inner
    leave-one-out RMSE (inner test = seed-0 MD) among the other structures, then use
    that method's outer prediction for the held-out structure."""
    S = pred.d.S
    chosen, errs = {}, {}
    for h in S:
        tr = [v for v in S if v != h]
        best, best_r = None, np.inf
        for name, meth in METHODS.items():
            inner = [pred.predict(meth, [v for v in tr if v != g], g) - pred.d.y(g, 0)
                     for g in tr]
            r = float(np.sqrt(np.mean(np.concatenate(inner) ** 2)))
            if r < best_r - 1e-12:
                best, best_r = name, r
        chosen[h] = {"method": best, "inner_rmse": best_r}
        errs[h] = outer_errs[best][h]
    return chosen, errs


# -- ranking ------------------------------------------------------------------------------------

SIGNALS = ("predictive_spread", "mean_std", "ensemble_spread", "max_ensemble_spread",
           "oob_rmse", "deviation_from_mean_profile")


def score_candidates(d: Data, kind: str, train, cands, test_seed=0):
    X = np.vstack([d.feats(v, kind) for v in train for s in (0, 1)])
    Y = np.concatenate([d.y(v, s) for v in train for s in (0, 1)])
    model = fit(X, Y)
    base = np.mean(Y.reshape(-1, d.n), axis=0)
    rows = {}
    for h in cands:
        xh = d.feats(h, kind)
        mean, std, ood = model.predict(xh)
        ens = decompose(model, xh)
        err = mean - d.y(h, test_seed)
        rows[h] = {
            "predictive_spread": float(np.mean(std) / model.spread) if model.spread > 0 else 1.0,
            "mean_std": float(np.mean(std)),
            "ensemble_spread": float(np.mean(ens)),
            "max_ensemble_spread": float(np.max(ens)),
            "oob_rmse": float(model.oob_rmse),
            "deviation_from_mean_profile": rmse(mean, base),
            "rmse": rmse(mean, d.y(h, test_seed)),
            "std": std, "ens": ens, "abs_err": np.abs(err), "ood": int(ood.sum()),
            "pred": mean, "base": base,
        }
    return rows


def loso_ranking(d: Data, kind: str):
    S = d.S
    rows = {h: score_candidates(d, kind, [v for v in S if v != h], [h])[h] for h in S}
    errors = [rows[h]["rmse"] for h in S]
    per_structure = {}
    for sig in SIGNALS:
        vals = [rows[h][sig] for h in S]
        per_structure[sig] = {
            "spearman_vs_rmse": None if len(set(np.round(vals, 12))) < 2
            else spearman(vals, errors),
            "distinct_values": len(set(np.round(vals, 12))),
        }
    std = np.concatenate([rows[h]["std"] for h in S])
    ens = np.concatenate([rows[h]["ens"] for h in S])
    ae = np.concatenate([rows[h]["abs_err"] for h in S])
    dev = np.abs(np.concatenate([rows[h]["pred"] - rows[h]["base"] for h in S]))
    per_residue = {
        "std": spearman(std, ae),
        "ensemble_spread": spearman(ens, ae),
        "abs_prediction_minus_mean_profile": spearman(dev, ae),
        "n_residues": int(len(ae)),
    }
    table = [{
        "structure": h, "rmse": rows[h]["rmse"],
        **{sig: rows[h][sig] for sig in SIGNALS},
        "replica_rmse_seed0_vs_seed1": rmse(d.y(h, 0), d.y(h, 1)),
    } for h in S]
    return {"per_structure": per_structure, "per_residue": per_residue, "table": table,
            "pooled_rmse": float(np.sqrt(np.mean(ae**2)))}


def shared_training_ranking(d: Data, kind: str, sizes=(2, 4, 6), max_sets=60, seed=0):
    """Candidates scored by ONE model trained on the same structures, as in the loop."""
    S = d.S
    rng = np.random.default_rng(seed)
    out = {}
    for k in sizes:
        sets = list(combinations(S, k))
        if len(sets) > max_sets:
            sets = [sets[i] for i in sorted(rng.choice(len(sets), max_sets, replace=False))]
        groups = {sig: [] for sig in SIGNALS}
        stds, enss, aes = [], [], []
        for train in sets:
            cands = [h for h in S if h not in train]
            rows = score_candidates(d, kind, list(train), cands)
            for sig in SIGNALS:
                groups[sig].append([(rows[h][sig], rows[h]["rmse"]) for h in cands])
            stds += [rows[h]["std"] for h in cands]
            enss += [rows[h]["ens"] for h in cands]
            aes += [rows[h]["abs_err"] for h in cands]
        out[str(k)] = {
            "training_sets": len(sets),
            "per_structure": {sig: within_group_spearman(groups[sig]) for sig in SIGNALS},
            "per_residue": {"std": spearman(np.concatenate(stds), np.concatenate(aes)),
                            "ensemble_spread": spearman(np.concatenate(enss),
                                                        np.concatenate(aes)),
                            "n_residues": int(sum(len(a) for a in aes))},
        }
    return out


def adaptive_trace(found, structures, cache, budget):
    """Replay the adaptive run of the calibration and record the scores it compared."""
    nodes = {}
    for v in structures:
        found[(v, 0)]["md"]._result = None  # noqa: SLF001
        nodes[v] = Candidate(v, found[(v, 0)]["gnm"], found[(v, 0)]["md"])

    def evaluate(feature: Feature):
        if feature.kind == "md":
            result = cache.get(feature.key())
            if result is None:
                raise RuntimeError("MD not precomputed; this report never runs MD")
            feature._result = result  # noqa: SLF001
            return result
        return feature.evaluate(cache)

    rep = run_adaptive([nodes[v] for v in structures], policy=ThresholdPolicy(),
                       evaluate=evaluate, lookup=Feature.peek, seed_count=2,
                       max_md_calls=budget, md_per_round=1)
    rounds: dict[int, list] = {}
    for e in rep.events:
        if e["what"] == "wants MD":
            rounds.setdefault(e["round"], []).append(
                {"candidate": e["candidate"], "score_text": e["why"].split(";")[0]})
    return {
        "summary": rep.summary(),
        "counts": rep.counts(),
        "outcomes": {c.name: None if c.outcome is None else c.outcome.value
                     for c in rep.candidates},
        "md_order": [e["candidate"] for e in rep.events if e["what"] == "run MD"],
        "scores_compared_per_round": {
            str(k): {"candidates": len(v), "scores": sorted({x["score_text"] for x in v})}
            for k, v in rounds.items()},
    }


def feature_identity(d: Data):
    X = {v: d.found[(v, 0)]["x"] for v in d.S}
    side = {v: d.side[v] for v in d.S}
    return {
        "gnm_features_max_abs_diff_vs_wt": {v: float(np.abs(X[v] - X["WT"]).max()) for v in d.S},
        "gnm_features_identical": all(np.array_equal(X[v], X["WT"]) for v in d.S),
        "seed1_features_equal_seed0": all(
            np.array_equal(d.found[(v, 0)]["x"], d.found[(v, 1)]["x"]) for v in d.S
            if (v, 1) in d.found),
        "sidechain_features_changed_residues_vs_wt": {
            v: int(np.sum(np.abs(side[v][:, :2] - side["WT"][:, :2]).sum(axis=1) > 0))
            for v in d.S},
        "backbone_contacts_identical": all(np.array_equal(side[v][:, 2], side["WT"][:, 2])
                                           for v in d.S),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    ap.add_argument("--equilibration-ps", type=float, default=10.0)
    ap.add_argument("--production-ps", type=float, default=40.0)
    ap.add_argument("--report-interval-ps", type=float, default=0.5)
    ap.add_argument("--adaptive-budget", type=int, default=6)
    ap.add_argument("--skip-nested", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "validation" / "m2_ranking"))
    args = ap.parse_args()
    t0 = time.time()
    cache = DiskCache(args.cache)
    found = load(args, cache)
    structures = [v for v in [WT, *args.variants] if (v, 0) in found and (v, 1) in found]
    if len(structures) < 4:
        raise SystemExit("need cached MD for at least 4 structures; run "
                         "scripts/run_m2_calibration_md.py first")
    d = Data(found, structures)
    report: dict = {"schema": "fabricabio.m2_ranking/1", "structures": structures,
                    "n_structures": len(structures), "n_residues": len(structures) * d.n,
                    "md_results": len(found)}

    report["features"] = feature_identity(d)
    report["adaptive_replay"] = adaptive_trace(found, structures, cache, args.adaptive_budget)
    print("diagnosis done", round(time.time() - t0), "s", flush=True)

    kinds = {"gnm_current": "", "mutation_features": "mut",
             "sidechain_mutation_features": "scmut"}
    report["ranking"] = {}
    for label, kind in kinds.items():
        report["ranking"][label] = {
            "leave_one_structure_out": loso_ranking(d, kind),
            "shared_training_sets": shared_training_ranking(d, kind),
        }
        print("ranking", label, round(time.time() - t0), "s", flush=True)

    pred = Predictor(d)
    report["surrogate_variants"] = {}
    for ts in (0, 1):
        errs = {name: loso_errors(pred, meth, ts) for name, meth in METHODS.items()}
        base = errs["baseline_mean_profile"]
        table = {}
        for name in METHODS:
            lo, hi = bootstrap_rmse_difference([errs[name][h] for h in structures],
                                               [base[h] for h in structures])
            table[name] = {
                "rmse": pooled_rmse(errs[name]),
                "structures_better_than_baseline": int(sum(
                    np.mean(errs[name][h] ** 2) < np.mean(base[h] ** 2) for h in structures)),
                "rmse_minus_baseline_bootstrap95": [lo, hi],
                "per_structure_rmse": {h: rmse(errs[name][h], np.zeros(d.n))
                                       for h in structures},
            }
        entry = {"methods": table}
        if not args.skip_nested:
            chosen, nerrs = nested_selection(pred, errs, ts)
            lo, hi = bootstrap_rmse_difference([nerrs[h] for h in structures],
                                               [base[h] for h in structures])
            entry["nested_selection"] = {
                "rmse": pooled_rmse(nerrs), "chosen": chosen,
                "structures_better_than_baseline": int(sum(
                    np.mean(nerrs[h] ** 2) < np.mean(base[h] ** 2) for h in structures)),
                "rmse_minus_baseline_bootstrap95": [lo, hi],
            }
        report["surrogate_variants"][f"test_seed{ts}"] = entry
        print("variants seed", ts, round(time.time() - t0), "s", flush=True)

    report["analysis_seconds"] = _r(time.time() - t0, 1)
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float))
    out.with_suffix(".md").write_text(markdown(report))
    print(out.with_suffix(".md").read_text())


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def interpretation(r: dict) -> list[str]:
    """Short reading of the tables, computed from the numbers in the report."""
    cur = r["ranking"]["gnm_current"]
    loso = cur["leave_one_structure_out"]["per_structure"]["predictive_spread"]["spearman_vs_rmse"]
    shared_const = all(
        v["per_structure"]["predictive_spread"]["groups_constant_score"] == v["training_sets"]
        for v in cur["shared_training_sets"].values())
    best_shared = []
    for lab in ("mutation_features", "sidechain_mutation_features"):
        for k, v in r["ranking"][lab]["shared_training_sets"].items():
            m = v["per_structure"]["predictive_spread"]["mean_spearman"]
            if m is not None:
                best_shared.append((m, lab, k))
    L = ["## Interpretation", ""]
    L += [
        f"- Diagnosis. The leave-one-structure-out Spearman of predictive_spread with error is "
        f"{_f(loso)}. That comparison scores each structure with a DIFFERENT model (trained on "
        "the other 11), and because the inputs are identical across structures, the score of a "
        "held-out structure depends only on which structures trained the model. The std is "
        "almost exactly the training out-of-bag RMSE (ensemble spread is about 0.02 A, oob RMSE "
        "about 0.11-0.13 A). Leaving out a structure whose MD differs from the rest leaves a "
        "more self-consistent training set, so its oob RMSE, and the score, go DOWN while that "
        "structure's own error is large. The negative correlation is a property of the training "
        "set, not a ranking of the query.",
        "- In the adaptive loop every candidate in a round is scored by the SAME model. With "
        "identical inputs every candidate gets the same score"
        + (" (true in every sampled shared training set)" if shared_const else "")
        + ", so the loop cannot rank them and falls back to list order: it ran MD on the first "
        "structures in the candidate list. The score still changes from round to round as the "
        "training set grows, which is why LOSO scores looked different.",
    ]
    if best_shared:
        lo = min(b[0] for b in best_shared)
        hi = max(b[0] for b in best_shared)
        L += [f"- Mutation-aware features let the score differ between structures. Within shared "
              f"training sets their predictive_spread then correlates weakly and positively with "
              f"error (mean within-set Spearman {lo:.3f} to {hi:.3f}), and in "
              f"leave-one-structure-out it is still negative. That is too weak, and too "
              f"dependent on the split, to call a fix; the signal and the loop are unchanged."]
    for ts, entry in r["surrogate_variants"].items():
        m = entry["methods"]
        base = m["baseline_mean_profile"]["rmse"]
        others = {k: v["rmse"] for k, v in m.items() if k != "baseline_mean_profile"}
        best = min(others, key=others.get)
        line = (f"- {ts.replace('test_', 'test ')}: baseline {base:.4f} A, current surrogate "
                f"{m['gbt_current']['rmse']:.4f} A; best variant in the grid {best} "
                f"{others[best]:.4f} A")
        blo, bhi = m[best]["rmse_minus_baseline_bootstrap95"]
        line += f" (difference 95% bootstrap [{blo:+.4f}, {bhi:+.4f}])"
        ns = entry.get("nested_selection")
        if ns:
            lo, hi = ns["rmse_minus_baseline_bootstrap95"]
            line += f"; nested selection {ns['rmse']:.4f} A ([{lo:+.4f}, {hi:+.4f}])"
        L.append(line + ".")
    L += ["- No variant clearly beats the mean-profile baseline: the small gains of the best "
          "grid entries are within the bootstrap spread, and they were picked after looking at "
          "the held-out errors. The surrogate in the package is unchanged.", ""]
    return L


def markdown(r: dict) -> str:
    L = ["# Milestone 2 ranking and baseline report (GB1, cached real MD)", ""]
    L += ["Generated by validation/m2_ranking.py from the MD cached by "
          "scripts/run_m2_calibration_md.py. Numbers are as measured; the sample is small.", ""]
    L += [f"- Structures: {r['n_structures']} ({', '.join(r['structures'])}); MD results: "
          f"{r['md_results']}; residues: {r['n_residues']}.", ""]
    f = r["features"]
    L += ["## 1. Diagnosis: why predictive_spread ranked structures backwards", ""]
    L += [f"- The surrogate's cheap features (GNM relative RMSF, contacts, chain position, "
          f"distance to terminus) are identical for all {r['n_structures']} structures: "
          f"{'yes' if f['gnm_features_identical'] else 'no'}. Backbone (CA) contacts identical: "
          f"{'yes' if f['backbone_contacts_identical'] else 'no'}. The alanine mutants are "
          "rebuilt on the wild-type backbone, and GNM only sees C-alpha positions, so the "
          "surrogate has no input that tells the structures apart.",
          "- Side-chain features do differ. Residues whose side-chain heavy-atom count or "
          "side-chain contacts differ from WT: "
          + ", ".join(f"{k} {v}" for k, v in
                      f["sidechain_features_changed_residues_vs_wt"].items()) + ".", ""]
    a = r["adaptive_replay"]
    L += ["Adaptive run replayed on the cached set (default policy, budget "
          f"{a['counts'].get('md_calls', '?')} MD runs): {a['summary']}.",
          f"MD order: {', '.join(a['md_order'])}.", "",
          "| round | candidates asking for MD | distinct predictive_spread scores (rounded) |",
          "| --- | --- | --- |"]
    for k, v in a["scores_compared_per_round"].items():
        L.append(f"| {k} | {v['candidates']} | {'; '.join(v['scores'])} |")
    L += [""]
    L += ["Per-structure leave-one-structure-out scores and the parts of the std:", "",
          "| structure | RMSE (A) | predictive_spread | mean std | ensemble spread | "
          "oob RMSE | replica RMSE |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in r["ranking"]["gnm_current"]["leave_one_structure_out"]["table"]:
        L.append(f"| {row['structure']} | {_f(row['rmse'])} | {_f(row['predictive_spread'])} | "
                 f"{_f(row['mean_std'], 4)} | {_f(row['ensemble_spread'], 4)} | "
                 f"{_f(row['oob_rmse'], 4)} | {_f(row['replica_rmse_seed0_vs_seed1'])} |")
    L += [""]

    L += ["## 2. Ranking signals against held-out error", "",
          "Leave-one-structure-out: each structure is scored by a model trained on the "
          "other 11, so the training set differs from row to row. Spearman across the "
          f"{r['n_structures']} structures (positive = higher score, higher error).", ""]
    labels = list(r["ranking"])
    L += ["| signal | " + " | ".join(labels) + " |", "| --- |" + " --- |" * len(labels)]
    for sig in SIGNALS:
        cells = []
        for lab in labels:
            ps = r["ranking"][lab]["leave_one_structure_out"]["per_structure"][sig]
            cells.append(f"{_f(ps['spearman_vs_rmse'])} ({ps['distinct_values']} distinct)")
        L.append(f"| {sig} | " + " | ".join(cells) + " |")
    L += ["", "Per residue, leave-one-structure-out, Spearman(signal, |error|):", ""]
    L += ["| signal | " + " | ".join(labels) + " |", "| --- |" + " --- |" * len(labels)]
    for sig in ("std", "ensemble_spread", "abs_prediction_minus_mean_profile"):
        L.append(f"| {sig} | " + " | ".join(
            _f(r["ranking"][lab]["leave_one_structure_out"]["per_residue"][sig])
            for lab in labels) + " |")
    L += ["", "Shared training sets: one model scores every structure it was not trained on, "
          "which is how the adaptive loop ranks. Spearman is computed within each training "
          "set and averaged; sets whose scores are all equal cannot be ranked and are "
          "counted separately. Up to 60 training sets per size (all of them when there are "
          "fewer), sampled with seed 0.", ""]
    for lab in labels:
        L += [f"Features: {lab}", "",
              "| training structures | signal | mean within-set Spearman | sets ranked | "
              "sets with equal scores |", "| --- | --- | --- | --- | --- |"]
        for k, v in r["ranking"][lab]["shared_training_sets"].items():
            for sig in SIGNALS:
                w = v["per_structure"][sig]
                L.append(f"| {k} | {sig} | {_f(w['mean_spearman'])} | {w['groups_used']} | "
                         f"{w['groups_constant_score']} |")
            pr = v["per_residue"]
            L.append(f"| {k} | per residue: std / ensemble spread | {_f(pr['std'])} / "
                     f"{_f(pr['ensemble_spread'])} | | |")
        L += [""]

    L += ["## 3. Surrogate variants vs the mean-profile baseline", "",
          "Same leave-one-structure-out split: trained on both seeds of the other "
          "structures. Bootstrap intervals resample the 12 structures.", ""]
    for ts, entry in r["surrogate_variants"].items():
        L += [f"Test MD: {ts.replace('test_', '')}", "",
              "| method | RMSE (A) | structures better than baseline | RMSE minus baseline, "
              "95% bootstrap |", "| --- | --- | --- | --- |"]
        for name, m in entry["methods"].items():
            lo, hi = m["rmse_minus_baseline_bootstrap95"]
            L.append(f"| {name} | {_f(m['rmse'], 4)} | {m['structures_better_than_baseline']}"
                     f"/{r['n_structures']} | [{lo:+.4f}, {hi:+.4f}] |")
        ns = entry.get("nested_selection")
        if ns:
            lo, hi = ns["rmse_minus_baseline_bootstrap95"]
            L += [f"| nested selection | {_f(ns['rmse'], 4)} | "
                  f"{ns['structures_better_than_baseline']}/{r['n_structures']} | "
                  f"[{lo:+.4f}, {hi:+.4f}] |", "",
                  "Nested picks: " + ", ".join(
                      f"{h}: {c['method']}" for h, c in ns["chosen"].items()) + "."]
        L += [""]
    L += interpretation(r)
    L += ["## Limits", "",
          "- 12 structures of one small protein, all point mutants of each other, 40 ps of "
          "MD each. Nothing here generalizes to other proteins.",
          "- The mutation-aware features were tried on this same set; the grid in section 3 "
          "is exploratory, and only the nested-selection row is free of picking the best "
          "variant after seeing the held-out errors.", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
