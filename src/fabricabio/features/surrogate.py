"""Fast surrogate: gradient-boosted trees on cheap per-residue features.

Milestone 2's "start simple" surrogate. It learns the MD flexibility profile
(per-residue RMSF, angstroms) from features that cost milliseconds to compute,
so the controller can skip MD where the surrogate is confident and spend it
where it is not:

    features (from a gnm node):  GNM relative RMSF (scaled to mean 1),
                                 contacts per residue, position along the chain,
                                 distance to the nearest terminus (capped)
    target (from an md node):    rmsf_angstrom

Model: plain least-squares gradient boosting with shallow regression trees,
written in numpy (no new dependency). Uncertainty comes from a bootstrap
ensemble of boosted models:

    std = sqrt(ensemble variance + out-of-bag RMSE^2)

and any residue whose features fall outside the range seen in training is
marked out_of_domain and given std >= the spread of the training MD, because
trees cannot extrapolate and would otherwise look falsely confident there.

Unlike the multifidelity node (one reference structure), this node trains on
any number of (gnm, md) pairs, so it improves as MD results accumulate, which
is what the active-learning loop will feed it.

Honest limits: untrained on real data so far. The tests use synthetic
profiles, so nothing here says how well it predicts real MD, let alone
experiment, and the flagging threshold is a placeholder. No compute savings
are claimed until it is validated against held-out MD.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..engine import Feature, Result
from ..fidelity.signals import SIGNALS_META_KEY, predictive_spread_signal, signals_to_meta
from .gnm import GNMData
from .md import MDData
from .md_region import RegionMDData

FEATURE_NAMES = ("gnm_rel_rmsf", "contacts", "position", "terminal_distance")
TERMINAL_CAP = 10  # residues; beyond this a residue counts as "interior"
# Relative slack on the training range before a feature counts as out of domain.
DOMAIN_TOLERANCE = 0.05


def cheap_features(gnm: GNMData) -> np.ndarray:
    """(n_residues, 4) feature matrix, in FEATURE_NAMES order. Scale-free where possible."""
    if not isinstance(gnm, GNMData):
        raise TypeError("surrogate features come from gnm nodes")
    n = gnm.n_residues
    rel = np.array(gnm.relative_rmsf(), dtype=float)
    rel = rel / rel.mean() if rel.mean() > 0 else rel
    index = np.arange(n, dtype=float)
    position = index / (n - 1) if n > 1 else np.zeros(n)
    terminal = np.minimum(np.minimum(index, n - 1 - index), TERMINAL_CAP)
    return np.column_stack([rel, np.array(gnm.contacts, dtype=float), position, terminal])


# -- gradient boosting ----------------------------------------------------------------------


class RegressionTree:
    """A depth-limited least-squares regression tree (exact split search)."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 3) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, x: np.ndarray, y: np.ndarray) -> RegressionTree:
        self.feature: list[int] = []
        self.threshold: list[float] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.value: list[float] = []
        self._grow(x, y, np.arange(len(y)), 0)
        self._arrays = (
            np.array(self.feature), np.array(self.threshold), np.array(self.left),
            np.array(self.right), np.array(self.value),
        )
        return self

    def _new(self, value: float) -> int:
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(value)
        return len(self.value) - 1

    def _grow(self, x: np.ndarray, y: np.ndarray, idx: np.ndarray, depth: int) -> int:
        node = self._new(float(y[idx].mean()))
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        split = self._best_split(x, y, idx)
        if split is None:
            return node
        j, t = split
        mask = x[idx, j] <= t
        self.feature[node], self.threshold[node] = j, t
        self.left[node] = self._grow(x, y, idx[mask], depth + 1)
        self.right[node] = self._grow(x, y, idx[~mask], depth + 1)
        return node

    def _best_split(
        self, x: np.ndarray, y: np.ndarray, idx: np.ndarray
    ) -> tuple[int, float] | None:
        n, leaf = len(idx), self.min_samples_leaf
        total = float(y[idx].sum())
        base = total**2 / n
        best_gain, best = 1e-12, None
        for j in range(x.shape[1]):
            order = np.argsort(x[idx, j], kind="stable")
            xs, ys = x[idx, j][order], y[idx][order]
            left_sum = np.cumsum(ys)[:-1]
            k = np.arange(1, n)
            valid = (k >= leaf) & (n - k >= leaf) & (xs[:-1] < xs[1:])
            if not valid.any():
                continue
            gain = left_sum**2 / k + (total - left_sum) ** 2 / (n - k) - base
            gain = np.where(valid, gain, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain, best = float(gain[i]), (j, float((xs[i] + xs[i + 1]) / 2))
        return best

    def predict(self, x: np.ndarray) -> np.ndarray:
        feature, threshold, left, right, value = self._arrays
        node = np.zeros(len(x), dtype=int)
        for _ in range(self.max_depth + 1):
            f = feature[node]
            inner = f >= 0
            if not inner.any():
                break
            go_left = x[np.arange(len(x)), np.where(inner, f, 0)] <= threshold[node]
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        return value[node]


class GradientBoostedTrees:
    """Least-squares gradient boosting with row subsampling."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 3,
        subsample: float = 0.8,
        seed: int = 0,
    ) -> None:
        if n_estimators < 1 or not 0 < learning_rate <= 1 or max_depth < 1:
            raise ValueError("need n_estimators >= 1, 0 < learning_rate <= 1, max_depth >= 1")
        if not 0 < subsample <= 1 or min_samples_leaf < 1:
            raise ValueError("need 0 < subsample <= 1 and min_samples_leaf >= 1")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> GradientBoostedTrees:
        rng = np.random.default_rng(self.seed)
        self.init = float(y.mean())
        current = np.full(len(y), self.init)
        self.trees: list[RegressionTree] = []
        m = max(2 * self.min_samples_leaf, int(round(self.subsample * len(y))))
        for _ in range(self.n_estimators):
            rows = rng.choice(len(y), size=min(m, len(y)), replace=False)
            tree = RegressionTree(self.max_depth, self.min_samples_leaf)
            tree.fit(x[rows], (y - current)[rows])
            current = current + self.learning_rate * tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.full(len(x), self.init)
        for tree in self.trees:
            out = out + self.learning_rate * tree.predict(x)
        return out


class SurrogateModel:
    """Bootstrap ensemble of boosted models: mean, std and an applicability-domain check."""

    def __init__(self, n_members: int = 8, seed: int = 0, **boosting: Any) -> None:
        if n_members < 2:
            raise ValueError("the ensemble needs at least 2 members for a spread")
        self.n_members = n_members
        self.seed = seed
        self.boosting = boosting
        GradientBoostedTrees(**boosting)  # validate settings early

    def fit(self, x: np.ndarray, y: np.ndarray) -> SurrogateModel:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or len(x) != len(y) or len(y) < 10:
            raise ValueError("need at least 10 matching training rows")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("training data must be finite")
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.members: list[GradientBoostedTrees] = []
        oob_sum, oob_count = np.zeros(n), np.zeros(n)
        for i in range(self.n_members):
            rows = rng.integers(0, n, size=n)
            member = GradientBoostedTrees(seed=self.seed * 1000 + i, **self.boosting).fit(
                x[rows], y[rows]
            )
            self.members.append(member)
            out = np.ones(n, dtype=bool)
            out[rows] = False
            if out.any():
                oob_sum[out] += member.predict(x[out])
                oob_count[out] += 1
        seen = oob_count > 0
        self.oob_rmse = (
            float(np.sqrt(np.mean((oob_sum[seen] / oob_count[seen] - y[seen]) ** 2)))
            if seen.any() else float(np.std(y))
        )
        self.spread = float(np.std(y))
        self.n_train = n
        low, high = x.min(axis=0), x.max(axis=0)
        slack = DOMAIN_TOLERANCE * np.where(high > low, high - low, np.abs(high) + 1.0)
        self._low, self._high = low - slack, high + slack
        return self

    def out_of_domain(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return ((x < self._low) | (x > self._high)).any(axis=1)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predicted values, their standard deviations, and the out-of-domain mask."""
        x = np.asarray(x, dtype=float)
        each = np.array([m.predict(x) for m in self.members])
        mean = each.mean(axis=0)
        std = np.sqrt(each.var(axis=0, ddof=1) + self.oob_rmse**2)
        ood = self.out_of_domain(x)
        std = np.where(ood, np.maximum(std, self.spread), std)
        return mean, std, ood


# -- the node -------------------------------------------------------------------------------


@dataclass(frozen=True)
class SurrogateData:
    """The value carried by a "surrogate" node."""

    n_residues: int
    predicted: tuple[float, ...]  # predicted MD RMSF per residue, angstroms
    std: tuple[float, ...]  # one-standard-deviation uncertainty of each
    needs_refinement: tuple[bool, ...]  # True: run MD here
    out_of_domain: tuple[bool, ...]  # features outside the training range
    threshold: float
    n_flagged: int
    n_train: int  # training residues (rows)
    n_train_structures: int
    oob_rmse: float  # out-of-bag error on the training data, angstroms
    feature_names: tuple[str, ...]
    model: str


def surrogate_feature(
    name: str,
    training: Sequence[tuple[Feature, Feature]],
    target: Feature,
    threshold_fraction: float = 0.5,
    n_members: int = 8,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    seed: int = 0,
) -> Feature:
    """Predict the MD RMSF profile of target (a gnm node) from cheap features.

    training: (gnm node, md node) pairs of structures where MD has been run; the
    two nodes of a pair must describe the same structure (same residue count). The
    second node may also be an md_region node (features/md_region.py): then only the
    region's residues are training rows (the per-residue adaptive mode).
    A residue is flagged for MD when its std exceeds threshold_fraction times
    the spread of the training RMSF (a placeholder threshold, like the
    multifidelity node's), or when it is out of the training domain.
    """
    pairs = list(training)
    if not pairs:
        raise ValueError("need at least one (gnm, md) training pair")
    if threshold_fraction <= 0:
        raise ValueError("threshold_fraction must be positive")
    SurrogateModel(  # validate the model settings now, not on Run
        n_members=n_members, n_estimators=n_estimators, learning_rate=learning_rate,
        max_depth=max_depth,
    )
    inputs = [f for pair in pairs for f in pair] + [target]

    def compute(params: dict[str, Any], upstream: list[Result]) -> Result:
        *train_results, target_result = upstream
        xs, ys = [], []
        for low, high in zip(train_results[0::2], train_results[1::2], strict=True):
            features = cheap_features(low.value)
            if isinstance(high.value, RegionMDData):
                # partial label: only the residues of the region got MD
                if high.value.n_residues != len(features):
                    raise ValueError(
                        "a training pair's gnm and md_region nodes differ in residue count")
                features = features[list(high.value.residues)]
            elif not isinstance(high.value, MDData):
                raise TypeError(
                    "the second node of each training pair must be an md or md_region node")
            rmsf = np.array(high.value.rmsf_angstrom, dtype=float)
            if len(features) != len(rmsf):
                raise ValueError("a training pair's gnm and md nodes differ in residue count")
            xs.append(features)
            ys.append(rmsf)
        model = SurrogateModel(
            n_members=params["n_members"],
            seed=params["seed"],
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
        ).fit(np.vstack(xs), np.concatenate(ys))

        mean, std, ood = model.predict(cheap_features(target_result.value))
        threshold = params["threshold_fraction"] * model.spread
        flags = (std > threshold) | ood
        data = SurrogateData(
            n_residues=len(mean),
            predicted=tuple(float(v) for v in mean),
            std=tuple(float(v) for v in std),
            needs_refinement=tuple(bool(v) for v in flags),
            out_of_domain=tuple(bool(v) for v in ood),
            threshold=float(threshold),
            n_flagged=int(flags.sum()),
            n_train=model.n_train,
            n_train_structures=len(xs),
            oob_rmse=model.oob_rmse,
            feature_names=FEATURE_NAMES,
            model="gradient-boosted-trees-ensemble",
        )
        relative_spread = float(np.mean(std) / model.spread) if model.spread > 0 else 1.0
        uncertainty = max(
            target_result.uncertainty,
            *(r.uncertainty for r in train_results),
            min(1.0, relative_spread),
        )
        return Result(
            value=data,
            uncertainty=uncertainty,
            fidelity="surrogate",
            meta={
                "model": data.model,
                "n_train": data.n_train,
                "n_train_structures": data.n_train_structures,
                "oob_rmse": data.oob_rmse,
                "n_flagged": data.n_flagged,
                "n_out_of_domain": int(ood.sum()),
                "threshold": data.threshold,
                "reference_spread": model.spread,
                "validated": False,
                SIGNALS_META_KEY: signals_to_meta(
                    [predictive_spread_signal(data.std, model.spread, data.threshold, name)]
                ),
            },
        )

    return Feature(
        name,
        "surrogate",
        compute,
        params={
            "threshold_fraction": float(threshold_fraction),
            "n_members": int(n_members),
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "max_depth": int(max_depth),
            "seed": int(seed),
            "n_pairs": len(pairs),
        },
        inputs=inputs,
    )
