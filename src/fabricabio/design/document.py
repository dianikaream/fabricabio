"""The design document: what to build and which analyses to run, as plain data.

A design is saved as JSON (schema "fabricabio.design/1"):

    {
      "schema": "fabricabio.design/1",
      "name": "GB1 T25A",
      "description": "...",
      "target": {"name": "gb1", "molecule": "protein", "sequence": "MTYK..."},
      "structure": {"backend": "folder", "root": "predictions", "label": "boltz-colab",
                    "mutant_builder": "pdbfixer"},
      "variants": [{"name": "T25A", "mutations": ["T25A"]}],
      "md": {"enabled": true, "backend": "openmm", "solvent": "implicit", ...},
      "stability": {"enabled": true, "estimator": "lra", "frames": 4, "calibration": null}
    }

Validation here is purely textual (sequence alphabet, mutation syntax, the
wild-type residue matching the target, settings ranges). It never runs a
backend, so it is safe to call on every keystroke.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..backends.md_base import MDSettings
from ..features.genome import GenomeData, MultiGenomeData, as_multi_genome
from ..features.sequence import ALPHABETS, normalize_sequence, parse_mutation

SCHEMA = "fabricabio.design/1"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$")

STRUCTURE_BACKENDS = ("folder", "fake")
MUTANT_BUILDERS = ("pdbfixer", "fake")
MD_BACKENDS = ("openmm", "amoeba", "fake")
AMOEBA_POLARIZATION = ("mutual", "extrapolated", "direct")
STABILITY_ESTIMATORS = ("lra", "fake")

# Scale levels above the protein. No model exists for any of them yet, so "none" is the
# only choice. To plug one in later: add its name here, then register a builder for
# (level, name) in BackendRegistry.scale_builders (see registry.scale_feature).
SCALE_LEVELS = ("cell", "tissue", "organism")
SCALE_MODELS: dict[str, tuple[str, ...]] = {
    "cell": ("none", "cobra", "logical"),
    "tissue": ("none",),
    "organism": ("none", "mouse", "rabbit", "cat", "horse", "human"),
}
_MAX_TEXT, _MAX_NOTES = 200, 2000


class DesignError(ValueError):
    """The design document is invalid. The message says what to fix."""


def _check_name(kind: str, name: str) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise DesignError(
            f"{kind} name {name!r} must be 1-64 characters: letters, digits, _ . + - "
            "(starting with a letter or digit)"
        )
    return name


@dataclass(frozen=True)
class Target:
    name: str
    sequence: str
    molecule: str = "protein"

    def validated(self) -> Target:
        _check_name("target", self.name)
        try:
            return replace(self, sequence=normalize_sequence(self.sequence, self.molecule))
        except ValueError as error:
            raise DesignError(f"target sequence: {error}") from None


@dataclass(frozen=True)
class StructureSpec:
    backend: str = "folder"  # "folder" (stored Boltz predictions) or "fake" (placeholder helix)
    root: str = "predictions"  # folder backend: where the <key>/ prediction folders live
    label: str = "boltz-colab"  # folder backend: part of the cache key
    seed: int = 0  # fake backend
    mutant_builder: str = "pdbfixer"  # "pdbfixer" (template rebuild) or "fake" (rename only)

    def validated(self) -> StructureSpec:
        if self.backend not in STRUCTURE_BACKENDS:
            raise DesignError(f"structure backend must be one of {STRUCTURE_BACKENDS}")
        if self.mutant_builder not in MUTANT_BUILDERS:
            raise DesignError(f"mutant builder must be one of {MUTANT_BUILDERS}")
        return self


@dataclass(frozen=True)
class Variant:
    name: str
    mutations: tuple[str, ...]

    def validated(self, target: Target) -> Variant:
        _check_name("variant", self.name)
        if not self.mutations:
            raise DesignError(f"variant {self.name}: add at least one mutation (e.g. T25A)")
        parsed = []
        seen: set[int] = set()
        for text in self.mutations:
            try:
                wild, position, new = parse_mutation(text)
            except ValueError as error:
                raise DesignError(f"variant {self.name}: {error}") from None
            if position > len(target.sequence):
                raise DesignError(
                    f"variant {self.name}: {text} is beyond the target length "
                    f"{len(target.sequence)}"
                )
            actual = target.sequence[position - 1]
            if actual != wild:
                raise DesignError(
                    f"variant {self.name}: {text} expects {wild} at {position}, "
                    f"but the target has {actual} (did you mean {actual}{position}{new}?)"
                )
            if new not in ALPHABETS[target.molecule]:
                raise DesignError(
                    f"variant {self.name}: {new} is not a valid {target.molecule} residue"
                )
            if position in seen:
                raise DesignError(f"variant {self.name}: position {position} is mutated twice")
            seen.add(position)
            parsed.append((wild, position, new))
        parsed.sort(key=lambda t: t[1])
        return replace(self, mutations=tuple(f"{w}{p}{n}" for w, p, n in parsed))

    @property
    def positions(self) -> list[int]:
        return [parse_mutation(m)[1] for m in self.mutations]


@dataclass(frozen=True)
class MDSpec:
    enabled: bool = True
    # "openmm" (amber14), "amoeba" (polarizable AMOEBA 2018, very slow on CPU) or
    # "fake" (jitter, no physics)
    backend: str = "openmm"
    # "implicit" (GBn2; Generalized Kirkwood for amoeba) or "explicit" (TIP3P)
    solvent: str = "implicit"
    equilibration_ps: float = 2.0
    production_ps: float = 8.0
    report_interval_ps: float = 2.0
    timestep_fs: float = 2.0
    temperature_k: float = 300.0
    seed: int = 0
    snapshots: int = 4  # all-atom frames kept (animation + stability rescoring)
    polarization: str = "mutual"  # amoeba only: "mutual", "extrapolated" or "direct"

    def settings(self) -> MDSettings:
        kw = dict(
            equilibration_ps=float(self.equilibration_ps),
            production_ps=float(self.production_ps),
            report_interval_ps=float(self.report_interval_ps),
            timestep_fs=float(self.timestep_fs),
            temperature_k=float(self.temperature_k),
            seed=int(self.seed),
        )
        if self.backend == "amoeba":
            return MDSettings.amoeba_defaults(**kw)
        if self.solvent == "implicit":
            return MDSettings.implicit_defaults(**kw)
        return MDSettings(**kw)

    def validated(self) -> MDSpec:
        if self.backend not in MD_BACKENDS:
            raise DesignError(f"md backend must be one of {MD_BACKENDS}")
        if self.solvent not in ("implicit", "explicit"):
            raise DesignError("md solvent must be 'implicit' or 'explicit'")
        if not 0 <= int(self.snapshots) <= 200:
            raise DesignError("md snapshots must be between 0 and 200")
        if self.polarization not in AMOEBA_POLARIZATION:
            raise DesignError(f"md polarization must be one of {AMOEBA_POLARIZATION}")
        if self.backend == "amoeba":
            if self.solvent != "implicit":
                raise DesignError(
                    "the amoeba backend supports implicit (Generalized Kirkwood) solvent only"
                )
            if float(self.timestep_fs) > 1.0:
                raise DesignError("the amoeba backend runs without constraints: timestep_fs <= 1")
        try:
            self.settings().validate()
        except ValueError as error:
            raise DesignError(f"md settings: {error}") from None
        return self


@dataclass(frozen=True)
class StabilitySpec:
    enabled: bool = True
    estimator: str = "lra"  # "lra" (GBn2 rescoring) or "fake"
    frames: int = 4  # snapshots per side used for rescoring
    calibration: str | None = None  # JSON from scripts/validate_gb1_stability.py

    def validated(self) -> StabilitySpec:
        if self.estimator not in STABILITY_ESTIMATORS:
            raise DesignError(f"stability estimator must be one of {STABILITY_ESTIMATORS}")
        if int(self.frames) < 2:
            raise DesignError("stability frames must be at least 2")
        return self


@dataclass(frozen=True)
class ScaleLevelSpec:
    """Context for one scale level above the protein.

    context: what the design is about at this level (for the cell level a cell
        type such as "HEK293"; for tissue a tissue; for the organism a species).
        Free text the user types; nothing is looked up or assumed from it.
    model: which model computes this level. "none" = not modeled yet (the only
        option today); the level is then only a labelled, editable note.
    notes: anything else worth recording with the design.
    """

    context: str = ""
    model: str = "none"
    notes: str = ""

    def validated(self, level: str) -> ScaleLevelSpec:
        if not isinstance(self.context, str) or len(self.context) > _MAX_TEXT:
            raise DesignError(f"{level} context must be text of at most {_MAX_TEXT} characters")
        if not isinstance(self.notes, str) or len(self.notes) > _MAX_NOTES:
            raise DesignError(f"{level} notes must be text of at most {_MAX_NOTES} characters")
        if self.model not in SCALE_MODELS[level]:
            raise DesignError(f"{level} model must be one of {SCALE_MODELS[level]}")
        return replace(self, context=self.context.strip())


@dataclass(frozen=True)
class ScalesSpec:
    cell: ScaleLevelSpec = field(default_factory=ScaleLevelSpec)
    tissue: ScaleLevelSpec = field(default_factory=ScaleLevelSpec)
    organism: ScaleLevelSpec = field(default_factory=ScaleLevelSpec)

    def validated(self) -> ScalesSpec:
        return ScalesSpec(**{lv: getattr(self, lv).validated(lv) for lv in SCALE_LEVELS})

    def level(self, name: str) -> ScaleLevelSpec:
        if name not in SCALE_LEVELS:
            raise DesignError(f"scale level must be one of {SCALE_LEVELS}, got {name!r}")
        return getattr(self, name)

    @classmethod
    def from_dict(cls, data: Any) -> ScalesSpec:
        if not isinstance(data, dict):
            raise DesignError("scales must be a JSON object")
        unknown = set(data) - set(SCALE_LEVELS)
        if unknown:
            raise DesignError(f"unknown scale levels: {', '.join(sorted(unknown))}")
        try:
            return cls(**{lv: ScaleLevelSpec(**data.get(lv, {})) for lv in SCALE_LEVELS})
        except TypeError as error:
            raise DesignError(f"malformed scales: {error}") from None


REFINE_METHODS = ("region_md", "full_md")


@dataclass(frozen=True)
class RefinementSpec:
    """A click-to-refine study: a higher-fidelity MD study of residues start..end
    (1-based, inclusive, in the target's numbering) of one structure.

    group: the target name (wild type) or a variant name.
    method: "region_md" (region-only MD: the region plus a buffer shell) or
        "full_md" (the structure's full MD run, read out for the region).
    """

    group: str
    start: int
    end: int
    method: str = "region_md"

    @property
    def name(self) -> str:
        return f"{self.group}/refine/{self.start}-{self.end}/{self.method}"

    def validated(self, doc: DesignDocument) -> RefinementSpec:
        groups = [doc.target.name, *(v.name for v in doc.variants)]
        if self.group not in groups:
            raise DesignError(f"refinement: no structure named {self.group!r} in this design")
        if self.method not in REFINE_METHODS:
            raise DesignError(f"refinement method must be one of {REFINE_METHODS}")
        for label, value in (("start", self.start), ("end", self.end)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise DesignError(f"refinement {label} must be a whole residue number")
        if self.start < 1 or self.end < self.start or self.end > len(doc.target.sequence):
            raise DesignError(
                f"refinement residues must satisfy 1 <= start <= end <= "
                f"{len(doc.target.sequence)} (got {self.start}-{self.end})"
            )
        if doc.target.molecule != "protein":
            raise DesignError("refinements currently support proteins only")
        if not doc.md.enabled:
            raise DesignError("refinements need MD: enable md")
        return self


@dataclass(frozen=True)
class DesignDocument:
    name: str
    target: Target
    structure: StructureSpec = field(default_factory=StructureSpec)
    variants: tuple[Variant, ...] = ()
    md: MDSpec = field(default_factory=MDSpec)
    stability: StabilitySpec = field(default_factory=StabilitySpec)
    description: str = ""
    # Optional in files: designs written before the Scale tab load with the defaults.
    scales: ScalesSpec = field(default_factory=ScalesSpec)
    # Optional in files: click-to-refine studies spawned from the workspace.
    refinements: tuple[RefinementSpec, ...] = ()
    # Optional in files: single- or multi-chromosome genome attached to the design.
    genome: MultiGenomeData | None = None

    # -- validation ------------------------------------------------------------

    def validated(self) -> DesignDocument:
        """A normalized copy (canonical sequence and mutation order), or DesignError."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise DesignError("design name is empty")
        target = self.target.validated()
        variants = tuple(v.validated(target) for v in self.variants)
        names = [v.name for v in variants]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise DesignError(f"duplicate variant names: {', '.join(duplicates)}")
        if target.name in names:
            raise DesignError(f"variant name {target.name!r} clashes with the target name")
        structure = self.structure.validated()
        md = self.md.validated()
        stability = self.stability.validated()
        scales = self.scales.validated()
        refinements = tuple(
            r.validated(replace(self, target=target, variants=variants, md=md))
            for r in self.refinements
        )
        names = [r.name for r in refinements]
        if len(set(names)) != len(names):
            raise DesignError("duplicate refinement studies")
        if target.molecule != "protein" and (variants or md.enabled):
            raise DesignError("structure, MD and stability currently support proteins only")
        if stability.enabled and not md.enabled:
            raise DesignError("stability needs MD: enable md or disable stability")
        if stability.enabled and md.snapshots < 2:
            raise DesignError("stability needs at least 2 MD snapshots (md.snapshots)")
        genome = self.genome
        if genome is not None:
            try:
                mg = as_multi_genome(genome) if isinstance(genome, GenomeData) else genome
                genome = MultiGenomeData.from_params(mg.to_params())
            except (ValueError, TypeError, KeyError) as error:
                raise DesignError(f"genome: {error}") from None
        return replace(
            self,
            name=self.name.strip(),
            target=target,
            structure=structure,
            variants=variants,
            md=md,
            stability=stability,
            scales=scales,
            refinements=refinements,
            genome=genome,
        )

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise DesignError(f"no variant named {name!r}")

    # -- (de)serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "description": self.description,
            "target": asdict(self.target),
            "structure": asdict(self.structure),
            "variants": [{"name": v.name, "mutations": list(v.mutations)} for v in self.variants],
            "md": asdict(self.md),
            "stability": asdict(self.stability),
            "scales": asdict(self.scales),
            **({"refinements": [asdict(r) for r in self.refinements]} if self.refinements else {}),
            **({"genome": self.genome.to_params()} if self.genome is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignDocument:
        if not isinstance(data, dict):
            raise DesignError("a design must be a JSON object")
        schema = data.get("schema", SCHEMA)
        if schema != SCHEMA:
            raise DesignError(f"unsupported design schema {schema!r} (expected {SCHEMA})")
        try:
            doc = cls(
                name=data["name"],
                description=data.get("description", ""),
                target=Target(**data["target"]),
                structure=StructureSpec(**data.get("structure", {})),
                variants=tuple(
                    Variant(name=v["name"], mutations=tuple(v.get("mutations", ())))
                    for v in data.get("variants", [])
                ),
                md=MDSpec(**data.get("md", {})),
                stability=StabilitySpec(**data.get("stability", {})),
                scales=ScalesSpec.from_dict(data.get("scales", {})),
                refinements=tuple(RefinementSpec(**r) for r in data.get("refinements", [])),
                genome=(
                    MultiGenomeData.from_params(data["genome"])
                    if data.get("genome") is not None
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise DesignError(f"malformed design: {error}") from None
        return doc.validated()

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> DesignDocument:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise DesignError(f"design file is not valid JSON: {error}") from None
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> DesignDocument:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
