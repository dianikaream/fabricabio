"""Turns the backend names in a design document into backend objects.

Constructing a backend is cheap (no model is loaded, nothing runs); work only
happens when a node is evaluated. Tests pass their own registry with spy
backends to prove that editing a design never calls one.

The real backends are configured exactly like scripts/run_gb1_stability.py, so
a design with the same settings produces the same cache keys and reuses results
the script already computed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .document import (
    DesignDocument,
    DesignError,
    MDSpec,
    ScaleLevelSpec,
    StabilitySpec,
    StructureSpec,
)


class BackendRegistry:
    def __init__(self, root: str | Path = ".", threads: int | None = None) -> None:
        """root: folder that relative paths in the design (predictions, calibration)
        are resolved against, normally the project root."""
        self.root = Path(root)
        self.threads = threads
        # (level, model name) -> builder(doc, spec, nodes) -> (Feature, input node names).
        # Empty today: no model exists above the protein. A future cell/tissue/organism
        # backend registers itself here (and its name in document.SCALE_MODELS).
        self.scale_builders: dict[tuple[str, str], Any] = {
            ("cell", "cobra"): self._build_cell_cobra,
            ("cell", "logical"): self._build_cell_logical,
            ("organism", "mouse"): self._build_organism_mouse,
            ("organism", "rabbit"): self._build_organism_rabbit,
            ("organism", "cat"): self._build_organism_cat,
            ("organism", "horse"): self._build_organism_horse,
            ("organism", "human"): self._build_organism_human,
        }

    def scale_feature(self, level: str, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any):
        """The Feature computing a scale level, for a level whose model is not "none"."""
        builder = self.scale_builders.get((level, spec.model))
        if builder is None:
            raise DesignError(f"no {level} model named {spec.model!r} is registered")
        return builder(doc, spec, nodes)

    def _path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def structure(self, spec: StructureSpec) -> Any:
        if spec.backend == "fake":
            from ..backends.fake import FakeStructureBackend

            return FakeStructureBackend(seed=spec.seed)
        from ..backends.folder import FolderStructureBackend

        return FolderStructureBackend(self._path(spec.root), label=spec.label)

    def mutant_builder(self, spec: StructureSpec) -> Any:
        if spec.mutant_builder == "fake":
            from ..backends.mutate_fake import FakeMutantBuilder

            return FakeMutantBuilder()
        from ..backends.mutate import PDBFixerMutantBuilder

        return PDBFixerMutantBuilder(threads=self.threads)

    def md(self, spec: MDSpec) -> Any:
        if spec.backend == "fake":
            from ..backends.md_fake import FakeMDBackend

            # Small jitter keeps the demo animation readable (secondary structure survives).
            return FakeMDBackend(noise=0.15, n_snapshots=spec.snapshots)
        if spec.backend == "amoeba":
            from ..backends.md_amoeba import AmoebaBackend

            return AmoebaBackend(
                polarization=spec.polarization, n_snapshots=spec.snapshots, threads=self.threads
            )
        from ..backends.md_openmm import OpenMMBackend

        return OpenMMBackend(n_snapshots=spec.snapshots, threads=self.threads)

    def region_md(self, spec: MDSpec) -> Any:
        """Region-only MD backend for the per-residue adaptive mode (region_executor
        "region-only"): the region plus a buffer shell, capped and restrained."""
        if spec.backend == "fake":
            from ..backends.md_fake import FakeRegionMDBackend

            return FakeRegionMDBackend(noise=0.15)
        if spec.backend != "openmm" or spec.solvent != "implicit":
            raise DesignError("region-only MD needs the openmm backend with implicit solvent")
        from ..backends.md_region_openmm import OpenMMRegionBackend

        return OpenMMRegionBackend(threads=self.threads)

    def stability(self, spec: StabilitySpec) -> Any:
        if spec.estimator == "fake":
            from ..backends.stability_fake import FakeStabilityEstimator

            return FakeStabilityEstimator()
        from ..backends.stability_lra import LRAStabilityEstimator

        return LRAStabilityEstimator(max_frames=spec.frames, threads=self.threads)

    def calibration(self, spec: StabilitySpec) -> Any:
        if not spec.calibration:
            return None
        from ..features.stability import Calibration

        path = self._path(spec.calibration)
        data = json.loads(path.read_text())
        return Calibration(
            data["slope"], data["intercept"], data["model_rmse_kcal"], source=spec.calibration
        )

    def _build_cell_cobra(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        """Build a Cell-scale COBRApy FBA Feature node.

        spec.context may be empty (defaults to "e_coli_core"), a model name/path
        (e.g. "e_coli_core"), or "model:target" where target is a reaction ID or
        gene ID (e.g. "e_coli_core:CS" or "e_coli_core:b0720"). When a target is
        given and stability nodes exist in the design, the first stability node is
        wired as an upstream perturbation so mutations propagate to pathway flux.
        """
        from ..backends.metabolic_cobra import CobraMetabolicBackend
        from ..features.metabolic import EnzymePerturbation, metabolic_feature

        raw = (spec.context or "").strip()
        if ":" in raw:
            model_part, target_part = raw.split(":", 1)
            model_source = model_part.strip() or "e_coli_core"
            target = target_part.strip()
        else:
            model_source = raw or "e_coli_core"
            target = ""

        backend = CobraMetabolicBackend()
        upstream_perts = []
        input_names: list[str] = []
        if target:
            stab_nodes = [
                n for n in nodes.values() if getattr(n, "kind", None) == "stability" and n.feature
            ]
            if stab_nodes:
                sn = stab_nodes[0]
                is_gene = target.startswith("b") and target[1:].isdigit()
                pert = EnzymePerturbation(
                    name=sn.name,
                    reactions=() if is_gene else (target,),
                    gene_id=target if is_gene else None,
                    mode="stability_ddg",
                )
                upstream_perts.append((sn.feature, pert))
                input_names.append(sn.name)

        feat = metabolic_feature(
            "scale/cell",
            model_source,
            backend,
            upstream_perturbations=upstream_perts,
        )
        return feat, input_names

    def _build_cell_logical(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        """Build a Cell-scale APL logical-network Feature node.

        spec.context may be empty (defaults to "PLZF::RARA:2"), or "BG:RA" or
        "BG:RA:TARGET_NODE" (e.g. "PLZF::RARA:2:EZH2"). When TARGET_NODE is given
        and stability nodes exist in the design, the first stability node is wired
        across scales into the logical model via molecular_to_logical_feature.
        """
        from ..backends.logical_colomoto import default_logical_backend
        from ..features.logical import (
            APL_MODEL_RELATIVE_PATH,
            logical_model_feature,
            logical_uncertainty_feature,
            molecular_to_logical_feature,
        )

        raw = (spec.context or "").strip()
        parts = [p.strip() for p in raw.split(":")] if raw else []
        # Handle "PLZF::RARA" double-colon cleanly
        bg = "PLZF::RARA"
        ra_dose = 2
        target_node = ""
        if raw:
            if "::" in raw:
                idx = raw.index("::")
                rest = raw[idx + 2 :]
                sub = rest.split(":")
                bg = raw[: idx + 2] + sub[0]
                if len(sub) >= 2 and sub[1].isdigit():
                    ra_dose = int(sub[1])
                if len(sub) >= 3:
                    target_node = sub[2]
            else:
                if parts[0] in ("WT", "PML::RARA", "PLZF::RARA"):
                    bg = parts[0]
                if len(parts) >= 2 and parts[1].isdigit():
                    ra_dose = int(parts[1])
                if len(parts) >= 3:
                    target_node = parts[2]

        sbml = self._path(str(APL_MODEL_RELATIVE_PATH))
        backend = default_logical_backend(threads=self.threads or 4)
        model_f = logical_model_feature(
            "scale/cell/model", sbml, genetic_background=bg, ra_dose=ra_dose
        )
        input_names: list[str] = []
        if target_node:
            stab_nodes = [
                n for n in nodes.values() if getattr(n, "kind", None) == "stability" and n.feature
            ]
            if stab_nodes:
                sn = stab_nodes[0]
                input_names.append(sn.name)
                feat = molecular_to_logical_feature(
                    "scale/cell",
                    model_f,
                    sn.feature,
                    backend,
                    target_node=target_node,
                    n_draws=12,
                    sample_count=1000,
                )
                return feat, input_names

        feat = logical_uncertainty_feature(
            "scale/cell", model_f, backend, rate_ensemble_size=8, sample_count=1000
        )
        return feat, input_names


    def _build_organism_mouse(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        """Build an Organism-scale parametric Mus musculus (C57BL/6J) Feature node.

        Parses spec.context (e.g. "female, 12mo, high_fat_diet, Lep=hom_lof") and
        wires upstream genome and/or modeled cell nodes if present in the DAG so
        genome or cell edits invalidate organism morphology automatically.
        """
        from ..features.organism import mouse_organism_feature, parse_organism_context

        parsed = parse_organism_context(spec.context)
        input_names: list[str] = []
        genome_feat = None
        cell_feat = None

        genome_node = nodes.get("genome")
        if genome_node is not None and getattr(genome_node, "feature", None) is not None:
            genome_feat = genome_node.feature
            input_names.append(genome_node.name)

        cell_node = nodes.get("scale/cell")
        if cell_node is not None and getattr(cell_node, "feature", None) is not None:
            cell_feat = cell_node.feature
            input_names.append(cell_node.name)

        feat = mouse_organism_feature(
            "scale/organism",
            sex=parsed["sex"],
            age_months=parsed["age_months"],
            environment=parsed["environment"],
            genotype=parsed["genotype"],
            genome_feature=genome_feat,
            cell_feature=cell_feat,
        )
        return feat, input_names

    def _build_organism_rabbit(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        """Build an Organism-scale parametric Oryctolagus cuniculus Feature node.

        Parses spec.context (e.g. "female, 48mo, high_energy_diet, HMGA2=dw_het") and
        wires upstream genome and/or modeled cell nodes if present in the DAG so
        genome or cell edits invalidate organism morphology automatically.
        """
        from ..features.organism_rabbit import (
            parse_rabbit_organism_context,
            rabbit_organism_feature,
        )

        parsed = parse_rabbit_organism_context(spec.context)
        input_names: list[str] = []
        genome_feat = None
        cell_feat = None

        genome_node = nodes.get("genome")
        if genome_node is not None and getattr(genome_node, "feature", None) is not None:
            genome_feat = genome_node.feature
            input_names.append(genome_node.name)

        cell_node = nodes.get("scale/cell")
        if cell_node is not None and getattr(cell_node, "feature", None) is not None:
            cell_feat = cell_node.feature
            input_names.append(cell_node.name)

        feat = rabbit_organism_feature(
            "scale/organism",
            sex=parsed["sex"],
            age_months=parsed["age_months"],
            environment=parsed["environment"],
            genotype=parsed["genotype"],
            genome_feature=genome_feat,
            cell_feature=cell_feat,
        )
        return feat, input_names

    def _build_organism_cat(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        from ..features.organism_cat import cat_organism_feature, parse_cat_organism_context

        parsed = parse_cat_organism_context(spec.context)
        input_names: list[str] = []
        genome_feat = None
        cell_feat = None
        genome_node = nodes.get("genome")
        if genome_node is not None and getattr(genome_node, "feature", None) is not None:
            genome_feat = genome_node.feature
            input_names.append(genome_node.name)
        cell_node = nodes.get("scale/cell")
        if cell_node is not None and getattr(cell_node, "feature", None) is not None:
            cell_feat = cell_node.feature
            input_names.append(cell_node.name)
        feat = cat_organism_feature(
            "scale/organism",
            sex=parsed["sex"],
            age_months=parsed["age_months"],
            environment=parsed["environment"],
            genotype=parsed["genotype"],
            genome_feature=genome_feat,
            cell_feature=cell_feat,
        )
        return feat, input_names

    def _build_organism_horse(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        from ..features.organism_horse import horse_organism_feature, parse_horse_organism_context

        parsed = parse_horse_organism_context(spec.context)
        input_names: list[str] = []
        genome_feat = None
        cell_feat = None
        genome_node = nodes.get("genome")
        if genome_node is not None and getattr(genome_node, "feature", None) is not None:
            genome_feat = genome_node.feature
            input_names.append(genome_node.name)
        cell_node = nodes.get("scale/cell")
        if cell_node is not None and getattr(cell_node, "feature", None) is not None:
            cell_feat = cell_node.feature
            input_names.append(cell_node.name)
        feat = horse_organism_feature(
            "scale/organism",
            sex=parsed["sex"],
            age_months=parsed["age_months"],
            environment=parsed["environment"],
            genotype=parsed["genotype"],
            genome_feature=genome_feat,
            cell_feature=cell_feat,
        )
        return feat, input_names

    def _build_organism_human(
        self, doc: DesignDocument, spec: ScaleLevelSpec, nodes: Any
    ) -> tuple[Any, list[str]]:
        from ..features.organism_human import human_organism_feature, parse_human_organism_context

        parsed = parse_human_organism_context(spec.context)
        input_names: list[str] = []
        genome_feat = None
        cell_feat = None
        genome_node = nodes.get("genome")
        if genome_node is not None and getattr(genome_node, "feature", None) is not None:
            genome_feat = genome_node.feature
            input_names.append(genome_node.name)
        cell_node = nodes.get("scale/cell")
        if cell_node is not None and getattr(cell_node, "feature", None) is not None:
            cell_feat = cell_node.feature
            input_names.append(cell_node.name)
        feat = human_organism_feature(
            "scale/organism",
            sex=parsed["sex"],
            age_months=parsed["age_months"],
            environment=parsed["environment"],
            genotype=parsed["genotype"],
            genome_feature=genome_feat,
            cell_feature=cell_feat,
        )
        return feat, input_names
