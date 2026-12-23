"""JSON API helpers for the Organism-scale Parametric 3D UI panel (Mouse & Rabbit)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..engine.control import RunControl
from ..features.genome import GenomeData, MultiGenomeData
from ..features.organism import (
    DEFAULT_AGE_MONTHS,
    DEFAULT_MC_SAMPLES,
    DEFAULT_SEED,
    ENVIRONMENTS,
    LIFE_STAGE_PRESETS,
    MAX_AGE_MONTHS,
    MIN_AGE_MONTHS,
    MOUSE_LOCI,
    SCOPE_CAVEAT,
    SEXES,
    SPECIES,
    STRAIN,
    build_organism_signals,
    compute_mouse_morphology,
)
from ..features.organism_anatomy import build_organism_anatomy
from ..features.organism_cat import (
    CAT_DEFAULT_AGE_MONTHS,
    CAT_DEFAULT_MC_SAMPLES,
    CAT_DEFAULT_SEED,
    CAT_ENVIRONMENTS,
    CAT_LIFE_STAGE_PRESETS,
    CAT_LOCI,
    CAT_MAX_AGE_MONTHS,
    CAT_MIN_AGE_MONTHS,
    CAT_SCOPE_CAVEAT,
    CAT_SEXES,
    CAT_SPECIES,
    CAT_STRAIN,
    build_cat_organism_signals,
    compute_cat_morphology,
)
from ..features.organism_horse import (
    HORSE_DEFAULT_AGE_MONTHS,
    HORSE_DEFAULT_MC_SAMPLES,
    HORSE_DEFAULT_SEED,
    HORSE_ENVIRONMENTS,
    HORSE_LIFE_STAGE_PRESETS,
    HORSE_LOCI,
    HORSE_MAX_AGE_MONTHS,
    HORSE_MIN_AGE_MONTHS,
    HORSE_SCOPE_CAVEAT,
    HORSE_SEXES,
    HORSE_SPECIES,
    HORSE_STRAIN,
    build_horse_organism_signals,
    compute_horse_morphology,
)
from ..features.organism_human import (
    HUMAN_DEFAULT_AGE_MONTHS,
    HUMAN_DEFAULT_MC_SAMPLES,
    HUMAN_DEFAULT_SEED,
    HUMAN_ENVIRONMENTS,
    HUMAN_LIFE_STAGE_PRESETS,
    HUMAN_LOCI,
    HUMAN_MAX_AGE_MONTHS,
    HUMAN_MIN_AGE_MONTHS,
    HUMAN_SCOPE_CAVEAT,
    HUMAN_SEXES,
    HUMAN_SPECIES,
    HUMAN_STRAIN,
    build_human_organism_signals,
    compute_human_morphology,
)
from ..features.organism_lifespan import (
    build_lifespan_frame_anatomy,
    export_lifespan_frame_obj,
    list_lifespan_simulations,
    load_lifespan_simulation,
    save_lifespan_simulation,
    simulate_organism_lifespan,
)
from ..features.organism_mesh import build_organism_mesh
from ..features.organism_physiology import (
    build_physiology_signals,
    compute_organism_physiology,
)
from ..features.organism_rabbit import (
    RABBIT_DEFAULT_AGE_MONTHS,
    RABBIT_DEFAULT_MC_SAMPLES,
    RABBIT_DEFAULT_SEED,
    RABBIT_ENVIRONMENTS,
    RABBIT_LIFE_STAGE_PRESETS,
    RABBIT_LOCI,
    RABBIT_MAX_AGE_MONTHS,
    RABBIT_MIN_AGE_MONTHS,
    RABBIT_SCOPE_CAVEAT,
    RABBIT_SEXES,
    RABBIT_SPECIES,
    RABBIT_STRAIN,
    build_rabbit_organism_signals,
    compute_rabbit_morphology,
)

SUPPORTED_SPECIES = ("mouse", "rabbit", "cat", "horse", "human")


def organism_meta(species: str = "mouse") -> dict[str, Any]:
    """Return static metadata for the Organism Scale-tab UI panel (mouse or rabbit)."""
    sp = str(species or "mouse").strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {species!r}; choose from {SUPPORTED_SPECIES}")

    available = [
        {"id": "mouse", "label": "Mouse (Mus musculus, C57BL/6J)"},
        {"id": "rabbit", "label": "Rabbit (Oryctolagus cuniculus, NZW / European)"},
        {"id": "cat", "label": "Cat (Felis catus, Domestic Shorthair)"},
        {"id": "horse", "label": "Horse (Equus caballus, Thoroughbred / Warmblood)"},
        {"id": "human", "label": "Human (Homo sapiens, Anatomical Reference)"},
    ]

    if sp in ("cat", "horse", "human"):
        cfg_map = {
            "cat": (
                CAT_SPECIES, CAT_STRAIN, CAT_SEXES, "male", "indoor_maintenance",
                CAT_MIN_AGE_MONTHS, CAT_MAX_AGE_MONTHS, CAT_DEFAULT_AGE_MONTHS,
                CAT_LIFE_STAGE_PRESETS, CAT_ENVIRONMENTS, CAT_LOCI, CAT_SCOPE_CAVEAT,
            ),
            "horse": (
                HORSE_SPECIES, HORSE_STRAIN, HORSE_SEXES, "male", "pasture_forage",
                HORSE_MIN_AGE_MONTHS, HORSE_MAX_AGE_MONTHS, HORSE_DEFAULT_AGE_MONTHS,
                HORSE_LIFE_STAGE_PRESETS, HORSE_ENVIRONMENTS, HORSE_LOCI, HORSE_SCOPE_CAVEAT,
            ),
            "human": (
                HUMAN_SPECIES, HUMAN_STRAIN, HUMAN_SEXES, "male", "balanced_active",
                HUMAN_MIN_AGE_MONTHS, HUMAN_MAX_AGE_MONTHS, HUMAN_DEFAULT_AGE_MONTHS,
                HUMAN_LIFE_STAGE_PRESETS, HUMAN_ENVIRONMENTS, HUMAN_LOCI, HUMAN_SCOPE_CAVEAT,
            ),
        }
        (
            sp_name, strain, sexes, def_sex, def_env,
            min_a, max_a, def_a, stages, envs, loci, caveat,
        ) = cfg_map[sp]
        return {
            "species_id": sp,
            "available_species": available,
            "species": sp_name,
            "strain": strain,
            "sexes": list(sexes),
            "default_sex": def_sex,
            "default_environment": def_env,
            "age_range": {"min": min_a, "max": max_a, "default": def_a, "units": "months"},
            "life_stages": list(stages),
            "environments": [
                {"id": env_id, "label": cfg["label"], "description": cfg["description"]}
                for env_id, cfg in envs.items()
            ],
            "loci": [
                {
                    "symbol": spec.symbol,
                    "name": spec.name,
                    "alleles": list(spec.alleles),
                    "default": spec.default_allele,
                    "phenotype": spec.phenotype_summary,
                    "citation": spec.citation,
                    "category": spec.category,
                    "notes": spec.notes,
                }
                for spec in loci.values()
            ],
            "scope_caveat": caveat,
        }

    if sp == "rabbit":
        return {
            "species_id": "rabbit",
            "available_species": available,
            "species": RABBIT_SPECIES,
            "strain": RABBIT_STRAIN,
            "sexes": list(RABBIT_SEXES),
            "default_sex": "female",
            "default_environment": "standard_pellet_hay",
            "age_range": {
                "min": RABBIT_MIN_AGE_MONTHS,
                "max": RABBIT_MAX_AGE_MONTHS,
                "default": RABBIT_DEFAULT_AGE_MONTHS,
                "units": "months",
            },
            "life_stages": list(RABBIT_LIFE_STAGE_PRESETS),
            "environments": [
                {
                    "id": env_id,
                    "label": cfg["label"],
                    "description": cfg["description"],
                }
                for env_id, cfg in RABBIT_ENVIRONMENTS.items()
            ],
            "loci": [
                {
                    "symbol": spec.symbol,
                    "name": spec.name,
                    "alleles": list(spec.alleles),
                    "default": spec.default_allele,
                    "phenotype": spec.phenotype_summary,
                    "citation": spec.citation,
                    "category": spec.category,
                    "notes": spec.notes,
                }
                for spec in RABBIT_LOCI.values()
            ],
            "scope_caveat": RABBIT_SCOPE_CAVEAT,
        }

    return {
        "species_id": "mouse",
        "available_species": available,
        "species": SPECIES,
        "strain": STRAIN,
        "sexes": list(SEXES),
        "default_sex": "male",
        "default_environment": "standard_chow",
        "age_range": {
            "min": MIN_AGE_MONTHS,
            "max": MAX_AGE_MONTHS,
            "default": DEFAULT_AGE_MONTHS,
            "units": "months",
        },
        "life_stages": list(LIFE_STAGE_PRESETS),
        "environments": [
            {
                "id": env_id,
                "label": cfg["label"],
                "description": cfg["description"],
            }
            for env_id, cfg in ENVIRONMENTS.items()
        ],
        "loci": [
            {
                "symbol": spec.symbol,
                "name": spec.name,
                "alleles": list(spec.alleles),
                "default": spec.default_allele,
                "phenotype": spec.phenotype_summary,
                "citation": spec.citation,
                "category": spec.category,
                "notes": spec.notes,
            }
            for spec in MOUSE_LOCI.values()
        ],
        "scope_caveat": SCOPE_CAVEAT,
    }


def run_organism_query(
    params: dict[str, Any],
    *,
    genome: MultiGenomeData | GenomeData | None = None,
) -> dict[str, Any]:
    """Run the parametric mouse or rabbit organism model for an interactive API request."""
    sp = str(params.get("species", "mouse")).strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {sp!r}; choose from {SUPPORTED_SPECIES}")

    genotype = params.get("genotype")
    if genotype is not None and not isinstance(genotype, dict):
        raise ValueError("genotype must be an object mapping locus symbol to allele")
    use_session_genome = bool(params.get("use_session_genome", False))
    include_mesh = bool(params.get("include_mesh", True))
    mesh_detail = str(params.get("mesh_detail", "high"))

    if sp in ("cat", "horse", "human"):
        if sp == "cat":
            sex = str(params.get("sex", "male"))
            age_months = float(params.get("age_months", CAT_DEFAULT_AGE_MONTHS))
            environment = str(params.get("environment", "indoor_maintenance"))
            n_samples = int(params.get("n_samples", CAT_DEFAULT_MC_SAMPLES))
            seed = int(params.get("seed", CAT_DEFAULT_SEED))
            data = compute_cat_morphology(
                sex=sex, age_months=age_months, environment=environment,
                genotype=genotype, genome=genome if use_session_genome else None,
                n_samples=n_samples, seed=seed,
            )
            signals = build_cat_organism_signals(data, source="scale/organism")
        elif sp == "horse":
            sex = str(params.get("sex", "male"))
            age_months = float(params.get("age_months", HORSE_DEFAULT_AGE_MONTHS))
            environment = str(params.get("environment", "pasture_forage"))
            n_samples = int(params.get("n_samples", HORSE_DEFAULT_MC_SAMPLES))
            seed = int(params.get("seed", HORSE_DEFAULT_SEED))
            data = compute_horse_morphology(
                sex=sex, age_months=age_months, environment=environment,
                genotype=genotype, genome=genome if use_session_genome else None,
                n_samples=n_samples, seed=seed,
            )
            signals = build_horse_organism_signals(data, source="scale/organism")
        else:
            sex = str(params.get("sex", "male"))
            age_months = float(params.get("age_months", HUMAN_DEFAULT_AGE_MONTHS))
            environment = str(params.get("environment", "balanced_active"))
            n_samples = int(params.get("n_samples", HUMAN_DEFAULT_MC_SAMPLES))
            seed = int(params.get("seed", HUMAN_DEFAULT_SEED))
            data = compute_human_morphology(
                sex=sex, age_months=age_months, environment=environment,
                genotype=genotype, genome=genome if use_session_genome else None,
                n_samples=n_samples, seed=seed,
            )
            signals = build_human_organism_signals(data, source="scale/organism")

        payload = data.to_dict()
        mesh_mean_obj = (
            build_organism_mesh(data.geometry_mean, detail=mesh_detail) if include_mesh else None
        )
        phys = compute_organism_physiology(
            data.geometry_mean,
            species_id=sp,
            age_months=data.age_months,
            sex=data.sex,
            environment=data.environment,
            genotype=data.genotype_dict(),
            adiposity_fraction=data.adiposity_fraction.mean,
            body_mass_std_g=data.body_mass_g.std,
            mesh_surface_area_mm2=(
                mesh_mean_obj.surface_area_mm2() if mesh_mean_obj is not None else None
            ),
        )
        phys_signals = build_physiology_signals(phys, source="scale/organism/physiology")
        all_signals = [*signals, *phys_signals]
        payload["uncertainty_signals"] = [s.to_dict() for s in all_signals]
        payload["physiology"] = phys.to_dict()
        if include_mesh and mesh_mean_obj is not None:
            payload["mesh_mean"] = mesh_mean_obj.to_dict()
            payload["mesh_plus_1sigma"] = build_organism_mesh(data.geometry_plus_1sigma, detail="medium").to_dict()
            anat = build_organism_anatomy(data.geometry_mean, phys, detail=mesh_detail)
            payload["anatomy"] = anat.to_dict()
        return payload

    if sp == "rabbit":
        sex = str(params.get("sex", "female"))
        age_months = float(params.get("age_months", RABBIT_DEFAULT_AGE_MONTHS))
        environment = str(params.get("environment", "standard_pellet_hay"))
        n_samples = int(params.get("n_samples", RABBIT_DEFAULT_MC_SAMPLES))
        seed = int(params.get("seed", RABBIT_DEFAULT_SEED))

        data = compute_rabbit_morphology(
            sex=sex,
            age_months=age_months,
            environment=environment,
            genotype=genotype,
            genome=genome if use_session_genome else None,
            n_samples=n_samples,
            seed=seed,
        )
        signals = build_rabbit_organism_signals(data, source="scale/organism")
        payload = data.to_dict()
        mesh_mean_obj = (
            build_organism_mesh(data.geometry_mean, detail=mesh_detail) if include_mesh else None
        )
        phys = compute_organism_physiology(
            data.geometry_mean,
            species_id="rabbit",
            age_months=data.age_months,
            sex=data.sex,
            environment=data.environment,
            genotype=data.genotype_dict(),
            adiposity_fraction=data.adiposity_fraction.mean,
            body_mass_std_g=data.body_mass_g.std,
            mesh_surface_area_mm2=(
                mesh_mean_obj.surface_area_mm2() if mesh_mean_obj is not None else None
            ),
        )
        phys_signals = build_physiology_signals(phys, source="scale/organism/physiology")
        all_signals = [*signals, *phys_signals]
        payload["uncertainty_signals"] = [s.to_dict() for s in all_signals]
        payload["physiology"] = phys.to_dict()
        if include_mesh and mesh_mean_obj is not None:
            payload["mesh_mean"] = mesh_mean_obj.to_dict()
            payload["mesh_plus_1sigma"] = build_organism_mesh(data.geometry_plus_1sigma, detail="medium").to_dict()
            anat = build_organism_anatomy(data.geometry_mean, phys, detail=mesh_detail)
            payload["anatomy"] = anat.to_dict()
        return payload

    sex = str(params.get("sex", "male"))
    age_months = float(params.get("age_months", DEFAULT_AGE_MONTHS))
    environment = str(params.get("environment", "standard_chow"))
    n_samples = int(params.get("n_samples", DEFAULT_MC_SAMPLES))
    seed = int(params.get("seed", DEFAULT_SEED))

    data = compute_mouse_morphology(
        sex=sex,
        age_months=age_months,
        environment=environment,
        genotype=genotype,
        genome=genome if use_session_genome else None,
        n_samples=n_samples,
        seed=seed,
    )
    signals = build_organism_signals(data, source="scale/organism")
    payload = data.to_dict()
    payload["species_id"] = "mouse"
    mesh_mean_obj = (
        build_organism_mesh(data.geometry_mean, detail=mesh_detail) if include_mesh else None
    )
    phys = compute_organism_physiology(
        data.geometry_mean,
        species_id="mouse",
        age_months=data.age_months,
        sex=data.sex,
        environment=data.environment,
        genotype=data.genotype_dict(),
        adiposity_fraction=data.adiposity_fraction.mean,
        body_mass_std_g=data.body_mass_g.std,
        mesh_surface_area_mm2=(
            mesh_mean_obj.surface_area_mm2() if mesh_mean_obj is not None else None
        ),
    )
    phys_signals = build_physiology_signals(phys, source="scale/organism/physiology")
    all_signals = [*signals, *phys_signals]
    payload["uncertainty_signals"] = [s.to_dict() for s in all_signals]
    payload["physiology"] = phys.to_dict()
    if include_mesh and mesh_mean_obj is not None:
        payload["mesh_mean"] = mesh_mean_obj.to_dict()
        payload["mesh_plus_1sigma"] = build_organism_mesh(data.geometry_plus_1sigma, detail="medium").to_dict()
        anat = build_organism_anatomy(data.geometry_mean, phys, detail=mesh_detail)
        payload["anatomy"] = anat.to_dict()
    return payload


def _safe_sim_path(save_dir: Path, sim_id: str) -> Path:
    """Resolve a saved lifespan simulation path safely inside save_dir."""
    clean = Path(str(sim_id or "")).name
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Invalid lifespan simulation id: {sim_id!r}")
    if not clean.endswith(".lifespan.json.gz"):
        clean = f"{clean}.lifespan.json.gz"
    candidate = (save_dir.resolve() / clean).resolve()
    if save_dir.resolve() not in candidate.parents:
        raise ValueError(f"Simulation path outside lifespan directory: {sim_id!r}")
    return candidate


def run_organism_lifespan_query(
    params: dict[str, Any],
    *,
    save_dir: Path,
    genome: MultiGenomeData | GenomeData | None = None,
    control: RunControl | None = None,
    progress_cb: Callable[[float, str, str], None] | None = None,
) -> dict[str, Any]:
    """Run a birth-to-death organism lifespan simulation and save it to disk."""
    sp = str(params.get("species", "mouse")).strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {sp!r}; choose from {SUPPORTED_SPECIES}")

    genotype = params.get("genotype")
    if genotype is not None and not isinstance(genotype, dict):
        raise ValueError("genotype must be an object mapping locus symbol to allele")
    use_session_genome = bool(params.get("use_session_genome", False))

    res = simulate_organism_lifespan(
        species=sp,
        sex=params.get("sex"),
        environment=params.get("environment"),
        genotype=genotype,
        genome=genome if use_session_genome else None,
        n_steps=int(params.get("n_steps", 48)),
        n_mc_samples=int(params.get("n_mc_samples", 60)),
        seed=int(params.get("seed", DEFAULT_SEED)),
        keyframe_stride=int(params.get("keyframe_stride", 1)),
        mesh_detail=str(params.get("mesh_detail", "medium")),
        control=control,
        progress_cb=progress_cb,
    )
    saved_path = save_lifespan_simulation(res, save_dir)
    out = res.to_dict()
    out["saved_path"] = str(saved_path)
    out["file_size_bytes"] = saved_path.stat().st_size
    return out


def list_organism_lifespan_runs(save_dir: Path) -> list[dict[str, Any]]:
    return list_lifespan_simulations(save_dir)


def load_organism_lifespan_run(sim_id: str, save_dir: Path) -> dict[str, Any]:
    p = _safe_sim_path(save_dir, sim_id)
    res = load_lifespan_simulation(p)
    out = res.to_dict()
    out["saved_path"] = str(p)
    out["file_size_bytes"] = p.stat().st_size
    return out


def export_organism_lifespan_obj(sim_id: str, frame_index: int, save_dir: Path) -> tuple[str, str]:
    p = _safe_sim_path(save_dir, sim_id)
    res = load_lifespan_simulation(p)
    obj_text = export_lifespan_frame_obj(res, frame_index)
    filename = f"{res.id}_frame{int(frame_index)}.obj"
    return filename, obj_text


def load_organism_lifespan_anatomy(sim_id: str, frame_index: int, save_dir: Path) -> dict[str, Any]:
    p = _safe_sim_path(save_dir, sim_id)
    res = load_lifespan_simulation(p)
    return build_lifespan_frame_anatomy(res, frame_index, detail="medium")
