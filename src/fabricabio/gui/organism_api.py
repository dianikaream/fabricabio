"""JSON API helpers for the Organism-scale Parametric 3D UI panel (Mouse & Rabbit)."""

from __future__ import annotations

from typing import Any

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

SUPPORTED_SPECIES = ("mouse", "rabbit")


def organism_meta(species: str = "mouse") -> dict[str, Any]:
    """Return static metadata for the Organism Scale-tab UI panel (mouse or rabbit)."""
    sp = str(species or "mouse").strip().lower()
    if sp not in SUPPORTED_SPECIES:
        raise ValueError(f"Unsupported organism species {species!r}; choose from {SUPPORTED_SPECIES}")

    available = [
        {"id": "mouse", "label": "Mouse (Mus musculus, C57BL/6J)"},
        {"id": "rabbit", "label": "Rabbit (Oryctolagus cuniculus, NZW / European)"},
    ]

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
        payload["uncertainty_signals"] = [s.to_dict() for s in signals]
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
    payload["uncertainty_signals"] = [s.to_dict() for s in signals]
    return payload
