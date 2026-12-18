"""JSON API helpers for the Organism-scale Mus musculus (C57BL/6J) UI panel."""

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


def organism_meta() -> dict[str, Any]:
    """Return static metadata for the Mouse Organism Scale-tab UI panel."""
    return {
        "species": SPECIES,
        "strain": STRAIN,
        "sexes": list(SEXES),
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
    """Run the parametric Mus musculus model for an interactive API request."""
    sex = str(params.get("sex", "male"))
    age_months = float(params.get("age_months", DEFAULT_AGE_MONTHS))
    environment = str(params.get("environment", "standard_chow"))
    genotype = params.get("genotype")
    if genotype is not None and not isinstance(genotype, dict):
        raise ValueError("genotype must be an object mapping locus symbol to allele")
    n_samples = int(params.get("n_samples", DEFAULT_MC_SAMPLES))
    seed = int(params.get("seed", DEFAULT_SEED))
    use_session_genome = bool(params.get("use_session_genome", False))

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
    payload["uncertainty_signals"] = [s.to_dict() for s in signals]
    return payload
