"""PhD-aligned translational & computational systems oncology research suite.

Implements five computational oncology & systems-biology workflows built on top of
FabricaBio's ODE PK/PD engine (organism_oncology.py) and logical-network engine
(logical.py / CoLoMoTo / PythonLogicalBackend):

1. Pairwise Drug-Combination Synergy Matrix (Bliss, Loewe isobole, HSA)
2. Double-Knockout & Pathway Synthetic-Lethality (SL) Scanner
3. Mutation-Family Sweeps (EGFR & KRAS families)
4. Patient / Organoid Multi-Omics Personalization (PROFILE-style rate/init mapping)
5. Adaptive Resistance & Single-Cell Plasticity Monte Carlo Simulator
6. Cross-Scale ddG -> Phenotype Uncertainty Propagation (Boltzmann Kd shift into
   both Organism ODE PK/PD trajectories and Cell-scale logical fate probabilities)

All models are strictly computational/educational in-silico approximations with
illustrative parameters where noted. Outputs are NOT clinical predictions, NOT
medical advice, and NOT wet-lab protocols.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..backends.logical_base import (
    LogicalModelData,
    LogicalPerturbation,
    LogicalSpecies,
    parse_sbml_qual,
)
from ..backends.logical_python import PythonLogicalBackend
from .logical import (
    APL_MODEL_RELATIVE_PATH,
    APL_PHENOTYPE_OUTPUTS,
    apl_background_inputs,
    apl_gmp_initial_state,
    extract_apl_fate_probabilities,
)
from .organism_oncology import (
    CANCER_PRESETS,
    DRUG_PRESETS,
    REFERENCE_BODY_MASS_KG,
    DrugPreset,
    scale_pk,
    simulate_oncology,
)

RESEARCH_SCOPE_CAVEAT = (
    "Computational/educational in-silico systems oncology model with illustrative pharmacological "
    "and network parameters. Outputs are mathematical model behavior for research exploration — "
    "NOT clinical predictions, NOT medical advice, and NOT wet-lab protocols."
)

RT_310K_KCAL = 0.00198720425864083 * 310.0  # ~0.61603 kcal/mol at physiological 310 K


# ---------------------------------------------------------------------------
# Internal fast ODE runner for sweeps / synergy / Monte Carlo ensembles
# ---------------------------------------------------------------------------


def _resolve_apl_sbml(sbml_path: str | Path | None = None) -> Path:
    path = Path(sbml_path) if sbml_path is not None else APL_MODEL_RELATIVE_PATH
    if not path.is_absolute() and not path.exists():
        candidate = Path(__file__).resolve().parents[3] / path
        if candidate.exists():
            path = candidate
    return path


def _fast_ode_tumor_response(
    cancer_id: str,
    drugs: list[tuple[DrugPreset, float, float]],  # (drug, dose_mg_kg, ec50_scale)
    *,
    species: str = "human",
    horizon_days: float = 60.0,
    start_day: float = 5.0,
    initial_volume_mm3: float | None = None,
    resistant_fraction: float = 0.02,
    synergy_interaction: float = 0.0,
) -> dict[str, Any]:
    """Fast coupled 2-subclone Gompertz + PK/PD RK4 evaluation for sweeps & ensembles.

    Uses steady-state average plasma concentration C_avg = (F * Dose) / (CL * tau)
    scaled by allometric PK for each drug, preserving exact species scaling while
    running ~30x faster than hourly pulse convolution for 2D grids and ensembles.
    """
    cancer = CANCER_PRESETS.get(cancer_id, CANCER_PRESETS["nsclc_egfr"])
    mass_kg = REFERENCE_BODY_MASS_KG.get(species, 70.0)
    v0 = float(initial_volume_mm3) if initial_volume_mm3 is not None else (
        cancer.default_initial_volume_mm3 * (mass_kg / 70.0) ** 0.75
    )
    v0 = max(1.0, v0)
    k_cap = max(v0 * 12.0, 2000.0 * (mass_kg / 70.0) ** 0.75)

    # Precompute daily kill rates for sensitive & resistant subclones
    r_g = cancer.growth_rate_per_day
    kill_sens = 0.0
    kill_res = 0.0
    c_avgs: list[float] = []
    e_terms: list[float] = []
    for drug, dose_mg_kg, ec50_scale in drugs:
        if drug.id == "none" or dose_mg_kg <= 0.0:
            c_avgs.append(0.0)
            e_terms.append(0.0)
            continue
        pk = scale_pk(drug, mass_kg)
        dose_mg = float(dose_mg_kg) * mass_kg
        tau_h = max(1.0, drug.default_interval_h)
        # Steady-state average concentration in uM
        c_mg_l = (drug.bioavailability * dose_mg) / max(1e-6, pk["cl_l_h"] * tau_h)
        c_uM = (c_mg_l / max(1.0, drug.molecular_weight)) * 1000.0
        c_avgs.append(c_uM)
        ec50_s = max(1e-5, drug.ec50_matched_uM * float(ec50_scale))
        ec50_r = max(1e-5, (drug.ec50_matched_uM * drug.resistant_ic50_fold) * float(ec50_scale))
        h = drug.hill
        # Target match multiplier
        matched = drug.broad_spectrum or bool(set(drug.targets) & set(cancer.drivers))
        match_mult = 1.0 if matched else 0.18
        e_s = (c_uM**h) / (ec50_s**h + c_uM**h) if c_uM > 0 else 0.0
        e_r = (c_uM**h) / (ec50_r**h + c_uM**h) if c_uM > 0 else 0.0
        e_terms.append(e_s * match_mult)
        kill_sens += drug.emax_per_day * e_s * match_mult
        kill_res += drug.emax_per_day * 0.6 * e_r * match_mult

    # Optional cooperative pathway interaction when >=2 active drugs
    if len(e_terms) >= 2 and synergy_interaction != 0.0:
        coop = synergy_interaction * e_terms[0] * e_terms[1]
        kill_sens = max(0.0, kill_sens + coop)
        kill_res = max(0.0, kill_res + 0.5 * coop)

    # RK4 integration (dt = 0.5 day)
    n_steps = max(10, int(round(horizon_days * 2)))
    dt = horizon_days / n_steps
    rf = min(0.99, max(0.0, float(resistant_fraction)))
    s = v0 * (1.0 - rf)
    r = v0 * rf
    imm = 1.0
    days = [0.0]
    vols = [v0]
    nadir = v0
    nadir_day = 0.0
    pfs_day: float | None = None

    def deriv(t: float, sv: float, rv: float, im: float) -> tuple[float, float, float]:
        tot = max(1e-6, sv + rv)
        gomp = r_g * math.log(max(1.0001, k_cap / tot))
        ks = kill_sens if t >= start_day else 0.0
        kr = kill_res if t >= start_day else 0.0
        imm_kill = 0.008 * cancer.immune_susceptibility * im
        ds = (gomp - ks - imm_kill) * sv
        dr = (0.85 * gomp - kr - 0.5 * imm_kill) * rv
        dim = 0.08 * (1.0 - im) + 0.04 * (ks / (ks + 0.25)) * (1.5 - im)
        return ds, dr, dim

    for step in range(1, n_steps + 1):
        t = (step - 1) * dt
        k1 = deriv(t, s, r, imm)
        k2 = deriv(t + 0.5 * dt, max(0.0, s + 0.5 * dt * k1[0]), max(0.0, r + 0.5 * dt * k1[1]), max(0.1, imm + 0.5 * dt * k1[2]))
        k3 = deriv(t + 0.5 * dt, max(0.0, s + 0.5 * dt * k2[0]), max(0.0, r + 0.5 * dt * k2[1]), max(0.1, imm + 0.5 * dt * k2[2]))
        k4 = deriv(t + dt, max(0.0, s + dt * k3[0]), max(0.0, r + dt * k3[1]), max(0.1, imm + dt * k3[2]))
        s = max(0.0, s + (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]))
        r = max(0.0, r + (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))
        imm = max(0.1, min(2.5, imm + (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])))
        tot = s + r
        cur_day = step * dt
        if step % 2 == 0 or step == n_steps:
            days.append(round(cur_day, 2))
            vols.append(round(tot, 3))
        if tot < nadir:
            nadir = tot
            nadir_day = cur_day
        if pfs_day is None and cur_day >= start_day and tot >= 1.2 * nadir and tot >= 1.05 * v0:
            pfs_day = cur_day

    final_v = s + r
    # Computational RECIST-like classification based on nadir & final diameter ratio (V^(1/3))
    diam_nadir = (nadir / v0) ** (1.0 / 3.0)
    diam_final = (final_v / v0) ** (1.0 / 3.0)
    if nadir <= 0.05 * v0 and final_v <= 0.15 * v0:
        recist = "CR"
    elif diam_nadir <= 0.70 and diam_final <= 1.20:
        recist = "PR"
    elif diam_final >= 1.20:
        recist = "PD"
    else:
        recist = "SD"

    return {
        "days": days,
        "volumes": vols,
        "initial_volume_mm3": round(v0, 2),
        "nadir_volume_mm3": round(nadir, 2),
        "nadir_day": round(nadir_day, 1),
        "final_volume_mm3": round(final_v, 2),
        "pfs_day": round(pfs_day, 1) if pfs_day is not None else round(horizon_days, 1),
        "recist": recist,
        "c_avg_uM": [round(c, 4) for c in c_avgs],
    }


# ---------------------------------------------------------------------------
# Feature 2A: Pairwise Drug Synergy Matrix (Bliss, Loewe, HSA)
# ---------------------------------------------------------------------------


_SYNERGY_INTERACTION_HINTS: dict[tuple[str, str], float] = {
    ("egfr_tki", "cytotoxic_chemo"): 0.12,
    ("braf_inhibitor", "egfr_tki"): 0.18,
    ("braf_inhibitor", "ezh2_inhibitor"): 0.14,
    ("kras_g12c_inhibitor", "egfr_tki"): 0.20,
    ("bcl2_inhibitor", "ezh2_inhibitor"): 0.22,
    ("kras_g12c_inhibitor", "cytotoxic_chemo"): 0.08,
}


def _solve_loewe_effect(
    d_a: float,
    d_b: float,
    e_max_a: float,
    ec50_a: float,
    h_a: float,
    e_max_b: float,
    ec50_b: float,
    h_b: float,
) -> float:
    """Solve the Loewe additivity isobole d_A / D_A(E) + d_B / D_B(E) = 1 via bisection."""
    if d_a <= 0.0 and d_b <= 0.0:
        return 0.0
    if d_a <= 0.0:
        return e_max_b * (d_b**h_b) / (ec50_b**h_b + d_b**h_b) if ec50_b > 0 else 0.0
    if d_b <= 0.0:
        return e_max_a * (d_a**h_a) / (ec50_a**h_a + d_a**h_a) if ec50_a > 0 else 0.0

    hi = min(max(e_max_a, e_max_b) - 1e-6, 0.999999)
    lo = 1e-7
    if hi <= lo:
        return 0.0

    def isobole_sum(e: float) -> float:
        term_a = 0.0
        if e < e_max_a:
            da_e = ec50_a * (e / max(1e-9, e_max_a - e)) ** (1.0 / max(0.2, h_a))
            term_a = d_a / max(1e-12, da_e)
        term_b = 0.0
        if e < e_max_b:
            db_e = ec50_b * (e / max(1e-9, e_max_b - e)) ** (1.0 / max(0.2, h_b))
            term_b = d_b / max(1e-12, db_e)
        return term_a + term_b

    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if isobole_sum(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _fit_hill_from_curve(doses: list[float], effects: list[float]) -> tuple[float, float, float]:
    """Estimate (Emax, EC50, Hill_n) from a monotonic single-agent dose-response curve."""
    pos = [(d, e) for d, e in zip(doses, effects, strict=True) if d > 0]
    if not pos:
        return (0.01, 1.0, 1.0)
    e_max = max(0.02, min(0.995, max(e for _, e in pos) * 1.05))
    half = 0.5 * e_max
    ec50 = pos[-1][0]
    for i in range(len(pos)):
        if pos[i][1] >= half:
            if i == 0:
                ec50 = pos[0][0] * 0.5
            else:
                d0, e0 = pos[i - 1]
                d1, e1 = pos[i]
                frac = (half - e0) / max(1e-9, e1 - e0)
                ec50 = d0 + frac * (d1 - d0)
            break
    return (e_max, max(1e-4, ec50), 1.3)


def compute_drug_synergy_matrix(params: dict[str, Any]) -> dict[str, Any]:
    """Compute a 2D dose-grid drug-combination synergy matrix (Bliss, Loewe, HSA).

    Parameters:
    - cancer: cancer preset id (default "dlbcl_ezh2_bcl2")
    - drug_a: drug preset id (default "bcl2_inhibitor")
    - drug_b: drug preset id (default "ezh2_inhibitor")
    - species: organism species (default "human")
    - grid_size: number of dose levels per axis including 0 (default 5, range 3..7)
    - horizon_days: ODE evaluation window (default 45)
    """
    cancer_id = str(params.get("cancer") or "dlbcl_ezh2_bcl2")
    if cancer_id not in CANCER_PRESETS:
        raise ValueError(f"Unknown cancer preset {cancer_id!r}")
    drug_a_id = str(params.get("drug_a") or "bcl2_inhibitor")
    drug_b_id = str(params.get("drug_b") or "ezh2_inhibitor")
    if drug_a_id not in DRUG_PRESETS or drug_a_id == "none":
        raise ValueError(f"Invalid drug_a {drug_a_id!r}")
    if drug_b_id not in DRUG_PRESETS or drug_b_id == "none":
        raise ValueError(f"Invalid drug_b {drug_b_id!r}")

    species = str(params.get("species") or "human").lower()
    grid_size = max(3, min(7, int(params.get("grid_size", 5))))
    horizon = max(14.0, min(180.0, float(params.get("horizon_days", 45.0))))

    da = DRUG_PRESETS[drug_a_id]
    db = DRUG_PRESETS[drug_b_id]

    # Log-spaced dose multipliers from 0 up to 2x default dose
    multipliers = [0.0] + [round(float(x), 3) for x in np.geomspace(0.03, 1.2, grid_size - 1)]
    doses_a = [round(da.default_dose_mg_kg * m, 4) for m in multipliers]
    doses_b = [round(db.default_dose_mg_kg * m, 4) for m in multipliers]

    # Untreated control final volume
    ctrl = _fast_ode_tumor_response(cancer_id, [], species=species, horizon_days=horizon)
    v_ctrl = max(1e-6, ctrl["final_volume_mm3"])

    pair_key = (drug_a_id, drug_b_id)
    rev_key = (drug_b_id, drug_a_id)
    coop = _SYNERGY_INTERACTION_HINTS.get(pair_key, _SYNERGY_INTERACTION_HINTS.get(rev_key, 0.06))
    if drug_a_id == drug_b_id:
        coop = 0.0

    # Evaluate 2D response matrix (fraction of tumor volume inhibited vs untreated, in [0, 1])
    response: list[list[float]] = []
    for dose_a in doses_a:
        row: list[float] = []
        for dose_b in doses_b:
            if dose_a == 0.0 and dose_b == 0.0:
                row.append(0.0)
                continue
            sim = _fast_ode_tumor_response(
                cancer_id,
                [(da, dose_a, 1.0), (db, dose_b, 1.0)],
                species=species,
                horizon_days=horizon,
                synergy_interaction=coop if (dose_a > 0 and dose_b > 0) else 0.0,
            )
            eff = max(0.0, min(1.0, 1.0 - sim["final_volume_mm3"] / v_ctrl))
            row.append(round(eff, 4))
        response.append(row)

    # Single-agent curves
    e_a_curve = [response[i][0] for i in range(grid_size)]
    e_b_curve = [response[0][j] for j in range(grid_size)]
    ema, ec50a, ha = _fit_hill_from_curve(doses_a, e_a_curve)
    emb, ec50b, hb = _fit_hill_from_curve(doses_b, e_b_curve)

    bliss_mat: list[list[float]] = []
    hsa_mat: list[list[float]] = []
    loewe_mat: list[list[float]] = []
    combo_bliss: list[float] = []
    combo_hsa: list[float] = []
    combo_loewe: list[float] = []

    for i in range(grid_size):
        b_row, h_row, l_row = [], [], []
        for j in range(grid_size):
            e_ab = response[i][j]
            ea = e_a_curve[i]
            eb = e_b_curve[j]
            if i == 0 or j == 0:
                b_row.append(0.0)
                h_row.append(0.0)
                l_row.append(0.0)
                continue
            e_bliss = ea + eb - ea * eb
            e_hsa = max(ea, eb)
            e_loewe = _solve_loewe_effect(doses_a[i], doses_b[j], ema, ec50a, ha, emb, ec50b, hb)
            sb = round((e_ab - e_bliss) * 100.0, 2)  # percentage-point excess inhibition
            sh = round((e_ab - e_hsa) * 100.0, 2)
            sl = round((e_ab - e_loewe) * 100.0, 2)
            b_row.append(sb)
            h_row.append(sh)
            l_row.append(sl)
            combo_bliss.append(sb)
            combo_hsa.append(sh)
            combo_loewe.append(sl)
        bliss_mat.append(b_row)
        hsa_mat.append(h_row)
        loewe_mat.append(l_row)

    mean_bliss = round(float(np.mean(combo_bliss)), 2) if combo_bliss else 0.0
    peak_bliss = round(float(np.max(combo_bliss)), 2) if combo_bliss else 0.0
    mean_hsa = round(float(np.mean(combo_hsa)), 2) if combo_hsa else 0.0
    mean_loewe = round(float(np.mean(combo_loewe)), 2) if combo_loewe else 0.0

    if mean_bliss >= 3.0 or peak_bliss >= 8.0:
        classification = "synergistic"
    elif mean_bliss <= -3.0:
        classification = "antagonistic"
    else:
        classification = "additive"

    return {
        "cancer": cancer_id,
        "cancer_label": CANCER_PRESETS[cancer_id].label,
        "species": species,
        "drug_a": {"id": da.id, "label": da.label, "doses_mg_kg": doses_a},
        "drug_b": {"id": db.id, "label": db.label, "doses_mg_kg": doses_b},
        "dose_multipliers": multipliers,
        "response_matrix": response,
        "bliss_matrix": bliss_mat,
        "hsa_matrix": hsa_mat,
        "loewe_matrix": loewe_mat,
        "summary": {
            "mean_bliss": mean_bliss,
            "peak_bliss": peak_bliss,
            "mean_hsa": mean_hsa,
            "mean_loewe": mean_loewe,
            "classification": classification,
            "units": "% excess inhibition (positive = synergistic, negative = antagonistic)",
        },
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


# ---------------------------------------------------------------------------
# Feature 2B: Double-Knockout & Pathway Synthetic-Lethality Scanner
# ---------------------------------------------------------------------------

CURATED_SL_PANEL: tuple[dict[str, Any], ...] = (
    {
        "id": "mtap_prmt5",
        "gene_a": "MTAP (9p21 deletion)",
        "gene_b": "PRMT5 (MTA-cooperative)",
        "va": 0.94,
        "vb": 0.88,
        "vab": 0.14,
        "indications": ["NSCLC", "PDAC", "GBM", "Mesothelioma"],
        "pathway": "Methionine salvage / PRMT5-MTA methylosome dependency",
        "rationale": "MTAP loss accumulates MTA, selectively sensitizing tumor cells to MTA-cooperative PRMT5 inhibition while sparing MTAP-WT normal tissue.",
    },
    {
        "id": "prmt5_ras",
        "gene_a": "PRMT5 inhibition",
        "gene_b": "KRAS / RAS inhibition",
        "va": 0.72,
        "vb": 0.58,
        "vab": 0.11,
        "indications": ["KRAS-mutant PDAC", "NSCLC"],
        "pathway": "Epigenetic splicing/MYC axis + RAS/MAPK pathway shutdown",
        "rationale": "Dual PRMT5 + RAS blockade suppresses adaptive RTK/MYC reactivation and deepens regression in MTAP-deleted RAS-driven tumors.",
    },
    {
        "id": "mmr_wrn",
        "gene_a": "MSI-H / MMR deficiency",
        "gene_b": "WRN helicase",
        "va": 0.96,
        "vb": 0.93,
        "vab": 0.12,
        "indications": ["MSI-H CRC", "Endometrial", "Gastric"],
        "pathway": "TA-dinucleotide repeat secondary-structure resolution",
        "rationale": "Expanded TA-repeat cruciforms in MSI-H genomes shatter chromosomes without WRN helicase unwinding.",
    },
    {
        "id": "cdk46_pi3k_mapk",
        "gene_a": "CDK4/6 + CDK2 axis",
        "gene_b": "PI3K-alpha / MAPK bypass",
        "va": 0.68,
        "vb": 0.74,
        "vab": 0.16,
        "indications": ["HR+/HER2- Breast Cancer"],
        "pathway": "G1/S RB1 checkpoint + PI3K/AKT/mTOR survival bypass",
        "rationale": "Blocking CDK2/4/6 alongside PI3K/MAPK prevents cyclin E1/CDK2-mediated RB1 hyperphosphorylation and resistance.",
    },
    {
        "id": "brca_parp",
        "gene_a": "BRCA1/2 LoF (HRD)",
        "gene_b": "PARP1/2 inhibition",
        "va": 0.92,
        "vb": 0.89,
        "vab": 0.13,
        "indications": ["Ovarian", "Breast", "Prostate", "PDAC"],
        "pathway": "Homologous recombination repair + SSB trapping",
        "rationale": "PARP trapping converts single-strand breaks into replication-fork DSBs that HR-deficient cells cannot repair.",
    },
    {
        "id": "cin_kif18a",
        "gene_a": "Chromosomal Instability (CIN / TP53)",
        "gene_b": "KIF18A mitotic kinesin",
        "va": 0.95,
        "vb": 0.91,
        "vab": 0.19,
        "indications": ["Platinum-resistant Ovarian", "TNBC", "High-CIN NSCLC"],
        "pathway": "Spindle assembly checkpoint & kinetochore oscillation control",
        "rationale": "High-CIN aneuploid tumors depend on KIF18A to restrain chromosome oscillations; KIF18A loss triggers mitotic catastrophe.",
    },
    {
        "id": "ezh2_bcl2",
        "gene_a": "EZH2 (PRC2 / non-canonical)",
        "gene_b": "BCL-2 anti-apoptotic",
        "va": 0.78,
        "vb": 0.62,
        "vab": 0.15,
        "indications": ["GCB-DLBCL", "Follicular Lymphoma", "APL"],
        "pathway": "Epigenetic differentiation block + mitochondrial apoptosis priming",
        "rationale": "EZH2 inhibition derepresses pro-apoptotic BH3-only genes (NOXA/BIM), priming cells for BCL-2 blockade.",
    },
    {
        "id": "egfr_met",
        "gene_a": "EGFR TKI",
        "gene_b": "MET / SHP2 bypass",
        "va": 0.65,
        "vb": 0.86,
        "vab": 0.22,
        "indications": ["EGFR-mutant NSCLC"],
        "pathway": "RTK heterodimerization & ERK/AKT reactivation",
        "rationale": "MET amplification rescues PI3K/ERK signaling under EGFR TKI; co-inhibition collapses adaptive bypass.",
    },
)


def run_synthetic_lethality_scan(params: dict[str, Any]) -> dict[str, Any]:
    """Run a synthetic-lethality scan over the curated biotech panel and/or APL logical network.

    Computes multiplicative Bliss SL score S_AB = V_AB - V_A * V_B (more negative = stronger
    synthetic lethality).
    """
    mode = str(params.get("mode") or "curated_panel").strip().lower()
    if mode not in ("curated_panel", "logical_network"):
        raise ValueError(f"Unknown mode {mode!r}; choose 'curated_panel' or 'logical_network'")

    if mode == "curated_panel":
        rows: list[dict[str, Any]] = []
        for item in CURATED_SL_PANEL:
            va = float(item["va"])
            vb = float(item["vb"])
            vab = float(item["vab"])
            expected = va * vb
            sl_score = vab - expected
            rows.append({
                "id": item["id"],
                "gene_a": item["gene_a"],
                "gene_b": item["gene_b"],
                "viability_a": round(va, 3),
                "viability_b": round(vb, 3),
                "viability_ab": round(vab, 3),
                "expected_bliss_viability": round(expected, 3),
                "sl_score": round(sl_score, 3),
                "classification": "strong_SL" if sl_score <= -0.35 else ("moderate_SL" if sl_score <= -0.15 else "weak"),
                "indications": item["indications"],
                "pathway": item["pathway"],
                "rationale": item["rationale"],
            })
        rows.sort(key=lambda r: r["sl_score"])
        return {
            "mode": "curated_panel",
            "n_pairs": len(rows),
            "pairs": rows,
            "formula": "S_AB = V_AB - (V_A * V_B)  [negative = synthetic lethal]",
            "caveat": RESEARCH_SCOPE_CAVEAT,
        }

    # Automated double-KO logical-network scan on APL (PLZF::RARA, RA=2 or specified)
    bg = str(params.get("background") or "PLZF::RARA")
    ra_dose = int(params.get("ra_dose", 2))
    sample_count = max(200, min(4000, int(params.get("sample_count", 600))))
    seed = int(params.get("seed", 42))
    nodes = params.get("nodes") or ["EZH2", "PRC2", "USP37", "CAK", "CDK2", "MDM2"]
    nodes = [str(n) for n in nodes][:8]

    model = parse_sbml_qual(_resolve_apl_sbml())
    be = PythonLogicalBackend()
    inp = apl_background_inputs(bg, ra_dose)
    init = apl_gmp_initial_state(bg, ra_dose)

    base_st = be.simulate_stochastic(
        model, inputs=inp, initial_state=init, output_nodes=APL_PHENOTYPE_OUTPUTS,
        max_time=30.0, sample_count=sample_count, seed=seed,
    )
    base_v = float(base_st.node_prob_dict().get("E2F1", extract_apl_fate_probabilities(base_st)["proliferative"]))
    denom = max(1e-4, base_v)

    single_v: dict[str, float] = {}
    for idx, n in enumerate(nodes):
        st = be.simulate_stochastic(
            model, inputs=inp, perturbations=(LogicalPerturbation(n, "KO"),),
            initial_state=init, output_nodes=APL_PHENOTYPE_OUTPUTS,
            max_time=30.0, sample_count=sample_count, seed=seed + 10 + idx,
        )
        raw = float(st.node_prob_dict().get("E2F1", extract_apl_fate_probabilities(st)["proliferative"]))
        single_v[n] = min(1.0, raw / denom)

    pairs: list[dict[str, Any]] = []
    pair_idx = 0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            na, nb = nodes[i], nodes[j]
            pair_idx += 1
            st = be.simulate_stochastic(
                model, inputs=inp,
                perturbations=(LogicalPerturbation(na, "KO"), LogicalPerturbation(nb, "KO")),
                initial_state=init, output_nodes=APL_PHENOTYPE_OUTPUTS,
                max_time=30.0, sample_count=sample_count, seed=seed + 100 + pair_idx,
            )
            raw_ab = float(st.node_prob_dict().get("E2F1", extract_apl_fate_probabilities(st)["proliferative"]))
            vab = min(1.0, raw_ab / denom)
            va, vb = single_v[na], single_v[nb]
            exp_v = va * vb
            sl = vab - exp_v
            pairs.append({
                "id": f"{na}_{nb}",
                "gene_a": f"{na} KO",
                "gene_b": f"{nb} KO",
                "viability_a": round(va, 3),
                "viability_b": round(vb, 3),
                "viability_ab": round(vab, 3),
                "expected_bliss_viability": round(exp_v, 3),
                "sl_score": round(sl, 3),
                "classification": "strong_SL" if sl <= -0.15 else ("moderate_SL" if sl <= -0.05 else ("single_essential" if (va <= 0.05 or vb <= 0.05) else "neutral")),
                "pathway": f"APL logical network ({bg}, RA={ra_dose})",
                "rationale": f"Normalized proliferative survival P(E2F1=1)/baseline ({base_v:.3f}).",
            })

    pairs.sort(key=lambda r: (r["sl_score"], r["viability_ab"]))
    return {
        "mode": "logical_network",
        "background": bg,
        "ra_dose": ra_dose,
        "baseline_proliferative_prob": round(base_v, 4),
        "nodes_scanned": nodes,
        "n_pairs": len(pairs),
        "pairs": pairs,
        "formula": "S_AB = V_AB - (V_A * V_B)  [V = normalized P(E2F1=1)]",
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


# ---------------------------------------------------------------------------
# Feature 3A: Mutation-Family Sweeps (EGFR & KRAS)
# ---------------------------------------------------------------------------

MUTATION_FAMILIES: dict[str, dict[str, Any]] = {
    "EGFR": {
        "cancer_id": "nsclc_egfr",
        "label": "EGFR Mutation Family (NSCLC)",
        "variants": ["WT", "exon19del", "L858R", "T790M", "C797S", "exon20ins"],
        "drugs": [
            {
                "id": "egfr_tki",
                "label": "3rd-Gen EGFR TKI (osimertinib-class)",
                "base_preset": "egfr_tki",
                "ec50_shifts": {"WT": 8.0, "exon19del": 0.6, "L858R": 0.85, "T790M": 1.4, "C797S": 45.0, "exon20ins": 28.0},
            },
            {
                "id": "egfr_masterkey",
                "label": "Mutation-Family MasterKey EGFRi (illustrative)",
                "base_preset": "egfr_tki",
                "ec50_shifts": {"WT": 14.0, "exon19del": 0.7, "L858R": 0.9, "T790M": 1.1, "C797S": 2.2, "exon20ins": 2.8},
            },
            {
                "id": "cytotoxic_chemo",
                "label": "Cytotoxic Comparator",
                "base_preset": "cytotoxic_chemo",
                "ec50_shifts": {"WT": 1.0, "exon19del": 1.0, "L858R": 1.0, "T790M": 1.0, "C797S": 1.0, "exon20ins": 1.0},
            },
        ],
    },
    "KRAS": {
        "cancer_id": "gi_kras_g12c",
        "label": "KRAS Mutation Family (PDAC / CRC / NSCLC)",
        "variants": ["WT", "G12C", "G12D", "G12V", "G13D", "Q61H"],
        "drugs": [
            {
                "id": "kras_g12c_inhibitor",
                "label": "Allele-Specific KRAS G12C Inhibitor (sotorasib-class)",
                "base_preset": "kras_g12c_inhibitor",
                "ec50_shifts": {"WT": 80.0, "G12C": 0.8, "G12D": 90.0, "G12V": 95.0, "G13D": 85.0, "Q61H": 100.0},
            },
            {
                "id": "pan_kras_inhibitor",
                "label": "Pan-KRAS ON/OFF Allosteric Inhibitor (illustrative)",
                "base_preset": "kras_g12c_inhibitor",
                "ec50_shifts": {"WT": 16.0, "G12C": 0.9, "G12D": 1.2, "G12V": 1.4, "G13D": 1.8, "Q61H": 2.4},
            },
            {
                "id": "mapk_glue",
                "label": "Pan-RAF/MEK Molecular Glue (illustrative)",
                "base_preset": "braf_inhibitor",
                "ec50_shifts": {"WT": 6.0, "G12C": 1.6, "G12D": 1.7, "G12V": 1.8, "G13D": 2.0, "Q61H": 1.5},
            },
        ],
    },
}


def run_mutation_family_sweep(params: dict[str, Any]) -> dict[str, Any]:
    """Run a side-by-side mutation-family x multi-drug sweep using the ODE PK/PD engine."""
    family = str(params.get("family") or "EGFR").strip().upper()
    if family not in MUTATION_FAMILIES:
        raise ValueError(f"Unknown mutation family {family!r}; choose from {tuple(MUTATION_FAMILIES)}")
    species = str(params.get("species") or "human").lower()
    horizon = max(15.0, min(180.0, float(params.get("horizon_days", 60.0))))
    dose_scale = max(0.1, min(5.0, float(params.get("dose_scale", 1.0))))

    spec = MUTATION_FAMILIES[family]
    cancer_id = spec["cancer_id"]
    variants = list(spec["variants"])
    matrix: list[dict[str, Any]] = []

    for d_spec in spec["drugs"]:
        base_drug = DRUG_PRESETS[d_spec["base_preset"]]
        # Ensure target matching for pan-RAF/MEK comparator on KRAS cancer preset
        eval_drug = (
            replace(base_drug, targets=("KRAS", "BRAF"))
            if d_spec["id"] == "mapk_glue"
            else base_drug
        )
        dose = eval_drug.default_dose_mg_kg * dose_scale
        row_cells: list[dict[str, Any]] = []
        for var in variants:
            shift = float(d_spec["ec50_shifts"][var])
            sim = _fast_ode_tumor_response(
                cancer_id,
                [(eval_drug, dose, shift)],
                species=species,
                horizon_days=horizon,
            )
            row_cells.append({
                "variant": var,
                "ec50_fold_shift": shift,
                "effective_ec50_uM": round(eval_drug.ec50_matched_uM * shift, 4),
                "nadir_volume_mm3": sim["nadir_volume_mm3"],
                "final_volume_mm3": sim["final_volume_mm3"],
                "pfs_day": sim["pfs_day"],
                "recist": sim["recist"],
            })
        matrix.append({
            "drug_id": d_spec["id"],
            "drug_label": d_spec["label"],
            "dose_mg_kg": round(dose, 3),
            "cells": row_cells,
        })

    return {
        "family": family,
        "label": spec["label"],
        "cancer": cancer_id,
        "species": species,
        "horizon_days": horizon,
        "variants": variants,
        "drugs": matrix,
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


# ---------------------------------------------------------------------------
# Feature 3B: Patient / Organoid Multi-Omics Personalization (PROFILE-style)
# ---------------------------------------------------------------------------


def _build_pancancer_logical_model() -> LogicalModelData:
    """Compact 14-node Pan-Cancer Signaling Logical Network for solid-tumor cohort personalization."""
    node_rules = (
        ("RTK_EGFR", "RTK_EGFR", True),
        ("KRAS", "RTK_EGFR", False),
        ("BRAF", "KRAS", False),
        ("MEK_ERK", "BRAF | KRAS", False),
        ("PI3K_AKT", "RTK_EGFR | KRAS", False),
        ("MTOR", "PI3K_AKT & !TP53", False),
        ("MYC", "(MEK_ERK | MTOR) & !TP53", False),
        ("CDK4_6", "(MEK_ERK | MYC) & !CDKN1A", False),
        ("RB1", "!CDK4_6", False),
        ("TP53", "!PI3K_AKT", False),
        ("CDKN1A", "TP53 & !MYC", False),
        ("BCL2", "PI3K_AKT & !TP53", False),
        ("Proliferation", "(!RB1 & MYC) | (CDK4_6 & MEK_ERK)", False),
        ("Apoptosis", "TP53 & !BCL2", False),
        ("Quiescence", "CDKN1A & RB1 & !Proliferation", False),
    )
    species = tuple(LogicalSpecies(id=nid, max_level=1, constant=is_in, name=nid) for nid, _, is_in in node_rules)
    rules = tuple((nid, expr) for nid, expr, _ in node_rules)
    return LogicalModelData(
        model_id="pancancer_signaling_15",
        species=species,
        boolean_rules=rules,
        source_path="<builtin-pancancer>",
    )


EXAMPLE_OMICS_COHORTS: dict[str, dict[str, Any]] = {
    "breast_hr_pos_her2_neg": {
        "id": "breast_hr_pos_her2_neg",
        "label": "HR+/HER2- Breast Cancer Organoid (CDK4/6i-resistant)",
        "network": "pancancer",
        "zscores": {"RTK_EGFR": 0.8, "PI3K_AKT": 2.1, "CDK4_6": 1.9, "MYC": 1.4, "BCL2": 1.2, "TP53": -0.7, "RB1": -1.1},
        "mutations": {"PI3K_AKT": "GoF", "CDK4_6": "GoF"},
    },
    "melanoma_braf_v600e": {
        "id": "melanoma_braf_v600e",
        "label": "Cutaneous Melanoma Patient (BRAF V600E + PTEN loss)",
        "network": "pancancer",
        "zscores": {"BRAF": 2.4, "MEK_ERK": 2.2, "PI3K_AKT": 1.6, "MYC": 1.3, "TP53": -0.3, "BCL2": 0.9},
        "mutations": {"BRAF": "GoF"},
    },
    "pdac_kras_g12d": {
        "id": "pdac_kras_g12d",
        "label": "PDAC Patient-Derived Organoid (KRAS G12D + TP53 LoF)",
        "network": "pancancer",
        "zscores": {"KRAS": 2.5, "MEK_ERK": 1.9, "MTOR": 1.6, "MYC": 2.0, "TP53": -2.4, "CDKN1A": -1.8},
        "mutations": {"KRAS": "GoF", "TP53": "LoF"},
    },
    "tp53_intact_responder": {
        "id": "tp53_intact_responder",
        "label": "TP53-Intact Sensitive Organoid (low RTK/PI3K)",
        "network": "pancancer",
        "zscores": {"RTK_EGFR": -1.2, "PI3K_AKT": -1.5, "TP53": 1.8, "CDKN1A": 1.5, "RB1": 1.4, "BCL2": -1.3},
        "mutations": {"RTK_EGFR": "LoF"},
    },
    "apl_ra_resistant": {
        "id": "apl_ra_resistant",
        "label": "APL Patient (PLZF::RARA, high EZH2/MYC)",
        "network": "apl",
        "zscores": {"EZH2": 2.1, "MYC": 1.8, "USP37": 1.4, "CDKN1A": -1.1, "SPI1": -0.9},
        "mutations": {"PLZF_RARA": "GoF"},
    },
}


def _parse_custom_omics_csv(csv_text: str) -> tuple[dict[str, float], dict[str, str]]:
    zscores: dict[str, float] = {}
    mutations: dict[str, str] = {}
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    for row in reader:
        gene = (row.get("gene") or row.get("node") or "").strip()
        if not gene:
            continue
        zraw = (row.get("zscore") or row.get("z") or "").strip()
        if zraw:
            try:
                zscores[gene] = float(zraw)
            except ValueError:
                pass
        mraw = (row.get("mutation") or row.get("mut") or "").strip()
        if mraw.lower() in ("gof", "oe", "gain", "1"):
            mutations[gene] = "GoF"
        elif mraw.lower() in ("lof", "ko", "loss", "0"):
            mutations[gene] = "LoF"
    return zscores, mutations


def _run_single_personalized_profile(
    profile_id: str,
    label: str,
    network_kind: str,
    zscores: dict[str, float],
    mutations: dict[str, str],
    *,
    rate_scale_k: float = 0.7,
    sample_count: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    be = PythonLogicalBackend()
    if network_kind == "apl":
        model = parse_sbml_qual(_resolve_apl_sbml())
        inputs = apl_background_inputs("PLZF::RARA", 2)
        base_init = apl_gmp_initial_state("PLZF::RARA", 2)
        outputs = APL_PHENOTYPE_OUTPUTS
    else:
        model = _build_pancancer_logical_model()
        inputs = {"RTK_EGFR": 1}
        base_init = {sp.id: 0 for sp in model.species}
        base_init["RTK_EGFR"] = 1
        outputs = ("Proliferation", "Apoptosis", "Quiescence")

    valid_ids = set(model.species_map.keys())
    rate_mults: dict[str, tuple[float, float]] = {}
    init_state = dict(base_init)
    perts: list[LogicalPerturbation] = []
    mapped_nodes: list[dict[str, Any]] = []

    for node, z in zscores.items():
        if node not in valid_ids:
            continue
        zc = max(-4.0, min(4.0, float(z)))
        u_rate = max(0.05, min(20.0, math.exp(rate_scale_k * zc)))
        d_rate = max(0.05, min(20.0, math.exp(-rate_scale_k * zc)))
        p_init = 1.0 / (1.0 + math.exp(-zc))
        rate_mults[node] = (u_rate, d_rate)
        if not model.species_map[node].constant:
            init_state[node] = 1 if p_init >= 0.5 else 0
        mapped_nodes.append({
            "node": node,
            "zscore": round(zc, 2),
            "rate_up": round(u_rate, 3),
            "rate_down": round(d_rate, 3),
            "init_prob": round(p_init, 3),
            "mutation": mutations.get(node, "none"),
        })

    for node, mtype in mutations.items():
        if node not in valid_ids:
            continue
        mode = "OE" if mtype.lower() in ("gof", "oe", "gain") else "KO"
        if model.species_map[node].constant:
            inputs[node] = 1 if mode == "OE" else 0
        else:
            perts.append(LogicalPerturbation(node=node, mode=mode))

    st = be.simulate_stochastic(
        model,
        inputs=inputs,
        perturbations=tuple(perts),
        initial_state=init_state,
        output_nodes=outputs,
        rate_multipliers=rate_mults or None,
        max_time=30.0,
        sample_count=sample_count,
        seed=seed,
    )
    node_p = st.node_prob_dict()
    if network_kind == "apl":
        fates = extract_apl_fate_probabilities(st)
        phenotypes = {
            "proliferation": round(float(node_p.get("E2F1", fates["proliferative"])), 4),
            "differentiation": round(float(node_p.get("SPI1", fates["differentiated"])), 4),
            "apoptosis": 0.0,
            "quiescence": round(float(fates["arrested"]), 4),
        }
    else:
        phenotypes = {
            "proliferation": round(float(node_p.get("Proliferation", 0.0)), 4),
            "apoptosis": round(float(node_p.get("Apoptosis", 0.0)), 4),
            "differentiation": 0.0,
            "quiescence": round(float(node_p.get("Quiescence", 0.0)), 4),
        }

    return {
        "profile_id": profile_id,
        "label": label,
        "network": model.model_id,
        "phenotypes": phenotypes,
        "mapped_nodes": mapped_nodes,
        "mutations_applied": [p.label() for p in perts],
    }


def run_omics_personalization(params: dict[str, Any]) -> dict[str, Any]:
    """Run PROFILE-style multi-omics logical-network personalization for a patient/organoid + cohort."""
    cohort_id = str(params.get("cohort") or "pdac_kras_g12d")
    rate_scale_k = max(0.1, min(2.0, float(params.get("rate_scale_k", 0.7))))
    sample_count = max(200, min(4000, int(params.get("sample_count", 800))))
    seed = int(params.get("seed", 42))

    custom_csv = params.get("custom_csv")
    custom_z = params.get("zscores")
    custom_mut = params.get("mutations")

    if custom_csv and str(custom_csv).strip():
        zscores, mutations = _parse_custom_omics_csv(str(custom_csv))
        net_kind = str(params.get("network") or "pancancer")
        selected = _run_single_personalized_profile(
            "custom_profile", "Custom Pasted Patient/Organoid Profile", net_kind,
            zscores, mutations, rate_scale_k=rate_scale_k, sample_count=sample_count, seed=seed,
        )
    elif isinstance(custom_z, dict) and custom_z:
        zscores = {str(k): float(v) for k, v in custom_z.items()}
        mutations = {str(k): str(v) for k, v in (custom_mut or {}).items()}
        net_kind = str(params.get("network") or "pancancer")
        selected = _run_single_personalized_profile(
            "custom_profile", str(params.get("label") or "Custom Patient/Organoid Profile"), net_kind,
            zscores, mutations, rate_scale_k=rate_scale_k, sample_count=sample_count, seed=seed,
        )
    else:
        if cohort_id not in EXAMPLE_OMICS_COHORTS:
            raise ValueError(f"Unknown cohort {cohort_id!r}; choose from {tuple(EXAMPLE_OMICS_COHORTS)}")
        c = EXAMPLE_OMICS_COHORTS[cohort_id]
        selected = _run_single_personalized_profile(
            c["id"], c["label"], c["network"], c["zscores"], c["mutations"],
            rate_scale_k=rate_scale_k, sample_count=sample_count, seed=seed,
        )

    # Also compute cohort comparison summary across built-in examples
    cohort_summary: list[dict[str, Any]] = []
    for idx, c in enumerate(EXAMPLE_OMICS_COHORTS.values()):
        res = _run_single_personalized_profile(
            c["id"], c["label"], c["network"], c["zscores"], c["mutations"],
            rate_scale_k=rate_scale_k, sample_count=min(sample_count, 500), seed=seed + 50 + idx,
        )
        cohort_summary.append({
            "id": c["id"],
            "label": c["label"],
            "network": res["network"],
            "phenotypes": res["phenotypes"],
        })

    return {
        "selected": selected,
        "cohort_comparison": cohort_summary,
        "available_cohorts": [{"id": c["id"], "label": c["label"]} for c in EXAMPLE_OMICS_COHORTS.values()],
        "method": "PROFILE-style mapping: rate_up = exp(k*z), rate_down = exp(-k*z), P(init=1) = sigmoid(z), somatic drivers clamped.",
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


# ---------------------------------------------------------------------------
# Feature 4: Adaptive Resistance & Single-Cell Plasticity Simulator
# ---------------------------------------------------------------------------


def run_plasticity_simulation(params: dict[str, Any]) -> dict[str, Any]:
    """Deterministic-seed Monte Carlo single-cell plasticity & adaptive resistance simulator.

    Simulates N single cells transitioning stochastically across 3 phenotypic states:
      0 = Proliferative / Drug-Sensitive
      1 = Slow-Cycling Drug-Tolerant Persister (DTP)
      2 = Rewired Adaptive Resistant (e.g., ERK reactivation / RTK bypass under RAF/MEK inhibition)
    with cell-to-cell log-normal signaling heterogeneity.
    """
    drug_id = str(params.get("drug") or "braf_inhibitor")
    if drug_id not in DRUG_PRESETS or drug_id == "none":
        drug_id = "braf_inhibitor"
    drug = DRUG_PRESETS[drug_id]

    n_cells = max(100, min(500, int(params.get("n_cells", 250))))
    conc_uM = max(0.0, float(params.get("concentration_uM", drug.ec50_matched_uM * 8.0)))
    horizon_days = max(14, min(120, int(params.get("horizon_days", 60))))
    plasticity_rate = max(0.005, min(0.5, float(params.get("plasticity_rate", 0.08))))
    noise_sigma = max(0.05, min(1.2, float(params.get("noise_sigma", 0.45))))
    seed = int(params.get("seed", 42))

    rng = np.random.default_rng(seed)
    # Initial cell states: 93% Sensitive, 6% DTP, 1% pre-existing Adapted
    states = rng.choice([0, 1, 2], size=n_cells, p=[0.93, 0.06, 0.01])
    # Per-cell intrinsic signaling/tolerance factor (log-normal)
    cell_tol = rng.lognormal(mean=0.0, sigma=noise_sigma, size=n_cells)

    ec50_base = max(1e-4, drug.ec50_matched_uM)
    h = drug.hill
    dt = 0.5
    n_steps = int(horizon_days / dt)

    days: list[float] = []
    frac_sens: list[float] = []
    frac_dtp: list[float] = []
    frac_adapt: list[float] = []
    rel_pop: list[float] = []
    entropy_series: list[float] = []

    pop_scale = 1.0
    nadir_pop = 1.0
    nadir_step = 0
    snap_baseline = cell_tol.copy()
    snap_nadir = cell_tol.copy()
    escape_day: float | None = None

    for step in range(n_steps + 1):
        cur_day = step * dt
        p0 = float(np.mean(states == 0))
        p1 = float(np.mean(states == 1))
        p2 = float(np.mean(states == 2))
        if step % 2 == 0:
            days.append(round(cur_day, 1))
            frac_sens.append(round(p0, 4))
            frac_dtp.append(round(p1, 4))
            frac_adapt.append(round(p2, 4))
            rel_pop.append(round(pop_scale, 4))
            ent = -sum(p * math.log2(p) for p in (p0, p1, p2) if p > 1e-9)
            entropy_series.append(round(ent, 4))

        if pop_scale < nadir_pop:
            nadir_pop = pop_scale
            nadir_step = step
            snap_nadir = (cell_tol * np.where(states == 0, 0.4, np.where(states == 1, 1.4, 3.2))).copy()
        if escape_day is None and step > 6 and p2 >= 0.5:
            escape_day = cur_day

        if step == n_steps:
            break

        # Effective drug pressure per cell (modulated by cell_tol)
        eff_ec50 = ec50_base * cell_tol * np.where(states == 0, 1.0, np.where(states == 1, 6.0, 28.0))
        drug_occ = (conc_uM**h) / (eff_ec50**h + conc_uM**h) if conc_uM > 0 else np.zeros(n_cells)

        # State-specific net growth/death rates (per day)
        div_rate = np.where(states == 0, 0.14, np.where(states == 1, 0.015, 0.10))
        death_rate = np.where(states == 0, 0.32 * drug_occ, np.where(states == 1, 0.03 * drug_occ, 0.04 * drug_occ))
        net_growth = float(np.mean(div_rate - death_rate))
        pop_scale = max(0.02, min(15.0, pop_scale * math.exp(net_growth * dt)))

        # Stochastic state transitions (drug-induced plasticity S -> DTP -> Adapted)
        u = rng.random(n_cells)
        p_s_to_dtp = np.clip(plasticity_rate * (0.15 + 1.8 * drug_occ) * dt, 0.0, 0.5)
        p_dtp_to_adapt = np.clip(0.55 * plasticity_rate * (0.1 + 1.5 * drug_occ) * dt, 0.0, 0.4)
        p_dtp_to_s = np.clip(0.04 * (1.0 - drug_occ) * dt, 0.0, 0.3)

        new_states = states.copy()
        # Sensitive -> DTP
        mask_s = (states == 0) & (u < p_s_to_dtp)
        new_states[mask_s] = 1
        # DTP -> Adapted or revert to Sensitive if drug low
        mask_d_a = (states == 1) & (u < p_dtp_to_adapt)
        mask_d_s = (states == 1) & (~mask_d_a) & (u < p_dtp_to_adapt + p_dtp_to_s)
        new_states[mask_d_a] = 2
        new_states[mask_d_s] = 0

        # Moran-like fitness resampling: dead cells replaced proportionally to division fitness
        die_mask = rng.random(n_cells) < np.clip(death_rate * dt, 0.0, 0.6)
        n_dead = int(np.sum(die_mask))
        if 0 < n_dead < n_cells:
            alive_idx = np.flatnonzero(~die_mask)
            weights = div_rate[alive_idx] + 0.01
            weights = weights / np.sum(weights)
            parents = rng.choice(alive_idx, size=n_dead, p=weights)
            new_states[die_mask] = new_states[parents]
            # Inherit tolerance with mild epigenetic drift
            cell_tol[die_mask] = np.clip(
                cell_tol[parents] * rng.lognormal(0.0, 0.12 * noise_sigma, size=n_dead),
                0.15,
                25.0,
            )
        states = new_states

    snap_rebound = cell_tol * np.where(states == 0, 0.4, np.where(states == 1, 1.4, 3.2))

    # Build shared log10 signaling/tolerance histogram bins for baseline, nadir, rebound
    all_log = np.log10(np.clip(np.concatenate([snap_baseline, snap_nadir, snap_rebound]), 0.05, 50.0))
    bmin, bmax = float(np.percentile(all_log, 1)), float(np.percentile(all_log, 99))
    if bmax <= bmin + 0.2:
        bmax = bmin + 1.0
    edges = np.linspace(bmin, bmax, 13)

    def _hist(arr: np.ndarray) -> list[float]:
        cnt, _ = np.histogram(np.log10(np.clip(arr, 0.05, 50.0)), bins=edges)
        tot = max(1, int(np.sum(cnt)))
        return [round(float(c) / tot, 4) for c in cnt]

    # Naive vs Adapted dose-response curves
    dr_concs = [round(float(x), 5) for x in np.geomspace(ec50_base * 0.05, ec50_base * 200.0, 14)]
    naive_viab = [round(float(1.0 - 0.92 * (c**h) / (ec50_base**h + c**h)), 4) for c in dr_concs]
    adapted_ec50 = ec50_base * (1.0 + 18.0 * frac_adapt[-1] + 4.0 * frac_dtp[-1])
    adapted_emax = max(0.30, 0.92 - 0.48 * frac_adapt[-1])
    adapted_viab = [round(float(1.0 - adapted_emax * (c**h) / (adapted_ec50**h + c**h)), 4) for c in dr_concs]

    final_cv = float(np.std(snap_rebound) / max(1e-6, float(np.mean(snap_rebound))))

    return {
        "drug": {"id": drug.id, "label": drug.label, "concentration_uM": round(conc_uM, 4), "base_ec50_uM": drug.ec50_matched_uM},
        "n_cells": n_cells,
        "horizon_days": horizon_days,
        "seed": seed,
        "trajectories": {
            "days": days,
            "sensitive_fraction": frac_sens,
            "dtp_fraction": frac_dtp,
            "adapted_fraction": frac_adapt,
            "relative_population": rel_pop,
            "shannon_entropy": entropy_series,
        },
        "histograms": {
            "bin_centers_log10": [round(float(0.5 * (edges[i] + edges[i + 1])), 3) for i in range(len(edges) - 1)],
            "baseline": _hist(snap_baseline),
            "nadir": _hist(snap_nadir),
            "rebound": _hist(snap_rebound),
            "nadir_day": round(nadir_step * dt, 1),
        },
        "dose_response": {
            "concentrations_uM": dr_concs,
            "naive_viability": naive_viab,
            "adapted_viability": adapted_viab,
            "naive_ic50_uM": round(ec50_base, 4),
            "adapted_ic50_uM": round(adapted_ec50, 4),
            "ic50_fold_shift": round(adapted_ec50 / ec50_base, 2),
            "naive_emax": 0.92,
            "adapted_emax": round(adapted_emax, 3),
        },
        "summary": {
            "persister_escape_day": escape_day,
            "final_sensitive_pct": round(frac_sens[-1] * 100.0, 1),
            "final_dtp_pct": round(frac_dtp[-1] * 100.0, 1),
            "final_adapted_pct": round(frac_adapt[-1] * 100.0, 1),
            "peak_shannon_entropy": round(max(entropy_series), 3),
            "final_cv_heterogeneity": round(final_cv, 3),
        },
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


# ---------------------------------------------------------------------------
# Feature 5A: Cross-Scale ddG -> Phenotype Uncertainty Propagation
# ---------------------------------------------------------------------------


def run_ddg_phenotype_propagation(params: dict[str, Any]) -> dict[str, Any]:
    """Propagate binding/stability ddG +/- sigma (kcal/mol) via Boltzmann factor into:
    1) Organism ODE PK/PD tumor volume trajectories & RECIST category probabilities
    2) Cell-scale APL logical-network fate probabilities (median, 5th-95th, IQR)
    """
    ddg_mean = float(params.get("ddg_kcal", 1.5))
    ddg_sigma = max(0.0, min(4.0, float(params.get("ddg_sigma", 0.6))))
    n_draws = max(20, min(200, int(params.get("n_draws", 80))))
    temperature_k = max(273.15, min(330.0, float(params.get("temperature_k", 310.0))))
    rt_kcal = 0.00198720425864083 * temperature_k
    seed = int(params.get("seed", 42))

    cancer_id = str(params.get("cancer") or "nsclc_egfr")
    drug_id = str(params.get("drug") or "egfr_tki")
    if cancer_id not in CANCER_PRESETS:
        cancer_id = "nsclc_egfr"
    if drug_id not in DRUG_PRESETS or drug_id == "none":
        drug_id = "egfr_tki"
    species = str(params.get("species") or "human").lower()
    horizon_days = max(15.0, min(180.0, float(params.get("horizon_days", 60.0))))
    logical_node = str(params.get("logical_node") or "EZH2")
    include_logical = bool(params.get("include_logical", True))

    rng = np.random.default_rng(seed)
    ddg_draws = rng.normal(ddg_mean, ddg_sigma, size=n_draws) if ddg_sigma > 0 else np.full(n_draws, ddg_mean)
    # Clamp extreme tails to avoid numeric overflow while keeping full physical range
    kd_ratios = np.exp(np.clip(ddg_draws / rt_kcal, -12.0, 12.0))

    drug = DRUG_PRESETS[drug_id]
    dose = float(params.get("dose_mg_kg", drug.default_dose_mg_kg))

    traj_list: list[list[float]] = []
    days_ref: list[float] = []
    nadirs: list[float] = []
    pfs_days: list[float] = []
    recist_counts: dict[str, int] = {"CR": 0, "PR": 0, "SD": 0, "PD": 0}

    for kdr in kd_ratios:
        sim = _fast_ode_tumor_response(
            cancer_id,
            [(drug, dose, float(kdr))],
            species=species,
            horizon_days=horizon_days,
        )
        if not days_ref:
            days_ref = sim["days"]
        traj_list.append(sim["volumes"])
        nadirs.append(sim["nadir_volume_mm3"])
        pfs_days.append(sim["pfs_day"])
        recist_counts[sim["recist"]] = recist_counts.get(sim["recist"], 0) + 1

    arr = np.asarray(traj_list, dtype=float)
    q05 = np.percentile(arr, 5, axis=0)
    q25 = np.percentile(arr, 25, axis=0)
    q50 = np.percentile(arr, 50, axis=0)
    q75 = np.percentile(arr, 75, axis=0)
    q95 = np.percentile(arr, 95, axis=0)

    recist_probs = {k: round(v / n_draws, 4) for k, v in recist_counts.items()}

    # Cell-scale logical-network uncertainty propagation (subset of draws for speed)
    logical_out: dict[str, Any] | None = None
    if include_logical:
        model = parse_sbml_qual(_resolve_apl_sbml())
        if logical_node not in model.species_map:
            logical_node = "EZH2"
        be = PythonLogicalBackend()
        inp = apl_background_inputs("PLZF::RARA", 2)
        init = apl_gmp_initial_state("PLZF::RARA", 2)
        n_log = min(n_draws, 24)
        prolif_s: list[float] = []
        diff_s: list[float] = []
        arr_s: list[float] = []
        for idx in range(n_log):
            # Map ddG into target node activity multiplier alpha = 1 / (1 + Kd_ratio * 0.25)
            kdr = float(kd_ratios[idx])
            alpha = max(0.02, min(5.0, 1.0 / (0.2 + 0.8 * kdr)))
            rm = {logical_node: (alpha, 1.0 / alpha)}
            st = be.simulate_stochastic(
                model, inputs=inp, initial_state=init, output_nodes=APL_PHENOTYPE_OUTPUTS,
                rate_multipliers=rm, max_time=30.0, sample_count=400, seed=seed + 500 + idx,
            )
            fates = extract_apl_fate_probabilities(st)
            prolif_s.append(fates["proliferative"])
            diff_s.append(fates["differentiated"])
            arr_s.append(fates["arrested"])

        def _bands(vals: list[float]) -> dict[str, float]:
            a = np.asarray(vals, dtype=float)
            return {
                "p05": round(float(np.percentile(a, 5)), 4),
                "p25": round(float(np.percentile(a, 25)), 4),
                "median": round(float(np.percentile(a, 50)), 4),
                "p75": round(float(np.percentile(a, 75)), 4),
                "p95": round(float(np.percentile(a, 95)), 4),
            }

        logical_out = {
            "model_id": model.model_id,
            "target_node": logical_node,
            "background": "PLZF::RARA",
            "ra_dose": 2,
            "n_draws": n_log,
            "proliferative": _bands(prolif_s),
            "differentiated": _bands(diff_s),
            "arrested": _bands(arr_s),
        }

    return {
        "input": {
            "ddg_kcal": ddg_mean,
            "ddg_sigma": ddg_sigma,
            "temperature_k": temperature_k,
            "rt_kcal": round(rt_kcal, 5),
            "n_draws": n_draws,
            "cancer": cancer_id,
            "drug": drug_id,
            "species": species,
            "dose_mg_kg": dose,
        },
        "boltzmann_kd_ratio": {
            "p05": round(float(np.percentile(kd_ratios, 5)), 3),
            "median": round(float(np.percentile(kd_ratios, 50)), 3),
            "p95": round(float(np.percentile(kd_ratios, 95)), 3),
        },
        "organism_pkpd": {
            "days": days_ref,
            "volume_p05": [round(float(x), 2) for x in q05],
            "volume_p25": [round(float(x), 2) for x in q25],
            "volume_median": [round(float(x), 2) for x in q50],
            "volume_p75": [round(float(x), 2) for x in q75],
            "volume_p95": [round(float(x), 2) for x in q95],
            "nadir_median_mm3": round(float(np.median(nadirs)), 2),
            "nadir_iqr_mm3": [round(float(np.percentile(nadirs, 25)), 2), round(float(np.percentile(nadirs, 75)), 2)],
            "pfs_median_day": round(float(np.median(pfs_days)), 1),
            "recist_probabilities": recist_probs,
        },
        "logical_network": logical_out,
        "caveat": RESEARCH_SCOPE_CAVEAT,
    }


__all__ = [
    "CURATED_SL_PANEL",
    "EXAMPLE_OMICS_COHORTS",
    "MUTATION_FAMILIES",
    "RESEARCH_SCOPE_CAVEAT",
    "RT_310K_KCAL",
    "compute_drug_synergy_matrix",
    "run_ddg_phenotype_propagation",
    "run_mutation_family_sweep",
    "run_omics_personalization",
    "run_plasticity_simulation",
    "run_synthetic_lethality_scan",
    "simulate_oncology",
]
