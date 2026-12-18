"""Multi-protein assembly representation, PDB/mmCIF loading, mutations, and membrane spec.

Provides a lightweight, pickle-free data model for multi-chain protein complexes
and transmembrane assemblies at the coarse-grained (C-alpha) level. All
dataclasses live at module top level inside fabricabio.features.assembly so
DiskCache can serialize them safely without pickle.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..engine import Feature, Result

THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Wimley & White (1996) Nature Structural Biology 3:842-848, Table 2:
# Whole-residue water-to-octanol transfer free energies (kcal/mol).
# Negative values favor the hydrophobic bilayer core; positive values favor water.
WIMLEY_WHITE_OCTANOL_KCAL_MOL: dict[str, float] = {
    "W": -2.09,
    "F": -1.71,
    "L": -1.25,
    "I": -1.12,
    "Y": -0.71,
    "M": -0.67,
    "V": -0.46,
    "C": -0.02,
    "H": 0.11,
    "P": 0.14,
    "T": 0.25,
    "S": 0.46,
    "A": 0.50,
    "Q": 0.77,
    "N": 0.85,
    "G": 1.15,
    "R": 1.81,
    "K": 2.80,
    "E": 3.63,
    "D": 3.64,
}

# Kyte & Doolittle (1982) J. Mol. Biol. 157:105-132 hydropathy index.
KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

# Formal residue charges at pH 7.0.
FORMAL_CHARGE_PH7: dict[str, float] = {
    "D": -1.0,
    "E": -1.0,
    "K": 1.0,
    "R": 1.0,
    "H": 0.1,
}

# Average residue molecular weights (Da) for C-alpha bead masses.
RESIDUE_MASS_DA: dict[str, float] = {
    "A": 71.08,
    "R": 156.19,
    "N": 114.10,
    "D": 115.09,
    "C": 103.14,
    "Q": 128.13,
    "E": 129.12,
    "G": 57.05,
    "H": 137.14,
    "I": 113.16,
    "L": 113.16,
    "K": 128.17,
    "M": 131.20,
    "F": 147.18,
    "P": 97.12,
    "S": 87.08,
    "T": 101.10,
    "W": 186.21,
    "Y": 163.18,
    "V": 99.13,
}

_MUTATION_RE = re.compile(r"^([A-Za-z0-9_]+):([A-Za-z])(-?\d+)([A-Za-z])$")


@dataclass(frozen=True)
class ChainData:
    """Single polypeptide chain at C-alpha resolution."""

    chain_id: str
    sequence: str
    residue_numbers: tuple[int, ...]
    ca_angstrom: np.ndarray

    def __post_init__(self) -> None:
        if not self.chain_id:
            raise ValueError("chain_id must be non-empty")
        n = len(self.sequence)
        if n == 0:
            raise ValueError(f"chain {self.chain_id!r} has an empty sequence")
        if len(self.residue_numbers) != n:
            raise ValueError(
                f"chain {self.chain_id!r}: residue_numbers length ({len(self.residue_numbers)}) "
                f"!= sequence length ({n})"
            )
        coords = np.asarray(self.ca_angstrom, dtype=np.float64)
        if coords.shape != (n, 3):
            raise ValueError(
                f"chain {self.chain_id!r}: ca_angstrom shape {coords.shape} != ({n}, 3)"
            )
        if not np.all(np.isfinite(coords)):
            raise ValueError(f"chain {self.chain_id!r}: ca_angstrom contains non-finite values")
        object.__setattr__(self, "ca_angstrom", coords)

    @property
    def n_residues(self) -> int:
        return len(self.sequence)


@dataclass(frozen=True)
class InterfaceContact:
    """An inter-chain C-alpha contact pair in the reference assembly."""

    chain_a: str
    index_a: int
    resseq_a: int
    chain_b: str
    index_b: int
    resseq_b: int
    global_a: int
    global_b: int
    distance_angstrom: float


@dataclass(frozen=True)
class AssemblyMutation:
    """Chain-targeted single-point substitution keyed by PDB residue number.

    String format: "<chain_id>:<WT><resseq><MUT>", e.g. "A:G83I".
    """

    chain_id: str
    wild_type: str
    resseq: int
    mutant: str

    def __post_init__(self) -> None:
        wt = self.wild_type.upper()
        mut = self.mutant.upper()
        if wt not in VALID_AA or mut not in VALID_AA:
            raise ValueError(f"invalid amino acid in mutation {self.label!r}")
        if wt == mut:
            raise ValueError(f"synonymous mutation {self.label!r} is not allowed")
        object.__setattr__(self, "wild_type", wt)
        object.__setattr__(self, "mutant", mut)

    @property
    def label(self) -> str:
        return f"{self.chain_id}:{self.wild_type}{self.resseq}{self.mutant}"

    @classmethod
    def parse(cls, spec: str | AssemblyMutation) -> AssemblyMutation:
        if isinstance(spec, cls):
            return spec
        match = _MUTATION_RE.match(spec.strip())
        if not match:
            raise ValueError(
                f"invalid assembly mutation {spec!r}; expected format '<chain>:<WT><resseq><MUT>' "
                "such as 'A:G83I'"
            )
        chain_id, wt, resseq_str, mut = match.groups()
        return cls(
            chain_id=chain_id,
            wild_type=wt.upper(),
            resseq=int(resseq_str),
            mutant=mut.upper(),
        )


@dataclass(frozen=True)
class MembraneSpec:
    """Implicit lipid bilayer slab oriented with its normal along the z-axis.

    The hydrophobic core spans |z - z_center_angstrom| <= half_thickness_angstrom,
    with a smooth sigmoidal transition of width transition_width_angstrom into
    bulk aqueous solvent.
    """

    half_thickness_angstrom: float = 15.0
    transition_width_angstrom: float = 2.5
    z_center_angstrom: float = 0.0
    auto_center: bool = True
    auto_orient: bool = False
    energy_scale: float = 1.0

    def validate(self) -> None:
        if self.half_thickness_angstrom <= 0:
            raise ValueError("half_thickness_angstrom must be positive")
        if self.transition_width_angstrom <= 0:
            raise ValueError("transition_width_angstrom must be positive")
        if self.energy_scale < 0:
            raise ValueError("energy_scale must be non-negative")

    def to_params(self) -> dict[str, Any]:
        return {
            "half_thickness_angstrom": float(self.half_thickness_angstrom),
            "transition_width_angstrom": float(self.transition_width_angstrom),
            "z_center_angstrom": float(self.z_center_angstrom),
            "auto_center": bool(self.auto_center),
            "auto_orient": bool(self.auto_orient),
            "energy_scale": float(self.energy_scale),
        }


@dataclass(frozen=True)
class AssemblyData:
    """Multi-chain protein assembly at C-alpha resolution."""

    name: str
    chains: tuple[ChainData, ...]
    interface_cutoff_angstrom: float = 8.0
    interface_contacts: tuple[InterfaceContact, ...] = ()
    mutations: tuple[AssemblyMutation, ...] = ()
    membrane: MembraneSpec | None = None

    def __post_init__(self) -> None:
        if not self.chains:
            raise ValueError("AssemblyData requires at least one chain")
        ids = [c.chain_id for c in self.chains]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate chain IDs in assembly: {ids}")
        if self.interface_cutoff_angstrom <= 0:
            raise ValueError("interface_cutoff_angstrom must be positive")
        if self.membrane is not None:
            self.membrane.validate()

    @property
    def chain_ids(self) -> tuple[str, ...]:
        return tuple(c.chain_id for c in self.chains)

    @property
    def n_chains(self) -> int:
        return len(self.chains)

    @property
    def n_residues(self) -> int:
        return sum(c.n_residues for c in self.chains)

    @property
    def sequence(self) -> str:
        return "".join(c.sequence for c in self.chains)

    @property
    def ca_angstrom(self) -> np.ndarray:
        return np.vstack([c.ca_angstrom for c in self.chains])

    @property
    def chain_slices(self) -> dict[str, tuple[int, int]]:
        slices: dict[str, tuple[int, int]] = {}
        offset = 0
        for c in self.chains:
            slices[c.chain_id] = (offset, offset + c.n_residues)
            offset += c.n_residues
        return slices

    @property
    def chain_of_residue(self) -> tuple[str, ...]:
        out: list[str] = []
        for c in self.chains:
            out.extend([c.chain_id] * c.n_residues)
        return tuple(out)

    @property
    def stoichiometry(self) -> dict[str, int]:
        """Count of chains sharing each unique sequence, keyed by first chain ID."""
        seq_to_label: dict[str, str] = {}
        counts: dict[str, int] = {}
        for c in self.chains:
            if c.sequence not in seq_to_label:
                seq_to_label[c.sequence] = c.chain_id
                counts[c.chain_id] = 1
            else:
                counts[seq_to_label[c.sequence]] += 1
        return counts

    def get_chain(self, chain_id: str) -> ChainData:
        for c in self.chains:
            if c.chain_id == chain_id:
                return c
        raise KeyError(f"chain {chain_id!r} not found in assembly {self.name!r}")

    def with_mutations(self, mutations: Sequence[AssemblyMutation | str]) -> AssemblyData:
        """Return a new AssemblyData with chain-targeted point mutations applied."""
        parsed = tuple(AssemblyMutation.parse(m) for m in mutations)
        if not parsed:
            return self
        by_chain: dict[str, list[AssemblyMutation]] = {}
        for m in parsed:
            by_chain.setdefault(m.chain_id, []).append(m)

        new_chains: list[ChainData] = []
        known_ids = set(self.chain_ids)
        unknown = set(by_chain) - known_ids
        if unknown:
            raise KeyError(f"mutations reference unknown chain(s): {sorted(unknown)}")

        for chain in self.chains:
            muts = by_chain.get(chain.chain_id)
            if not muts:
                new_chains.append(chain)
                continue
            seq_chars = list(chain.sequence)
            resseq_to_idx = {r: idx for idx, r in enumerate(chain.residue_numbers)}
            for m in muts:
                if m.resseq not in resseq_to_idx:
                    raise KeyError(
                        f"chain {chain.chain_id!r} has no residue number {m.resseq}"
                    )
                idx = resseq_to_idx[m.resseq]
                actual = seq_chars[idx]
                if actual != m.wild_type:
                    raise ValueError(
                        f"mutation {m.label} expects {m.wild_type} at {chain.chain_id}:{m.resseq}, "
                        f"found {actual}"
                    )
                seq_chars[idx] = m.mutant
            new_chains.append(replace(chain, sequence="".join(seq_chars)))

        return replace(
            self,
            chains=tuple(new_chains),
            mutations=self.mutations + parsed,
        )

    def oriented_for_membrane(self, membrane: MembraneSpec) -> AssemblyData:
        """Orient and/or center the assembly for an implicit z-normal bilayer.

        When membrane.auto_orient is True, rotates the assembly so its principal
        axis (computed over hydrophobic residues with Wimley-White transfer energy
        < 0 if at least 6 exist, otherwise all residues) aligns with +z. When
        membrane.auto_center is True, shifts z so the hydrophobic (or overall)
        centroid sits at membrane.z_center_angstrom.
        """
        membrane.validate()
        coords = self.ca_angstrom.copy()
        hydrophobic_mask = np.array(
            [WIMLEY_WHITE_OCTANOL_KCAL_MOL.get(aa, 0.0) < 0.0 for aa in self.sequence],
            dtype=bool,
        )
        ref_mask = (
            hydrophobic_mask
            if int(hydrophobic_mask.sum()) >= 6
            else np.ones(len(coords), dtype=bool)
        )

        if membrane.auto_orient:
            ref_coords = coords[ref_mask]
            center = ref_coords.mean(axis=0)
            _, _, vt = np.linalg.svd(ref_coords - center, full_matrices=False)
            axis = vt[0]
            if axis[2] < 0:
                axis = -axis
            rot = _rotation_aligning_to_z(axis)
            coords = (coords - center) @ rot.T + center

        if membrane.auto_center:
            z_shift = membrane.z_center_angstrom - float(coords[ref_mask, 2].mean())
            coords[:, 2] += z_shift

        new_chains: list[ChainData] = []
        offset = 0
        for c in self.chains:
            n = c.n_residues
            new_chains.append(replace(c, ca_angstrom=coords[offset : offset + n]))
            offset += n

        contacts = detect_interface_contacts(
            new_chains, cutoff_angstrom=self.interface_cutoff_angstrom
        )
        return replace(
            self, chains=tuple(new_chains), interface_contacts=contacts, membrane=membrane
        )


def _rotation_aligning_to_z(axis: np.ndarray) -> np.ndarray:
    """Proper 3x3 rotation matrix mapping unit vector axis onto (0, 0, 1)."""
    u = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = u / norm
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(u, target), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    v = np.cross(u, target)
    s = float(np.linalg.norm(v))
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / (s * s))


def detect_interface_contacts(
    chains: Sequence[ChainData], cutoff_angstrom: float = 8.0
) -> tuple[InterfaceContact, ...]:
    """Find all inter-chain C-alpha pairs within cutoff_angstrom."""
    if cutoff_angstrom <= 0:
        raise ValueError("cutoff_angstrom must be positive")
    offsets: list[int] = []
    running = 0
    for c in chains:
        offsets.append(running)
        running += c.n_residues

    contacts: list[InterfaceContact] = []
    for i in range(len(chains)):
        ca_i = chains[i].ca_angstrom
        for j in range(i + 1, len(chains)):
            ca_j = chains[j].ca_angstrom
            dists = np.linalg.norm(ca_i[:, None, :] - ca_j[None, :, :], axis=-1)
            ia_arr, ib_arr = np.where(dists <= cutoff_angstrom)
            for ia, ib in zip(ia_arr.tolist(), ib_arr.tolist(), strict=True):
                contacts.append(
                    InterfaceContact(
                        chain_a=chains[i].chain_id,
                        index_a=ia,
                        resseq_a=chains[i].residue_numbers[ia],
                        chain_b=chains[j].chain_id,
                        index_b=ib,
                        resseq_b=chains[j].residue_numbers[ib],
                        global_a=offsets[i] + ia,
                        global_b=offsets[j] + ib,
                        distance_angstrom=float(dists[ia, ib]),
                    )
                )
    return tuple(contacts)


def parse_pdb_assembly(
    pdb_text: str,
    *,
    name: str = "assembly",
    chains: Sequence[str] | None = None,
    model_index: int = 0,
    interface_cutoff_angstrom: float = 8.0,
    membrane: MembraneSpec | None = None,
) -> AssemblyData:
    """Parse a multi-chain PDB string into an AssemblyData at C-alpha resolution."""
    wanted = set(chains) if chains is not None else None
    raw_chains: dict[str, list[tuple[int, str, tuple[float, float, float]]]] = {}
    seen_res: set[tuple[str, int, str]] = set()

    current_model = -1
    saw_model = False
    in_target_model = True

    for line in pdb_text.splitlines():
        record = line[:6]
        if record == "MODEL ":
            saw_model = True
            current_model += 1
            in_target_model = current_model == model_index
            continue
        if record == "ENDMDL":
            if saw_model and current_model == model_index:
                break
            in_target_model = False
            continue
        if not in_target_model:
            continue
        if record != "ATOM  ":
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        altloc = line[16]
        if altloc not in (" ", "A", "1"):
            continue
        chain_id = line[21].strip() or "A"
        if wanted is not None and chain_id not in wanted:
            continue
        resname = line[17:20].strip().upper()
        aa = THREE_TO_ONE.get(resname)
        if aa is None:
            continue
        resseq = int(line[22:26])
        icode = line[26]
        key = (chain_id, resseq, icode)
        if key in seen_res:
            continue
        seen_res.add(key)
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        raw_chains.setdefault(chain_id, []).append((resseq, aa, (x, y, z)))

    if not raw_chains:
        raise ValueError(f"no C-alpha atoms found for assembly {name!r}")

    ordered_ids = list(chains) if chains is not None else list(raw_chains.keys())
    chain_objs: list[ChainData] = []
    for cid in ordered_ids:
        entries = raw_chains.get(cid)
        if not entries:
            raise ValueError(f"requested chain {cid!r} not found in PDB for {name!r}")
        resnums = tuple(r for r, _, _ in entries)
        seq = "".join(aa for _, aa, _ in entries)
        coords = np.array([xyz for _, _, xyz in entries], dtype=np.float64)
        chain_objs.append(
            ChainData(chain_id=cid, sequence=seq, residue_numbers=resnums, ca_angstrom=coords)
        )

    contacts = detect_interface_contacts(chain_objs, cutoff_angstrom=interface_cutoff_angstrom)
    assembly = AssemblyData(
        name=name,
        chains=tuple(chain_objs),
        interface_cutoff_angstrom=interface_cutoff_angstrom,
        interface_contacts=contacts,
        membrane=membrane,
    )
    if membrane is not None and (membrane.auto_orient or membrane.auto_center):
        assembly = assembly.oriented_for_membrane(membrane)
    return assembly


def parse_mmcif_assembly(
    cif_text: str,
    *,
    name: str = "assembly",
    chains: Sequence[str] | None = None,
    model_index: int = 0,
    interface_cutoff_angstrom: float = 8.0,
    membrane: MembraneSpec | None = None,
) -> AssemblyData:
    """Parse a multi-chain mmCIF string into an AssemblyData at C-alpha resolution."""
    wanted = set(chains) if chains is not None else None
    lines = cif_text.splitlines()
    columns: list[str] = []
    in_atom_site = False
    raw_chains: dict[str, list[tuple[int, str, tuple[float, float, float]]]] = {}
    seen_res: set[tuple[str, int, str]] = set()
    target_model = str(model_index + 1)

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped == "loop_":
            cols: list[str] = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if cols and cols[0].startswith("_atom_site."):
                columns = cols
                in_atom_site = True
                i = j
                continue
        if in_atom_site:
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith("loop_")
                or stripped.startswith("_")
            ):
                in_atom_site = False
                i += 1
                continue
            tokens = stripped.split()
            if len(tokens) < len(columns):
                i += 1
                continue
            row = dict(zip(columns, tokens, strict=False))
            if row.get("_atom_site.group_PDB") != "ATOM":
                i += 1
                continue
            atom_name = row.get("_atom_site.label_atom_id", "").strip("'\"")
            if atom_name != "CA":
                i += 1
                continue
            model_num = row.get("_atom_site.pdbx_PDB_model_num", "1")
            if model_num != target_model:
                i += 1
                continue
            altloc = row.get("_atom_site.label_alt_id", ".")
            if altloc not in (".", "?", "A", "1"):
                i += 1
                continue
            chain_id = (
                row.get("_atom_site.auth_asym_id") or row.get("_atom_site.label_asym_id") or "A"
            )
            if wanted is not None and chain_id not in wanted:
                i += 1
                continue
            resname = (
                row.get("_atom_site.label_comp_id") or row.get("_atom_site.auth_comp_id") or ""
            ).upper()
            aa = THREE_TO_ONE.get(resname)
            if aa is None:
                i += 1
                continue
            resseq_raw = row.get("_atom_site.auth_seq_id") or row.get("_atom_site.label_seq_id")
            if resseq_raw in (None, ".", "?"):
                i += 1
                continue
            resseq = int(resseq_raw)
            icode = row.get("_atom_site.pdbx_PDB_ins_code", ".")
            key = (chain_id, resseq, icode)
            if key in seen_res:
                i += 1
                continue
            seen_res.add(key)
            x = float(row["_atom_site.Cartn_x"])
            y = float(row["_atom_site.Cartn_y"])
            z = float(row["_atom_site.Cartn_z"])
            raw_chains.setdefault(chain_id, []).append((resseq, aa, (x, y, z)))
        i += 1

    if not raw_chains:
        raise ValueError(f"no C-alpha atoms found in mmCIF for assembly {name!r}")

    ordered_ids = list(chains) if chains is not None else list(raw_chains.keys())
    chain_objs: list[ChainData] = []
    for cid in ordered_ids:
        entries = raw_chains.get(cid)
        if not entries:
            raise ValueError(f"requested chain {cid!r} not found in mmCIF for {name!r}")
        chain_objs.append(
            ChainData(
                chain_id=cid,
                sequence="".join(aa for _, aa, _ in entries),
                residue_numbers=tuple(r for r, _, _ in entries),
                ca_angstrom=np.array([xyz for _, _, xyz in entries], dtype=np.float64),
            )
        )

    contacts = detect_interface_contacts(chain_objs, cutoff_angstrom=interface_cutoff_angstrom)
    assembly = AssemblyData(
        name=name,
        chains=tuple(chain_objs),
        interface_cutoff_angstrom=interface_cutoff_angstrom,
        interface_contacts=contacts,
        membrane=membrane,
    )
    if membrane is not None and (membrane.auto_orient or membrane.auto_center):
        assembly = assembly.oriented_for_membrane(membrane)
    return assembly


def load_assembly(
    source: str | Path,
    *,
    name: str | None = None,
    chains: Sequence[str] | None = None,
    model_index: int = 0,
    interface_cutoff_angstrom: float = 8.0,
    membrane: MembraneSpec | None = None,
) -> AssemblyData:
    """Load an assembly from a PDB/mmCIF path or raw PDB/mmCIF text."""
    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).exists()
    ):
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        label = name or path.stem
        is_cif = path.suffix.lower() in (".cif", ".mmcif") or "_atom_site." in text[:4000]
    else:
        text = str(source)
        label = name or "assembly"
        is_cif = "_atom_site." in text[:4000]

    if is_cif:
        return parse_mmcif_assembly(
            text,
            name=label,
            chains=chains,
            model_index=model_index,
            interface_cutoff_angstrom=interface_cutoff_angstrom,
            membrane=membrane,
        )
    return parse_pdb_assembly(
        text,
        name=label,
        chains=chains,
        model_index=model_index,
        interface_cutoff_angstrom=interface_cutoff_angstrom,
        membrane=membrane,
    )


def assembly_feature(
    source: str | Path,
    *,
    name: str | None = None,
    chains: Sequence[str] | None = None,
    model_index: int = 0,
    interface_cutoff_angstrom: float = 8.0,
    membrane: MembraneSpec | None = None,
    node_name: str = "assembly",
) -> Feature:
    """Feature node that loads a multi-chain assembly from PDB/mmCIF."""
    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).exists()
    ):
        path = Path(source)
        raw_bytes = path.read_bytes()
        label = name or path.stem
    else:
        raw_bytes = str(source).encode("utf-8")
        label = name or "assembly"

    digest = hashlib.sha256(raw_bytes).hexdigest()
    params: dict[str, Any] = {
        "name": label,
        "source_sha256": digest,
        "chains": list(chains) if chains is not None else None,
        "model_index": int(model_index),
        "interface_cutoff_angstrom": float(interface_cutoff_angstrom),
        "membrane": membrane.to_params() if membrane is not None else None,
    }

    def compute(_params: dict[str, Any], _upstream: list[Result]) -> Result:
        assembly = load_assembly(
            source,
            name=label,
            chains=chains,
            model_index=model_index,
            interface_cutoff_angstrom=interface_cutoff_angstrom,
            membrane=membrane,
        )
        return Result(
            value=assembly,
            uncertainty=0.0,
            fidelity="structure",
            meta={
                "n_chains": assembly.n_chains,
                "n_residues": assembly.n_residues,
                "n_interface_contacts": len(assembly.interface_contacts),
                "stoichiometry": assembly.stoichiometry,
                "has_membrane": assembly.membrane is not None,
            },
        )

    return Feature(name=node_name, kind="assembly", compute=compute, inputs=(), params=params)


def mutated_assembly_feature(
    assembly: Feature,
    mutations: Sequence[AssemblyMutation | str],
    *,
    node_name: str = "mutated_assembly",
) -> Feature:
    """Feature node applying chain-targeted mutations to an upstream assembly."""
    parsed = tuple(AssemblyMutation.parse(m) for m in mutations)
    params = {"mutations": [m.label for m in parsed]}

    def compute(_params: dict[str, Any], upstream: list[Result]) -> Result:
        base: AssemblyData = upstream[0].value
        mutated = base.with_mutations(parsed)
        return Result(
            value=mutated,
            uncertainty=0.0,
            fidelity="structure",
            meta={
                "mutations": [m.label for m in mutated.mutations],
                "n_chains": mutated.n_chains,
                "n_residues": mutated.n_residues,
                "n_interface_contacts": len(mutated.interface_contacts),
            },
        )

    return Feature(
        name=node_name,
        kind="mutated_assembly",
        compute=compute,
        inputs=(assembly,),
        params=params,
    )
