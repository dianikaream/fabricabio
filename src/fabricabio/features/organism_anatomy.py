"""Procedural 3D internal organs & skeleton meshes for Mouse & Rabbit.

Every anatomical structure is constructed in the exact same Catmull-Rom spine and
body-envelope coordinate frame as organism_mesh.py (+X anterior, +Y dorsal,
+Z right lateral, in mm), guaranteeing clean containment inside the outer skin
mesh across all ages, sexes, environments, and genotypes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .organism import MouseMorphologyGeometry
from .organism_cat import CatMorphologyGeometry
from .organism_horse import HorseMorphologyGeometry
from .organism_human import HumanMorphologyGeometry
from .organism_mesh import _catmull_rom_chain, _compute_frames
from .organism_physiology import OrganismPhysiology, compute_organism_physiology
from .organism_rabbit import RabbitMorphologyGeometry

# Anatomical palette (linear 0..1 RGB)
ANATOMY_COLORS: dict[str, tuple[float, float, float]] = {
    "skeleton": (0.90, 0.87, 0.79),  # warm ivory bone
    "ribcage": (0.87, 0.84, 0.76),  # slightly shaded costal bone
    "brain": (0.89, 0.70, 0.76),  # soft neural rose
    "heart": (0.80, 0.20, 0.25),  # cardiac crimson
    "lungs": (0.91, 0.55, 0.60),  # aerated pulmonary coral
    "liver": (0.56, 0.23, 0.20),  # hepatic mahogany
    "gi_tract": (0.82, 0.61, 0.42),  # intestinal ochre
    "kidneys": (0.50, 0.19, 0.30),  # renal plum
}


@dataclass(frozen=True)
class AnatomyGroupMesh:
    """Single internal anatomical 3D mesh group (skeleton component or organ)."""

    id: str
    label: str
    category: str  # "skeleton" | "organ"
    mass_g: float
    volume_cm3: float
    color: tuple[float, float, float]
    anim_role: str  # "none" | "heart" | "lungs"
    pivot: tuple[float, float, float]
    verts: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    tris: np.ndarray  # (M, 3) int32

    @property
    def vertex_count(self) -> int:
        return int(self.verts.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.tris.shape[0])

    def to_dict(self, *, precision: int = 2) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "mass_g": round(self.mass_g, 4),
            "volume_cm3": round(self.volume_cm3, 4),
            "color": [round(c, 3) for c in self.color],
            "anim_role": self.anim_role,
            "pivot": [round(p, precision) for p in self.pivot],
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "verts": [round(float(x), precision) for x in self.verts.reshape(-1)],
            "normals": [round(float(x), 3) for x in self.normals.reshape(-1)],
            "tris": [int(i) for i in self.tris.reshape(-1)],
        }


@dataclass(frozen=True)
class OrganismAnatomy:
    """Collection of 3D skeleton and internal organ mesh groups."""

    species_id: str
    label: str
    groups: tuple[AnatomyGroupMesh, ...]

    def group_map(self) -> dict[str, AnatomyGroupMesh]:
        return {g.id: g for g in self.groups}

    def to_dict(self, *, precision: int = 2) -> dict[str, Any]:
        return {
            "species_id": self.species_id,
            "label": self.label,
            "groups": [g.to_dict(precision=precision) for g in self.groups],
        }


class _PartBuilder:
    """Lightweight mesh accumulator for a single anatomy group."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._offset = 0

    def add_mesh(self, verts: np.ndarray, tris: np.ndarray) -> None:
        if verts.size == 0 or tris.size == 0:
            return
        self._verts.append(np.asarray(verts, dtype=np.float64))
        self._tris.append(np.asarray(tris, dtype=np.int32) + self._offset)
        self._offset += int(verts.shape[0])

    def add_ellipsoid(
        self,
        center: np.ndarray,
        radii: tuple[float, float, float],
        *,
        n_lat: int = 7,
        n_lon: int = 10,
        rot_z_rad: float = 0.0,
        rot_y_rad: float = 0.0,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        rx, ry, rz = (max(0.15, float(r)) for r in radii)
        cz, sz = math.cos(rot_z_rad), math.sin(rot_z_rad)
        cy, sy = math.cos(rot_y_rad), math.sin(rot_y_rad)
        verts: list[np.ndarray] = []
        for i in range(n_lat + 1):
            phi = -0.5 * math.pi + math.pi * (i / n_lat)
            cp, sp = math.cos(phi), math.sin(phi)
            for j in range(n_lon):
                th = 2.0 * math.pi * (j / n_lon)
                lx = rx * cp * math.cos(th)
                ly = ry * sp
                lz = rz * cp * math.sin(th)
                x1 = lx * cz - ly * sz
                y1 = lx * sz + ly * cz
                z1 = lz
                x2 = x1 * cy + z1 * sy
                z2 = -x1 * sy + z1 * cy
                verts.append(c + np.array([x2, y1, z2]))
        tris: list[tuple[int, int, int]] = []
        for i in range(n_lat):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                v00 = i * n_lon + j
                v01 = i * n_lon + jn
                v10 = (i + 1) * n_lon + j
                v11 = (i + 1) * n_lon + jn
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
        self.add_mesh(np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32))

    def add_tube(
        self,
        centers: np.ndarray,
        radii_y: np.ndarray,
        radii_z: np.ndarray,
        *,
        n_ring: int = 8,
        cap_ends: bool = True,
    ) -> None:
        n_st = centers.shape[0]
        if n_st < 2:
            return
        _, ups, rights = _compute_frames(centers)
        thetas = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)

        verts: list[np.ndarray] = []
        for i in range(n_st):
            c = centers[i]
            u_vec = ups[i]
            r_vec = rights[i]
            ry = max(0.15, float(radii_y[i]))
            rz = max(0.15, float(radii_z[i]))
            for j in range(n_ring):
                verts.append(c + (ry * sin_t[j]) * u_vec + (rz * cos_t[j]) * r_vec)

        tris: list[tuple[int, int, int]] = []
        for i in range(n_st - 1):
            b0 = i * n_ring
            b1 = (i + 1) * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                tris.append((b0 + j, b1 + j, b1 + jn))
                tris.append((b0 + j, b1 + jn, b0 + jn))

        if cap_ends:
            idx0 = len(verts)
            verts.append(centers[0].copy())
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                tris.append((idx0, jn, j))
            idx1 = len(verts)
            verts.append(centers[-1].copy())
            b_last = (n_st - 1) * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                tris.append((idx1, b_last + j, b_last + jn))

        self.add_mesh(np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32))

    def finish(
        self,
        *,
        group_id: str,
        label: str,
        category: str,
        mass_g: float,
        volume_cm3: float,
        color: tuple[float, float, float],
        anim_role: str = "none",
    ) -> AnatomyGroupMesh:
        if not self._verts:
            empty_v = np.zeros((0, 3), dtype=np.float32)
            empty_t = np.zeros((0, 3), dtype=np.int32)
            return AnatomyGroupMesh(
                id=group_id,
                label=label,
                category=category,
                mass_g=mass_g,
                volume_cm3=volume_cm3,
                color=color,
                anim_role=anim_role,
                pivot=(0.0, 0.0, 0.0),
                verts=empty_v,
                normals=empty_v,
                tris=empty_t,
            )

        verts = np.vstack(self._verts)
        tris = np.vstack(self._tris)
        normals = np.zeros_like(verts)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(normals, tris[:, 0], fn)
        np.add.at(normals, tris[:, 1], fn)
        np.add.at(normals, tris[:, 2], fn)
        lens = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(
            lens > 1e-12, normals / np.maximum(lens, 1e-12), np.array([0.0, 1.0, 0.0])
        )
        pivot = tuple(float(x) for x in verts.mean(axis=0))

        return AnatomyGroupMesh(
            id=group_id,
            label=label,
            category=category,
            mass_g=float(mass_g),
            volume_cm3=float(volume_cm3),
            color=color,
            anim_role=anim_role,
            pivot=pivot,
            verts=verts.astype(np.float32),
            normals=normals.astype(np.float32),
            tris=tris.astype(np.int32),
        )


def _body_envelope(
    geom: (
        MouseMorphologyGeometry
        | RabbitMorphologyGeometry
        | CatMorphologyGeometry
        | HorseMorphologyGeometry
    ),
    n_st: int = 34,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the Catmull-Rom body centerline & cross-sectional radii of organism_mesh.py."""
    is_rabbit = isinstance(geom, RabbitMorphologyGeometry)
    is_cat = isinstance(geom, CatMorphologyGeometry)
    is_horse = isinstance(geom, HorseMorphologyGeometry)
    sp = np.asarray(geom.spine_points, dtype=np.float64)
    if is_rabbit:
        rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.14, -geom.torso_radius_y_mm * 0.12, 0.0])
        nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.30, -geom.head_radius_mm * 0.10, 0.0])
    elif is_cat:
        rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.12, -geom.torso_radius_y_mm * 0.08, 0.0])
        nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.34, -geom.head_radius_mm * 0.12, 0.0])
    elif is_horse:
        rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.14, -geom.torso_radius_y_mm * 0.08, 0.0])
        nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.14, -geom.head_radius_mm * 0.18, 0.0])
    else:
        rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.12, -geom.torso_radius_y_mm * 0.18, 0.0])
        nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.25, -geom.head_radius_mm * 0.16, 0.0])
    ctrl = np.vstack([rump_back[None, :], sp, nose_tip[None, :]])
    centers = _catmull_rom_chain(ctrl, n_st)
    s_arr = np.linspace(0.0, 1.0, n_st)
    ry = np.zeros(n_st, dtype=np.float64)
    rz = np.zeros(n_st, dtype=np.float64)
    y_off = np.zeros(n_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if is_rabbit:
            if s < 0.14:
                u = s / 0.14
                p = math.sin(u * math.pi * 0.5) ** 0.65
                ry[i] = geom.torso_radius_y_mm * (0.28 + 0.72 * p)
                rz[i] = geom.torso_radius_z_mm * (0.28 + 0.74 * p)
            elif s < 0.46:
                u = (s - 0.14) / 0.32
                swell = math.sin(u * math.pi)
                ry[i] = geom.torso_radius_y_mm * (0.98 + 0.12 * swell)
                rz[i] = geom.torso_radius_z_mm * (1.00 + 0.14 * swell)
                y_off[i] = -geom.torso_radius_y_mm * 0.06 * swell
            elif s < 0.66:
                u = (s - 0.46) / 0.20
                t = 0.5 - 0.5 * math.cos(u * math.pi)
                neck_ry = max(geom.head_radius_mm * 0.82, geom.torso_radius_y_mm * 0.56)
                neck_rz = max(geom.head_radius_mm * 0.78, geom.torso_radius_z_mm * 0.54)
                ry[i] = geom.torso_radius_y_mm * 0.96 * (1.0 - t) + neck_ry * t
                rz[i] = geom.torso_radius_z_mm * 0.98 * (1.0 - t) + neck_rz * t
            elif s < 0.84:
                u = (s - 0.66) / 0.18
                dome = math.sin(u * math.pi)
                ry[i] = geom.head_radius_mm * (0.86 + 0.24 * dome)
                rz[i] = geom.head_radius_mm * (0.84 + 0.26 * dome)
                y_off[i] = geom.head_radius_mm * 0.08 * dome
            else:
                u = (s - 0.84) / 0.16
                taper = max(0.26, max(0.0, 1.0 - u) ** 0.58)
                ry[i] = geom.head_radius_mm * 0.84 * taper
                rz[i] = geom.head_radius_mm * 0.80 * taper
                y_off[i] = -geom.head_radius_mm * 0.10 * u
        elif is_cat:
            if s < 0.14:
                u = s / 0.14
                p = math.sin(u * math.pi * 0.5) ** 0.65
                ry[i] = geom.torso_radius_y_mm * (0.30 + 0.66 * p)
                rz[i] = geom.torso_radius_z_mm * (0.30 + 0.68 * p)
            elif s < 0.54:
                u = (s - 0.14) / 0.40
                waist = 0.92 + 0.14 * math.sin(u * math.pi)
                ry[i] = geom.torso_radius_y_mm * waist
                rz[i] = geom.torso_radius_z_mm * (0.94 + 0.12 * math.sin(u * math.pi))
            elif s < 0.72:
                u = (s - 0.54) / 0.18
                t = 0.5 - 0.5 * math.cos(u * math.pi)
                neck_ry = max(geom.head_radius_mm * 0.66, geom.torso_radius_y_mm * 0.52)
                neck_rz = max(geom.head_radius_mm * 0.62, geom.torso_radius_z_mm * 0.52)
                ry[i] = geom.torso_radius_y_mm * 0.92 * (1.0 - t) + neck_ry * t
                rz[i] = geom.torso_radius_z_mm * 0.92 * (1.0 - t) + neck_rz * t
            elif s < 0.88:
                u = (s - 0.72) / 0.16
                dome = math.sin(u * math.pi)
                ry[i] = geom.head_radius_mm * (0.76 + 0.28 * dome)
                rz[i] = geom.head_radius_mm * (0.78 + 0.30 * dome)
                y_off[i] = geom.head_radius_mm * 0.06 * dome
            else:
                u = (s - 0.88) / 0.12
                taper = max(0.32, max(0.0, 1.0 - u) ** 0.55)
                ry[i] = geom.head_radius_mm * 0.72 * taper
                rz[i] = geom.head_radius_mm * 0.68 * taper
                y_off[i] = -geom.head_radius_mm * 0.10 * u
        elif is_horse:
            if s < 0.14:
                u = s / 0.14
                p = math.sin(u * math.pi * 0.5) ** 0.65
                ry[i] = geom.torso_radius_y_mm * (0.34 + 0.64 * p)
                rz[i] = geom.torso_radius_z_mm * (0.32 + 0.66 * p)
            elif s < 0.52:
                u = (s - 0.14) / 0.38
                swell = math.sin(u * math.pi)
                ry[i] = geom.torso_radius_y_mm * (0.94 + 0.14 * swell)
                rz[i] = geom.torso_radius_z_mm * (0.94 + 0.12 * swell)
                y_off[i] = -geom.torso_radius_y_mm * 0.05 * swell
            elif s < 0.76:
                u = (s - 0.52) / 0.24
                t = 0.5 - 0.5 * math.cos(u * math.pi)
                ry[i] = geom.torso_radius_y_mm * (0.86 * (1.0 - t) + 0.44 * t)
                rz[i] = geom.torso_radius_z_mm * (0.76 * (1.0 - t) + 0.38 * t)
            elif s < 0.87:
                u = (s - 0.76) / 0.11
                dome = math.sin(u * math.pi)
                ry[i] = geom.head_radius_mm * (0.88 + 0.26 * dome)
                rz[i] = geom.head_radius_mm * (0.74 + 0.22 * dome)
            else:
                u = (s - 0.87) / 0.13
                taper = max(0.46, 1.0 - 0.52 * u)
                ry[i] = geom.head_radius_mm * 0.82 * taper
                rz[i] = geom.head_radius_mm * 0.66 * taper
        else:
            if s < 0.12:
                u = s / 0.12
                p = math.sin(u * math.pi * 0.5) ** 0.72
                ry[i] = geom.torso_radius_y_mm * (0.28 + 0.64 * p)
                rz[i] = geom.torso_radius_z_mm * (0.26 + 0.68 * p)
            elif s < 0.48:
                u = (s - 0.12) / 0.36
                swell = math.sin(u * math.pi)
                ry[i] = geom.torso_radius_y_mm * (0.92 + 0.14 * swell)
                rz[i] = geom.torso_radius_z_mm * (0.94 + 0.15 * swell)
                y_off[i] = -geom.torso_radius_y_mm * 0.08 * swell
            elif s < 0.66:
                u = (s - 0.48) / 0.18
                t = 0.5 - 0.5 * math.cos(u * math.pi)
                neck_ry = max(geom.head_radius_mm * 0.80, geom.torso_radius_y_mm * 0.58)
                neck_rz = max(geom.head_radius_mm * 0.80, geom.torso_radius_z_mm * 0.56)
                ry[i] = geom.torso_radius_y_mm * 0.92 * (1.0 - t) + neck_ry * t
                rz[i] = geom.torso_radius_z_mm * 0.94 * (1.0 - t) + neck_rz * t
            elif s < 0.83:
                u = (s - 0.66) / 0.17
                dome = math.sin(u * math.pi)
                ry[i] = geom.head_radius_mm * (0.86 + 0.20 * dome)
                rz[i] = geom.head_radius_mm * (0.86 + 0.22 * dome)
                y_off[i] = geom.head_radius_mm * 0.06 * dome
            else:
                u = (s - 0.83) / 0.17
                taper = max(0.18, max(0.0, 1.0 - u) ** 0.65)
                ry[i] = geom.head_radius_mm * 0.82 * taper
                rz[i] = geom.head_radius_mm * 0.78 * taper
                y_off[i] = -geom.head_radius_mm * 0.14 * u

    return centers, ry, rz, y_off


def _sample_station(
    centers: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    y_off: np.ndarray,
    s: float,
) -> tuple[np.ndarray, float, float]:
    n = centers.shape[0]
    f = max(0.0, min(1.0, float(s))) * (n - 1)
    i0 = int(math.floor(f))
    i1 = min(n - 1, i0 + 1)
    t = f - i0
    c = centers[i0] * (1.0 - t) + centers[i1] * t
    c = c + np.array([0.0, float(y_off[i0] * (1.0 - t) + y_off[i1] * t), 0.0])
    ryi = float(ry[i0] * (1.0 - t) + ry[i1] * t)
    rzi = float(rz[i0] * (1.0 - t) + rz[i1] * t)
    return c, ryi, rzi


def _build_human_anatomy(
    geom: HumanMorphologyGeometry,
    phys: OrganismPhysiology,
    *,
    detail: str = "high",
) -> OrganismAnatomy:
    """Build upright bipedal skeleton, ribcage, and internal organs inside Human outer envelope."""
    hi = detail == "high"
    n_lat = 7 if hi else 5
    n_lon = 10 if hi else 7
    n_ring = 8 if hi else 6
    org_map = phys.organ_map()

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    pel_y = float(sp[0, 1])
    sh_y = float(sp[3, 1])
    torso_h = max(1.0, sh_y - pel_y)
    rx = geom.torso_radius_x_mm
    rz = geom.torso_radius_z_mm
    hr = geom.head_radius_mm
    head_c = sp[5]

    # 1. SKELETON: vertical S-curved spine, skull, pelvis, arm & leg long bones
    skel = _PartBuilder()
    spine_chain = _catmull_rom_chain(sp[:6], 18 if hi else 12)
    # Shift spine slightly posterior (-X) inside torso
    spine_chain[:, 0] -= rx * 0.28
    v_r = np.full(spine_chain.shape[0], rx * 0.14)
    skel.add_tube(spine_chain, v_r, v_r * 1.1, n_ring=n_ring)

    # Skull cranium
    skel.add_ellipsoid(head_c, (hr * 0.72, hr * 0.80, hr * 0.64), n_lat=n_lat, n_lon=n_lon)

    # Pelvis iliac wings
    for sgn in (1.0, -1.0):
        il_pts = np.asarray(
            [
                [sp[0, 0] - rx * 0.15, pel_y + torso_h * 0.08, sgn * geom.hip_half_width_mm * 0.22],
                [sp[0, 0], pel_y + torso_h * 0.02, sgn * geom.hip_half_width_mm * 0.62],
                [sp[0, 0] + rx * 0.05, pel_y - torso_h * 0.04, sgn * geom.hip_half_width_mm * 0.52],
            ],
            dtype=np.float64,
        )
        skel.add_tube(il_pts, np.full(3, rx * 0.16), np.full(3, rx * 0.16), n_ring=6)

    # Arm & leg long bones (strictly inside outer limb tubes)
    sh_x = float(sp[3, 0])
    arm_l = geom.forelimb_length_mm
    leg_l = geom.hindlimb_length_mm
    lr = geom.limb_radius_mm
    for sgn in (1.0, -1.0):
        a0 = np.array([sh_x, sh_y - lr * 0.35, sgn * (geom.shoulder_half_width_mm * 0.95)])
        a1 = np.array([sh_x - lr * 0.25, sh_y - arm_l * 0.44, sgn * (geom.shoulder_half_width_mm * 1.15)])
        a2 = np.array([sh_x + lr * 0.35, sh_y - arm_l * 0.82, sgn * (geom.shoulder_half_width_mm * 1.24)])
        arm_b = _catmull_rom_chain(np.vstack([a0, a1, a2]), 7)
        skel.add_tube(arm_b, np.full(7, lr * 0.28), np.full(7, lr * 0.28), n_ring=6)

        l0 = np.array([0.0, pel_y, sgn * (geom.hip_half_width_mm * 0.58)])
        l1 = np.array([lr * 0.15, pel_y - leg_l * 0.48, sgn * (geom.hip_half_width_mm * 0.56)])
        l2 = np.array([-lr * 0.10, lr * 1.2, sgn * (geom.hip_half_width_mm * 0.54)])
        leg_b = _catmull_rom_chain(np.vstack([l0, l1, l2]), 9)
        leg_r = np.linspace(lr * 0.38, lr * 0.24, 9)
        skel.add_tube(leg_b, leg_r, leg_r, n_ring=6)

    # 2. RIBCAGE (horizontal hoops around upper thorax, anim_role="lungs")
    ribs = _PartBuilder()
    n_ribs = 7 if hi else 5
    for k in range(n_ribs):
        u = k / max(n_ribs - 1, 1)
        y_r = pel_y + torso_h * (0.50 + 0.36 * u)
        taper = 0.82 + 0.18 * math.sin(u * math.pi)
        r_x = rx * 0.66 * taper
        r_z = rz * 0.68 * taper
        for sgn in (1.0, -1.0):
            angles = np.linspace(-0.48 * math.pi, 0.46 * math.pi, 8 if hi else 6)
            pts = np.asarray(
                [[math.sin(a) * r_x, y_r - torso_h * 0.02 * (1.0 + math.sin(a)), sgn * math.cos(a) * r_z] for a in angles],
                dtype=np.float64,
            )
            ribs.add_tube(pts, np.full(pts.shape[0], rx * 0.055), np.full(pts.shape[0], rx * 0.055), n_ring=5)

    # 3. BRAIN (paired cerebral hemispheres + cerebellum inside skull)
    brain = _PartBuilder()
    for sgn in (1.0, -1.0):
        brain.add_ellipsoid(
            head_c + np.array([hr * 0.04, hr * 0.14, sgn * hr * 0.24]),
            (hr * 0.48, hr * 0.44, hr * 0.25),
            n_lat=n_lat,
            n_lon=n_lon,
        )
    brain.add_ellipsoid(
        head_c + np.array([-hr * 0.24, -hr * 0.22, 0.0]),
        (hr * 0.24, hr * 0.20, hr * 0.34),
        n_lat=max(4, n_lat - 1),
        n_lon=max(6, n_lon - 2),
    )

    # 4. HEART (slightly left anterior thorax, -Z is left, +X is anterior)
    heart = _PartBuilder()
    heart.add_ellipsoid(
        np.array([rx * 0.16, pel_y + torso_h * 0.68, -rz * 0.14]),
        (rx * 0.28, torso_h * 0.10, rz * 0.20),
        n_lat=n_lat,
        n_lon=n_lon,
        rot_z_rad=0.22,
    )

    # 5. LUNGS (paired thoracic lobes flanking heart)
    lungs = _PartBuilder()
    for sgn in (1.0, -1.0):
        side = 1.04 if sgn > 0 else 0.94
        lungs.add_ellipsoid(
            np.array([-rx * 0.04, pel_y + torso_h * 0.72, sgn * rz * 0.34]),
            (rx * 0.36 * side, torso_h * 0.17 * side, rz * 0.24 * side),
            n_lat=n_lat,
            n_lon=n_lon,
        )

    # 6. LIVER (right upper abdomen, +Z right)
    liver = _PartBuilder()
    liver.add_ellipsoid(
        np.array([rx * 0.10, pel_y + torso_h * 0.45, rz * 0.22]),
        (rx * 0.34, torso_h * 0.085, rz * 0.32),
        n_lat=n_lat,
        n_lon=n_lon,
    )

    # 7. GI TRACT (stomach left upper + coiled intestines mid/lower abdomen)
    gi = _PartBuilder()
    gi.add_ellipsoid(
        np.array([rx * 0.08, pel_y + torso_h * 0.42, -rz * 0.22]),
        (rx * 0.26, torso_h * 0.075, rz * 0.22),
        n_lat=max(5, n_lat - 1),
        n_lon=max(7, n_lon - 2),
    )
    n_coil = 16 if hi else 10
    coil_pts = []
    for k in range(n_coil):
        u = k / max(n_coil - 1, 1)
        y_c = pel_y + torso_h * (0.34 - 0.24 * u)
        phase = k * (math.pi * 0.68)
        coil_pts.append([rx * (0.14 + 0.14 * math.sin(phase)), y_c, rz * 0.34 * math.cos(phase)])
    gi.add_tube(
        np.asarray(coil_pts, dtype=np.float64),
        np.full(n_coil, min(rx, rz) * 0.18),
        np.full(n_coil, min(rx, rz) * 0.18),
        n_ring=n_ring,
    )

    # 8. KIDNEYS (paired dorsal retroperitoneal)
    kidneys = _PartBuilder()
    for sgn, y_f in ((1.0, 0.34), (-1.0, 0.37)):
        kidneys.add_ellipsoid(
            np.array([-rx * 0.26, pel_y + torso_h * y_f, sgn * rz * 0.28]),
            (rx * 0.14, torso_h * 0.055, rz * 0.14),
            n_lat=max(5, n_lat - 1),
            n_lon=max(7, n_lon - 2),
        )

    bone_org = org_map["skeleton"]
    groups = (
        skel.finish(group_id="skeleton", label="Skeleton", category="skeleton", mass_g=bone_org.mass_g * 0.82, volume_cm3=bone_org.volume_cm3 * 0.82, color=ANATOMY_COLORS["skeleton"], anim_role="none"),
        ribs.finish(group_id="ribcage", label="Ribcage", category="skeleton", mass_g=bone_org.mass_g * 0.18, volume_cm3=bone_org.volume_cm3 * 0.18, color=ANATOMY_COLORS["ribcage"], anim_role="lungs"),
        brain.finish(group_id="brain", label=org_map["brain"].label, category="organ", mass_g=org_map["brain"].mass_g, volume_cm3=org_map["brain"].volume_cm3, color=ANATOMY_COLORS["brain"], anim_role="none"),
        heart.finish(group_id="heart", label=org_map["heart"].label, category="organ", mass_g=org_map["heart"].mass_g, volume_cm3=org_map["heart"].volume_cm3, color=ANATOMY_COLORS["heart"], anim_role="heart"),
        lungs.finish(group_id="lungs", label=org_map["lungs"].label, category="organ", mass_g=org_map["lungs"].mass_g, volume_cm3=org_map["lungs"].volume_cm3, color=ANATOMY_COLORS["lungs"], anim_role="lungs"),
        liver.finish(group_id="liver", label=org_map["liver"].label, category="organ", mass_g=org_map["liver"].mass_g, volume_cm3=org_map["liver"].volume_cm3, color=ANATOMY_COLORS["liver"], anim_role="none"),
        gi.finish(group_id="gi_tract", label=org_map["gi_tract"].label, category="organ", mass_g=org_map["gi_tract"].mass_g, volume_cm3=org_map["gi_tract"].volume_cm3, color=ANATOMY_COLORS["gi_tract"], anim_role="none"),
        kidneys.finish(group_id="kidneys", label=org_map["kidneys"].label, category="organ", mass_g=org_map["kidneys"].mass_g, volume_cm3=org_map["kidneys"].volume_cm3, color=ANATOMY_COLORS["kidneys"], anim_role="none"),
    )
    return OrganismAnatomy(species_id="human", label=geom.label, groups=groups)


def build_organism_anatomy(
    geom: (
        MouseMorphologyGeometry
        | RabbitMorphologyGeometry
        | CatMorphologyGeometry
        | HorseMorphologyGeometry
        | HumanMorphologyGeometry
    ),
    physiology: OrganismPhysiology | None = None,
    *,
    detail: str = "high",
) -> OrganismAnatomy:
    """Build procedural 3D skeleton and internal organ meshes inside the outer body envelope."""
    is_rabbit = isinstance(geom, RabbitMorphologyGeometry)
    is_cat = isinstance(geom, CatMorphologyGeometry)
    is_horse = isinstance(geom, HorseMorphologyGeometry)
    is_human = isinstance(geom, HumanMorphologyGeometry)
    sp = (
        "rabbit"
        if is_rabbit
        else ("cat" if is_cat else ("horse" if is_horse else ("human" if is_human else "mouse")))
    )
    phys = (
        physiology if physiology is not None else compute_organism_physiology(geom, species_id=sp)
    )
    if is_human:
        return _build_human_anatomy(geom, phys, detail=detail)
    org_map = phys.organ_map()

    hi = detail == "high"
    n_lat = 7 if hi else 5
    n_lon = 10 if hi else 7
    n_ring = 8 if hi else 6

    n_st = 38 if is_horse else (34 if (is_rabbit or is_cat) else 32)
    centers, ry, rz, y_off = _body_envelope(geom, n_st=n_st)

    nominal_frac = {
        "brain": 0.0030 if is_rabbit else 0.0155,
        "heart": 0.0035 if is_rabbit else 0.0052,
        "lungs": 0.0065 if is_rabbit else 0.0075,
        "liver": 0.0280 if is_rabbit else 0.0440,
        "gi_tract": 0.0800 if is_rabbit else 0.0550,
        "kidneys": 0.0065 if is_rabbit else 0.0125,
    }

    def _vol_scale(oid: str) -> float:
        o = org_map.get(oid)
        if o is None:
            return 1.0
        ratio = o.fraction_body_mass / max(nominal_frac.get(oid, 0.02), 1e-5)
        return max(0.84, min(1.14, ratio ** (1.0 / 3.0)))

    # 1. SKELETON (skull, spine, pelvis, limb long bones)
    skel = _PartBuilder()

    v_s = np.linspace(0.10, 0.76 if is_horse else (0.74 if is_cat else 0.70), 18 if hi else 12)
    v_pts = []
    v_r = []
    for s in v_s:
        c, ryi, rzi = _sample_station(centers, ry, rz, y_off, float(s))
        v_pts.append(c + np.array([0.0, ryi * 0.42, 0.0]))
        v_r.append(min(ryi, rzi) * 0.13)
    skel.add_tube(
        np.asarray(v_pts, dtype=np.float64),
        np.asarray(v_r, dtype=np.float64),
        np.asarray(v_r, dtype=np.float64) * 1.15,
        n_ring=n_ring,
    )

    head_s = 0.81 if is_horse else (0.80 if is_cat else 0.75)
    snout_s = 0.92 if is_horse else (0.91 if is_cat else 0.87)
    head_c, head_ry, head_rz = _sample_station(centers, ry, rz, y_off, head_s)
    snout_c, snout_ry, snout_rz = _sample_station(centers, ry, rz, y_off, snout_s)
    skel.add_ellipsoid(
        head_c + np.array([0.0, head_ry * 0.08, 0.0]),
        (geom.head_length_mm * 0.34, head_ry * 0.56, head_rz * 0.56),
        n_lat=n_lat,
        n_lon=n_lon,
    )
    skel.add_ellipsoid(
        snout_c + np.array([-geom.snout_length_mm * 0.06, -snout_ry * 0.06, 0.0]),
        (geom.snout_length_mm * 0.28, snout_ry * 0.46, snout_rz * 0.46),
        n_lat=max(4, n_lat - 1),
        n_lon=max(6, n_lon - 2),
    )

    pel_c, pel_ry, pel_rz = _sample_station(centers, ry, rz, y_off, 0.21)
    for sgn in (1.0, -1.0):
        ilium_pts = np.asarray(
            [
                pel_c + np.array([geom.torso_length_mm * 0.05, pel_ry * 0.30, sgn * pel_rz * 0.18]),
                pel_c + np.array([0.0, pel_ry * 0.02, sgn * pel_rz * 0.42]),
                pel_c
                + np.array([-geom.torso_length_mm * 0.05, -pel_ry * 0.22, sgn * pel_rz * 0.34]),
            ],
            dtype=np.float64,
        )
        p_rad = np.full(3, min(pel_ry, pel_rz) * 0.12)
        skel.add_tube(ilium_pts, p_rad, p_rad, n_ring=6)

    tx_idx = int(round((0.46 if is_horse else (0.56 if is_cat else (0.54 if is_rabbit else 0.52))) * (n_st - 1)))
    px_idx = int(round((0.14 if is_horse else (0.18 if is_cat else (0.22 if is_rabbit else 0.24))) * (n_st - 1)))
    tx = centers[tx_idx]
    px = centers[px_idx]
    lr = geom.limb_radius_mm
    bone_r_fore = lr * 0.34
    bone_r_hind = lr * 0.42

    for sgn in (1.0, -1.0):
        if is_rabbit or is_horse:
            sh = np.array(
                [
                    tx[0] + geom.torso_length_mm * 0.04,
                    max(lr * 2.4, tx[1] - geom.torso_radius_y_mm * 0.42),
                    sgn * geom.torso_radius_z_mm * 0.56,
                ]
            )
            el = np.array([sh[0] - lr * 0.50, sh[1] * 0.52, sgn * geom.torso_radius_z_mm * 0.62])
            wr = np.array([sh[0] + lr * 0.60, lr * 0.78, sgn * geom.torso_radius_z_mm * 0.58])
            hp = np.array(
                [
                    px[0] - geom.torso_length_mm * 0.02,
                    max(lr * 3.0, px[1] - geom.torso_radius_y_mm * 0.18),
                    sgn * geom.torso_radius_z_mm * 0.76,
                ]
            )
            kn = np.array(
                [
                    hp[0] + geom.torso_length_mm * 0.14,
                    hp[1] * 0.64,
                    sgn * geom.torso_radius_z_mm * 0.90,
                ]
            )
            ak = np.array(
                [
                    hp[0] - geom.torso_length_mm * 0.06,
                    lr * 0.92,
                    sgn * geom.torso_radius_z_mm * 0.82,
                ]
            )
            hpw = np.array(
                [
                    hp[0] + geom.hindlimb_length_mm * 0.26,
                    lr * 0.56,
                    sgn * geom.torso_radius_z_mm * 0.82,
                ]
            )
        elif is_cat:
            sh = np.array([tx[0] + geom.torso_length_mm * 0.05, tx[1] - geom.torso_radius_y_mm * 0.25, sgn * geom.torso_radius_z_mm * 0.64])
            el = np.array([sh[0] - lr * 0.55, sh[1] * 0.55, sgn * geom.torso_radius_z_mm * 0.66])
            wr = np.array([sh[0] + lr * 0.20, lr * 1.10, sgn * geom.torso_radius_z_mm * 0.62])
            hp = np.array([px[0], px[1] - geom.torso_radius_y_mm * 0.12, sgn * geom.torso_radius_z_mm * 0.72])
            kn = np.array([hp[0] + geom.torso_length_mm * 0.10, hp[1] * 0.62, sgn * geom.torso_radius_z_mm * 0.76])
            ak = np.array([hp[0] - geom.torso_length_mm * 0.10, hp[1] * 0.26, sgn * geom.torso_radius_z_mm * 0.70])
            hpw = np.array([hp[0] + lr * 1.0, lr * 0.58, sgn * geom.torso_radius_z_mm * 0.68])
        elif is_horse:
            sh = np.array([tx[0] + geom.torso_length_mm * 0.04, tx[1] - geom.torso_radius_y_mm * 0.22, sgn * geom.torso_radius_z_mm * 0.66])
            el = np.array([sh[0] + lr * 0.20, sh[1] * 0.50, sgn * geom.torso_radius_z_mm * 0.64])
            wr = np.array([sh[0] + lr * 0.10, lr * 1.9, sgn * geom.torso_radius_z_mm * 0.62])
            hp = np.array([px[0], px[1] - geom.torso_radius_y_mm * 0.08, sgn * geom.torso_radius_z_mm * 0.72])
            kn = np.array([hp[0] + geom.torso_length_mm * 0.08, hp[1] * 0.68, sgn * geom.torso_radius_z_mm * 0.76])
            ak = np.array([hp[0] - geom.torso_length_mm * 0.12, hp[1] * 0.38, sgn * geom.torso_radius_z_mm * 0.68])
            hpw = np.array([hp[0] - geom.torso_length_mm * 0.08, lr * 1.9, sgn * geom.torso_radius_z_mm * 0.64])
        else:
            sh = np.array(
                [
                    tx[0] + geom.torso_length_mm * 0.05,
                    max(lr * 2.2, tx[1] - geom.torso_radius_y_mm * 0.45),
                    sgn * geom.torso_radius_z_mm * 0.62,
                ]
            )
            el = np.array([sh[0] - lr * 0.55, sh[1] * 0.54, sgn * geom.torso_radius_z_mm * 0.68])
            wr = np.array([sh[0] + lr * 0.55, lr * 0.72, sgn * geom.torso_radius_z_mm * 0.66])
            hp = np.array(
                [
                    px[0] - geom.torso_length_mm * 0.02,
                    max(lr * 2.6, px[1] - geom.torso_radius_y_mm * 0.32),
                    sgn * geom.torso_radius_z_mm * 0.72,
                ]
            )
            kn = np.array([hp[0] + lr * 0.85, hp[1] * 0.58, sgn * geom.torso_radius_z_mm * 0.82])
            ak = np.array([hp[0] - lr * 0.45, lr * 0.82, sgn * geom.torso_radius_z_mm * 0.78])
            hpw = np.array([hp[0] + lr * 1.90, lr * 0.48, sgn * geom.torso_radius_z_mm * 0.78])

        fl_bone = _catmull_rom_chain(np.vstack([sh, el, wr]), 7)
        skel.add_tube(fl_bone, np.full(7, bone_r_fore), np.full(7, bone_r_fore), n_ring=6)

        hl_bone = _catmull_rom_chain(np.vstack([hp, kn, ak, hpw]), 9)
        hl_r = np.linspace(bone_r_hind * 1.1, bone_r_hind * 0.65, 9)
        skel.add_tube(hl_bone, hl_r, hl_r, n_ring=6)

    # 2. RIBCAGE (separate skeleton group with anim_role="lungs")
    ribs = _PartBuilder()
    n_ribs = 7 if hi else 5
    rib_s_vals = np.linspace(0.36, 0.50, n_ribs) if is_horse else np.linspace(0.41, 0.59, n_ribs)
    for k, s in enumerate(rib_s_vals):
        c, ryi, rzi = _sample_station(centers, ry, rz, y_off, float(s))
        taper = 0.82 + 0.18 * math.sin((k / max(n_ribs - 1, 1)) * math.pi)
        rib_ry = ryi * 0.64 * taper
        rib_rz = rzi * 0.68 * taper
        rib_r = min(ryi, rzi) * 0.055
        for sgn in (1.0, -1.0):
            angles = np.linspace(0.48 * math.pi, -0.44 * math.pi, 8 if hi else 6)
            pts = []
            for a in angles:
                x_sweep = -geom.torso_length_mm * 0.025 * (1.0 - math.sin(a))
                pts.append(
                    c
                    + np.array(
                        [
                            x_sweep,
                            math.sin(a) * rib_ry - ryi * 0.04,
                            sgn * math.cos(a) * rib_rz,
                        ]
                    )
                )
            pts_arr = np.asarray(pts, dtype=np.float64)
            ribs.add_tube(
                pts_arr,
                np.full(pts_arr.shape[0], rib_r),
                np.full(pts_arr.shape[0], rib_r),
                n_ring=5,
            )

    # 3. BRAIN (inside skull cranium)
    brain = _PartBuilder()
    bs = _vol_scale("brain")
    b_rx = geom.head_length_mm * 0.23 * bs
    b_ry = head_ry * 0.36 * bs
    b_rz = head_rz * 0.21 * bs
    for sgn in (1.0, -1.0):
        brain.add_ellipsoid(
            head_c + np.array([geom.head_length_mm * 0.02, head_ry * 0.12, sgn * b_rz * 0.72]),
            (b_rx, b_ry, b_rz),
            n_lat=n_lat,
            n_lon=n_lon,
        )
    brain.add_ellipsoid(
        head_c + np.array([-geom.head_length_mm * 0.16, head_ry * 0.06, 0.0]),
        (b_rx * 0.45, b_ry * 0.68, b_rz * 1.15),
        n_lat=max(4, n_lat - 1),
        n_lon=max(6, n_lon - 2),
    )

    # 4. HEART (anterior ventral thorax, slight left offset -Z, anim_role="heart")
    heart = _PartBuilder()
    hs = _vol_scale("heart")
    h_c, h_ry, h_rz = _sample_station(centers, ry, rz, y_off, 0.44 if is_horse else 0.52)
    h_pos = h_c + np.array([0.0, -h_ry * 0.18, -h_rz * 0.10])
    heart.add_ellipsoid(
        h_pos,
        (geom.torso_length_mm * 0.085 * hs, h_ry * 0.28 * hs, h_rz * 0.26 * hs),
        n_lat=n_lat,
        n_lon=n_lon,
        rot_z_rad=-0.28,
    )

    # 5. LUNGS (paired thoracic lobes flanking heart, anim_role="lungs")
    lungs = _PartBuilder()
    ls = _vol_scale("lungs")
    lu_c, lu_ry, lu_rz = _sample_station(centers, ry, rz, y_off, 0.42 if is_horse else 0.49)
    for sgn in (1.0, -1.0):
        side_mult = 1.04 if sgn > 0 else 0.94
        lungs.add_ellipsoid(
            lu_c + np.array([-geom.torso_length_mm * 0.01, lu_ry * 0.04, sgn * lu_rz * 0.30]),
            (
                geom.torso_length_mm * 0.135 * ls * side_mult,
                lu_ry * 0.36 * ls * side_mult,
                lu_rz * 0.25 * ls * side_mult,
            ),
            n_lat=n_lat,
            n_lon=n_lon,
            rot_z_rad=-0.12,
        )

    # 6. LIVER (anterior abdominal dome immediately caudal to diaphragm)
    liver = _PartBuilder()
    lvs = _vol_scale("liver")
    lv_c, lv_ry, lv_rz = _sample_station(centers, ry, rz, y_off, 0.33 if is_horse else 0.39)
    liver.add_ellipsoid(
        lv_c + np.array([0.0, -lv_ry * 0.05, lv_rz * 0.14]),
        (geom.torso_length_mm * 0.095 * lvs, lv_ry * 0.38 * lvs, lv_rz * 0.36 * lvs),
        n_lat=n_lat,
        n_lon=n_lon,
        rot_z_rad=0.18,
    )
    liver.add_ellipsoid(
        lv_c + np.array([geom.torso_length_mm * 0.01, -lv_ry * 0.08, -lv_rz * 0.16]),
        (geom.torso_length_mm * 0.080 * lvs, lv_ry * 0.32 * lvs, lv_rz * 0.28 * lvs),
        n_lat=max(5, n_lat - 1),
        n_lon=max(7, n_lon - 2),
        rot_z_rad=0.14,
    )

    # 7. GI TRACT (stomach + coiled gut; prominent hindgut cecum for Rabbit)
    gi = _PartBuilder()
    gis = _vol_scale("gi_tract")
    st_c, st_ry, st_rz = _sample_station(centers, ry, rz, y_off, 0.28 if is_horse else 0.33)
    gi.add_ellipsoid(
        st_c + np.array([0.0, -st_ry * 0.02, -st_rz * 0.20]),
        (geom.torso_length_mm * 0.075 * gis, st_ry * 0.28 * gis, st_rz * 0.26 * gis),
        n_lat=max(5, n_lat - 1),
        n_lon=max(7, n_lon - 2),
    )
    n_coil = 18 if hi else 12
    coil_s = np.linspace(0.27 if is_horse else 0.32, 0.15 if is_horse else 0.17, n_coil)
    coil_pts = []
    coil_r = []
    for k, s in enumerate(coil_s):
        c, ryi, rzi = _sample_station(centers, ry, rz, y_off, float(s))
        phase = k * (math.pi * 0.62)
        y_wob = -ryi * (0.16 + 0.18 * math.sin(phase))
        z_wob = rzi * 0.34 * math.cos(phase)
        coil_pts.append(c + np.array([0.0, y_wob, z_wob]))
        tube_f = 0.19 if is_rabbit else 0.16
        coil_r.append(min(ryi, rzi) * tube_f * gis)
    gi.add_tube(
        np.asarray(coil_pts, dtype=np.float64),
        np.asarray(coil_r, dtype=np.float64),
        np.asarray(coil_r, dtype=np.float64),
        n_ring=n_ring,
    )
    if is_rabbit:
        cec_c, cec_ry, cec_rz = _sample_station(centers, ry, rz, y_off, 0.25)
        gi.add_ellipsoid(
            cec_c + np.array([0.0, -cec_ry * 0.22, cec_rz * 0.12]),
            (geom.torso_length_mm * 0.145 * gis, cec_ry * 0.30 * gis, cec_rz * 0.36 * gis),
            n_lat=n_lat,
            n_lon=n_lon,
            rot_y_rad=0.22,
        )

    # 8. KIDNEYS (paired dorsal retroperitoneal beans, right slightly anterior)
    kidneys = _PartBuilder()
    ks = _vol_scale("kidneys")
    k_pairs = ((1.0, 0.25), (-1.0, 0.22)) if is_horse else ((1.0, 0.30), (-1.0, 0.26))
    for sgn, s_pos in k_pairs:
        kc, kry, krz = _sample_station(centers, ry, rz, y_off, s_pos)
        kidneys.add_ellipsoid(
            kc + np.array([0.0, kry * 0.18, sgn * krz * 0.30]),
            (geom.torso_length_mm * 0.055 * ks, kry * 0.16 * ks, krz * 0.15 * ks),
            n_lat=max(5, n_lat - 1),
            n_lon=max(7, n_lon - 2),
        )

    bone_org = org_map["skeleton"]
    groups = (
        skel.finish(
            group_id="skeleton",
            label="Skeleton",
            category="skeleton",
            mass_g=bone_org.mass_g * 0.82,
            volume_cm3=bone_org.volume_cm3 * 0.82,
            color=ANATOMY_COLORS["skeleton"],
            anim_role="none",
        ),
        ribs.finish(
            group_id="ribcage",
            label="Ribcage",
            category="skeleton",
            mass_g=bone_org.mass_g * 0.18,
            volume_cm3=bone_org.volume_cm3 * 0.18,
            color=ANATOMY_COLORS["ribcage"],
            anim_role="lungs",
        ),
        brain.finish(
            group_id="brain",
            label=org_map["brain"].label,
            category="organ",
            mass_g=org_map["brain"].mass_g,
            volume_cm3=org_map["brain"].volume_cm3,
            color=ANATOMY_COLORS["brain"],
            anim_role="none",
        ),
        heart.finish(
            group_id="heart",
            label=org_map["heart"].label,
            category="organ",
            mass_g=org_map["heart"].mass_g,
            volume_cm3=org_map["heart"].volume_cm3,
            color=ANATOMY_COLORS["heart"],
            anim_role="heart",
        ),
        lungs.finish(
            group_id="lungs",
            label=org_map["lungs"].label,
            category="organ",
            mass_g=org_map["lungs"].mass_g,
            volume_cm3=org_map["lungs"].volume_cm3,
            color=ANATOMY_COLORS["lungs"],
            anim_role="lungs",
        ),
        liver.finish(
            group_id="liver",
            label=org_map["liver"].label,
            category="organ",
            mass_g=org_map["liver"].mass_g,
            volume_cm3=org_map["liver"].volume_cm3,
            color=ANATOMY_COLORS["liver"],
            anim_role="none",
        ),
        gi.finish(
            group_id="gi_tract",
            label=org_map["gi_tract"].label,
            category="organ",
            mass_g=org_map["gi_tract"].mass_g,
            volume_cm3=org_map["gi_tract"].volume_cm3,
            color=ANATOMY_COLORS["gi_tract"],
            anim_role="none",
        ),
        kidneys.finish(
            group_id="kidneys",
            label=org_map["kidneys"].label,
            category="organ",
            mass_g=org_map["kidneys"].mass_g,
            volume_cm3=org_map["kidneys"].volume_cm3,
            color=ANATOMY_COLORS["kidneys"],
            anim_role="none",
        ),
    )

    return OrganismAnatomy(species_id=sp, label=geom.label, groups=groups)
