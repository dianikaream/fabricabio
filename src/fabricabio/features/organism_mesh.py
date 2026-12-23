"""Parametric 3D triangulated surface mesh generator for Mouse & Rabbit organism models.

Converts a parametric MouseMorphologyGeometry or RabbitMorphologyGeometry
snapshot into a smooth, lofted, vertex-colored, outward-normal triangulated 3D
surface mesh suitable for WebGL Blinn-Phong rendering and Wavefront .obj export.

Coordinate convention (right-handed, mm):
    +X : anterior (rump -> snout)
    +Y : dorsal (upward, Y = 0 is the ground plane)
    +Z : right lateral (+Z right, -Z left)

Scientific honesty note:
    This mesh is a parametric anatomical surface template driven by allometric
    trait measurements and developmental state (e.g., neonatal fur emergence,
    eye opening, spinal kyphosis, coat pigmentation loci). It is NOT a
    first-principles cellular or molecular morphogenesis simulation.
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
from .organism_rabbit import RabbitMorphologyGeometry

# Neonatal hairless skin color (warm translucent pink)
NEONATE_SKIN_RGB = np.array([0.92, 0.67, 0.65], dtype=np.float32)


@dataclass(frozen=True)
class OrganismSurfaceMesh:
    """Triangulated, vertex-colored 3D surface mesh for an organism snapshot."""

    species_id: str
    label: str
    vertices: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    vertex_colors: np.ndarray  # (V, 3) float32 in [0, 1]
    whiskers: tuple[tuple[tuple[float, float, float], ...], ...]
    spine_points: tuple[tuple[float, float, float], ...]

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    def bounds(self) -> dict[str, Any]:
        vmin = self.vertices.min(axis=0)
        vmax = self.vertices.max(axis=0)
        center = 0.5 * (vmin + vmax)
        radius = float(np.linalg.norm(vmax - vmin) * 0.5)
        return {
            "min": [round(float(c), 3) for c in vmin],
            "max": [round(float(c), 3) for c in vmax],
            "center": [round(float(c), 3) for c in center],
            "radius": round(radius, 3),
        }

    def surface_area_mm2(self) -> float:
        """Total triangulated surface area in mm^2."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())

    def to_dict(self, *, precision: int = 2) -> dict[str, Any]:
        """Serialize to compact flat-array JSON dict ready for WebGL TypedArrays."""
        pos = np.round(self.vertices, precision).reshape(-1).tolist()
        nrm = np.round(self.normals, 3).reshape(-1).tolist()
        col = np.round(np.clip(self.vertex_colors, 0.0, 1.0), 3).reshape(-1).tolist()
        idx = self.faces.reshape(-1).tolist()
        return {
            "species_id": self.species_id,
            "label": self.label,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "positions": pos,
            "normals": nrm,
            "colors": col,
            "indices": idx,
            "whiskers": [
                [[round(float(c), precision) for c in pt] for pt in line]
                for line in self.whiskers
            ],
            "spine_points": [
                [round(float(c), precision) for c in pt] for pt in self.spine_points
            ],
            "bounds": self.bounds(),
        }

    def to_obj(self) -> str:
        """Export as a portable Wavefront .obj mesh with vertex colors & normals."""
        lines = [
            f"# FabricaBio Parametric Organism 3D Mesh ({self.species_id}, {self.label})",
            f"# Vertices: {self.vertex_count}, Faces: {self.face_count}",
            "# Units: millimeters (+X anterior, +Y dorsal, +Z right lateral)",
            f"o organism_{self.species_id}_{self.label}",
        ]
        for v, c in zip(self.vertices, self.vertex_colors, strict=False):
            lines.append(
                f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"
            )
        for n in self.normals:
            lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
        for f in self.faces:
            i, j, k = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {i}//{i} {j}//{j} {k}//{k}")
        return "\n".join(lines) + "\n"


def _rgb01(rgb: tuple[int, int, int] | list[int]) -> np.ndarray:
    return np.array([rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0], dtype=np.float32)


def _catmull_rom_chain(points: np.ndarray, n_samples: int) -> np.ndarray:
    """Evaluate a smooth Catmull-Rom spline through 3D control points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts, n_samples, axis=0)
    p0 = 2.0 * pts[0] - pts[1]
    pn = 2.0 * pts[-1] - pts[-2]
    ext = np.vstack([p0[None, :], pts, pn[None, :]])
    n_seg = pts.shape[0] - 1
    u_all = np.linspace(0.0, float(n_seg), n_samples)
    out = np.zeros((n_samples, 3), dtype=np.float64)
    for k, u in enumerate(u_all):
        seg = min(int(math.floor(u)), n_seg - 1)
        t = u - seg
        P0, P1, P2, P3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        t2 = t * t
        t3 = t2 * t
        out[k] = 0.5 * (
            (2.0 * P1)
            + (-P0 + P2) * t
            + (2.0 * P0 - 5.0 * P1 + 4.0 * P2 - P3) * t2
            + (-P0 + 3.0 * P1 - 3.0 * P2 + P3) * t3
        )
    return out


def _compute_frames(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth (tangent, up, right) frames along a 3D curve."""
    n = centers.shape[0]
    tangents = np.zeros_like(centers)
    tangents[0] = centers[1] - centers[0]
    tangents[-1] = centers[-1] - centers[-2]
    if n > 2:
        tangents[1:-1] = centers[2:] - centers[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-8)

    rights = np.zeros_like(centers)
    ups = np.zeros_like(centers)
    world_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    world_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for i in range(n):
        t = tangents[i]
        if abs(np.dot(t, world_z)) < 0.92:
            up = np.cross(world_z, t)
            up_n = np.linalg.norm(up)
            if up_n < 1e-6:
                up = world_y.copy()
            else:
                up /= up_n
            right = np.cross(t, up)
            right /= max(np.linalg.norm(right), 1e-8)
        else:
            right = np.cross(t, world_y)
            right /= max(np.linalg.norm(right), 1e-8)
            up = np.cross(right, t)
            up /= max(np.linalg.norm(up), 1e-8)
        ups[i] = up
        rights[i] = right
    return tangents, ups, rights


class _MeshBuilder:
    """Accumulates triangulated sub-meshes with per-vertex colors."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._vcount = 0

    def add_part(self, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
        v = np.asarray(verts, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32) + self._vcount
        c = np.asarray(colors, dtype=np.float32)
        self._verts.append(v)
        self._faces.append(f)
        self._cols.append(c)
        self._vcount += v.shape[0]

    def add_lofted_tube(
        self,
        centers: np.ndarray,
        ry: np.ndarray,
        rz: np.ndarray,
        n_ring: int,
        color_fn: Any,
        *,
        cap_start: bool = True,
        cap_end: bool = True,
        ventral_bulge: np.ndarray | None = None,
        y_offsets: np.ndarray | None = None,
        dorsal_flatten: float = 0.0,
    ) -> None:
        """Loft a smooth closed tubular surface along a 3D centerline."""
        n_st = centers.shape[0]
        tangents, ups, rights = _compute_frames(centers)
        thetas = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
        cos_t = np.cos(thetas)  # right (+Z)
        sin_t = np.sin(thetas)  # up (+Y)

        verts = np.zeros((n_st * n_ring, 3), dtype=np.float64)
        cols = np.zeros((n_st * n_ring, 3), dtype=np.float32)

        for i in range(n_st):
            s = i / max(n_st - 1, 1)
            c_pt = centers[i].copy()
            if y_offsets is not None:
                c_pt = c_pt + ups[i] * y_offsets[i]
            vb = 0.0 if ventral_bulge is None else float(ventral_bulge[i])
            for j in range(n_ring):
                ct = cos_t[j]
                st = sin_t[j]
                local_z = ct * rz[i] * (1.0 + vb * max(0.0, -st) * 0.25)
                local_y = st * ry[i] * (
                    (1.0 + vb * 0.22) if st < 0.0 else (1.0 - dorsal_flatten * st * 0.12)
                )
                pt = c_pt + rights[i] * local_z + ups[i] * local_y
                idx = i * n_ring + j
                verts[idx] = pt
                cols[idx] = color_fn(s, float(thetas[j]), pt)

        faces: list[tuple[int, int, int]] = []
        for i in range(n_st - 1):
            r0 = i * n_ring
            r1 = (i + 1) * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                faces.append((r0 + j, r1 + j, r0 + jn))
                faces.append((r0 + jn, r1 + j, r1 + jn))

        extra_v: list[np.ndarray] = []
        extra_c: list[np.ndarray] = []
        base_extra = n_st * n_ring

        if cap_start:
            cap_pt = centers[0] - tangents[0] * (0.25 * (ry[0] + rz[0]))
            cap_col = color_fn(0.0, 0.0, cap_pt)
            cap_idx = base_extra + len(extra_v)
            extra_v.append(cap_pt)
            extra_c.append(cap_col)
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                faces.append((cap_idx, j, jn))

        if cap_end:
            cap_pt = centers[-1] + tangents[-1] * (0.25 * (ry[-1] + rz[-1]))
            cap_col = color_fn(1.0, 0.0, cap_pt)
            cap_idx = base_extra + len(extra_v)
            extra_v.append(cap_pt)
            extra_c.append(cap_col)
            r_last = (n_st - 1) * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                faces.append((cap_idx, r_last + jn, r_last + j))

        if extra_v:
            verts = np.vstack([verts, np.asarray(extra_v, dtype=np.float64)])
            cols = np.vstack([cols, np.asarray(extra_c, dtype=np.float32)])

        self.add_part(verts, np.asarray(faces, dtype=np.int32), cols)

    def add_ellipsoid(
        self,
        center: np.ndarray,
        radii: tuple[float, float, float],
        color_rgb: np.ndarray,
        *,
        n_lat: int = 8,
        n_lon: int = 12,
        rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
        color_fn: Any = None,
    ) -> None:
        """Add a smooth UV ellipsoid with optional Euler rotation (rx, ry, rz)."""
        rx, ry, rz = rot_euler
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
        R = Rz @ Ry @ Rx

        verts: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        top_local = np.array([0.0, radii[1], 0.0], dtype=np.float64)
        top_w = center + R @ top_local
        verts.append(top_w)
        cols.append(color_fn(0.0, 0.0, top_w) if color_fn else color_rgb)

        for ilat in range(1, n_lat):
            phi = math.pi * ilat / n_lat
            sp = math.sin(phi)
            cp = math.cos(phi)
            for ilon in range(n_lon):
                theta = 2.0 * math.pi * ilon / n_lon
                local = np.array(
                    [radii[0] * sp * math.cos(theta), radii[1] * cp, radii[2] * sp * math.sin(theta)],
                    dtype=np.float64,
                )
                w = center + R @ local
                verts.append(w)
                cols.append(color_fn(phi / math.pi, theta, w) if color_fn else color_rgb)

        bot_local = np.array([0.0, -radii[1], 0.0], dtype=np.float64)
        bot_w = center + R @ bot_local
        verts.append(bot_w)
        cols.append(color_fn(1.0, 0.0, bot_w) if color_fn else color_rgb)

        faces: list[tuple[int, int, int]] = []
        for ilon in range(n_lon):
            inext = (ilon + 1) % n_lon
            faces.append((0, 1 + inext, 1 + ilon))
        for ilat in range(n_lat - 2):
            r0 = 1 + ilat * n_lon
            r1 = 1 + (ilat + 1) * n_lon
            for ilon in range(n_lon):
                inext = (ilon + 1) % n_lon
                faces.append((r0 + ilon, r0 + inext, r1 + ilon))
                faces.append((r0 + inext, r1 + inext, r1 + ilon))
        bot_idx = len(verts) - 1
        r_last = 1 + (n_lat - 2) * n_lon
        for ilon in range(n_lon):
            inext = (ilon + 1) % n_lon
            faces.append((bot_idx, r_last + ilon, r_last + inext))

        self.add_part(np.asarray(verts), np.asarray(faces, dtype=np.int32), np.asarray(cols))

    def build(
        self,
        species_id: str,
        label: str,
        whiskers: list[list[tuple[float, float, float]]],
        spine_points: tuple[tuple[float, float, float], ...],
    ) -> OrganismSurfaceMesh:
        verts = np.vstack(self._verts).astype(np.float32)
        faces = np.vstack(self._faces).astype(np.int32)
        cols = np.clip(np.vstack(self._cols), 0.0, 1.0).astype(np.float32)

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vnorm = np.zeros_like(verts, dtype=np.float32)
        np.add.at(vnorm, faces[:, 0], fn)
        np.add.at(vnorm, faces[:, 1], fn)
        np.add.at(vnorm, faces[:, 2], fn)
        lengths = np.linalg.norm(vnorm, axis=1, keepdims=True)
        vnorm = vnorm / np.maximum(lengths, 1e-8)

        return OrganismSurfaceMesh(
            species_id=species_id,
            label=label,
            vertices=verts,
            normals=vnorm,
            faces=faces,
            vertex_colors=cols,
            whiskers=tuple(tuple(pt for pt in line) for line in whiskers),
            spine_points=spine_points,
        )


def _fur_variation(s: float, theta: float, amp: float = 0.045) -> float:
    """Deterministic subtle organic fur-tone modulation."""
    v = (
        math.sin(s * 31.0 + theta * 5.0) * 0.45
        + math.cos(s * 53.0 - theta * 7.0) * 0.35
        + math.sin(s * 17.0 + theta * 11.0) * 0.20
    )
    return 1.0 + amp * v


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    tt = max(0.0, min(1.0, float(t)))
    return a * (1.0 - tt) + b * tt


def build_mouse_mesh(
    geom: MouseMorphologyGeometry,
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Build a smooth lofted 3D surface mesh for a Mouse (Mus musculus) geometry."""
    hi = detail == "high"
    n_body_st = 32 if hi else 20
    n_body_ring = 20 if hi else 12
    n_limb_st = 9 if hi else 6
    n_limb_ring = 10 if hi else 7
    n_tail_st = 18 if hi else 11
    n_tail_ring = 8 if hi else 6
    n_ear_st = 10 if hi else 6
    n_ear_ring = 12 if hi else 8

    fur_cov = max(0.0, min(1.0, float(fur_coverage)))
    eye_open = max(0.0, min(1.0, float(eye_open_fraction)))
    ear_dev = max(0.25, min(1.0, float(ear_development)))

    coat_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.coat_rgb), fur_cov)
    belly_col = _blend(NEONATE_SKIN_RGB * 1.03, _rgb01(geom.belly_rgb), fur_cov)
    ear_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.ear_rgb), max(0.4, fur_cov))
    tail_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.tail_rgb), max(0.35, fur_cov))
    eye_col = _rgb01(geom.eye_rgb)
    lid_col = _blend(NEONATE_SKIN_RGB, coat_col, fur_cov * 0.7)

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.12, -geom.torso_radius_y_mm * 0.18, 0.0])
    nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.25, -geom.head_radius_mm * 0.16, 0.0])
    ctrl = np.vstack([rump_back[None, :], sp, nose_tip[None, :]])
    body_centers = _catmull_rom_chain(ctrl, n_body_st)

    fluff = 1.0 + max(0.0, (geom.fur_length_mm - 8.0) / 45.0) * 0.18 * fur_cov
    s_arr = np.linspace(0.0, 1.0, n_body_st)
    ry = np.zeros(n_body_st, dtype=np.float64)
    rz = np.zeros(n_body_st, dtype=np.float64)
    vbulge = np.zeros(n_body_st, dtype=np.float64)
    y_off = np.zeros(n_body_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if s < 0.12:
            u = s / 0.12
            p = math.sin(u * math.pi * 0.5) ** 0.72
            ry[i] = geom.torso_radius_y_mm * (0.28 + 0.64 * p) * fluff
            rz[i] = geom.torso_radius_z_mm * (0.26 + 0.68 * p) * fluff
            vbulge[i] = 0.25 * p
        elif s < 0.48:
            u = (s - 0.12) / 0.36
            swell = math.sin(u * math.pi)
            ry[i] = geom.torso_radius_y_mm * (0.92 + 0.14 * swell) * fluff
            rz[i] = geom.torso_radius_z_mm * (0.94 + 0.15 * swell) * fluff
            vbulge[i] = 0.30 + 0.22 * swell
            y_off[i] = -geom.torso_radius_y_mm * 0.08 * swell
        elif s < 0.66:
            u = (s - 0.48) / 0.18
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            neck_ry = max(geom.head_radius_mm * 0.80, geom.torso_radius_y_mm * 0.62)
            neck_rz = max(geom.head_radius_mm * 0.78, geom.torso_radius_z_mm * 0.60)
            ry[i] = (geom.torso_radius_y_mm * 0.92 * (1.0 - t) + neck_ry * t) * fluff
            rz[i] = (geom.torso_radius_z_mm * 0.94 * (1.0 - t) + neck_rz * t) * fluff
            vbulge[i] = 0.22 * (1.0 - t)
        elif s < 0.82:
            u = (s - 0.66) / 0.16
            dome = math.sin(u * math.pi)
            ry[i] = geom.head_radius_mm * (0.84 + 0.22 * dome) * (0.95 + 0.05 * fluff)
            rz[i] = geom.head_radius_mm * (0.82 + 0.20 * dome) * (0.95 + 0.05 * fluff)
            y_off[i] = geom.head_radius_mm * 0.06 * dome
        else:
            u = (s - 0.82) / 0.18
            taper = max(0.14, max(0.0, 1.0 - u) ** 0.78)
            ry[i] = geom.head_radius_mm * 0.84 * taper
            rz[i] = geom.head_radius_mm * 0.82 * taper
            y_off[i] = -geom.head_radius_mm * 0.16 * u

    def body_color(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
        dorsal = 0.5 * (math.sin(theta) + 1.0)
        base = _blend(belly_col, coat_col, dorsal ** 0.75)
        if s > 0.94:
            base = _blend(base, ear_col, (s - 0.94) / 0.06)
        return np.clip(base * _fur_variation(s, theta, 0.045 * fur_cov + 0.015), 0.0, 1.0)

    mb = _MeshBuilder()
    mb.add_lofted_tube(
        body_centers,
        ry,
        rz,
        n_body_ring,
        body_color,
        ventral_bulge=vbulge,
        y_offsets=y_off,
        dorsal_flatten=0.15,
    )

    head_idx = int(round(0.74 * (n_body_st - 1)))
    head_c = body_centers[head_idx]
    snout_c = body_centers[-1]
    hr = geom.head_radius_mm

    mb.add_ellipsoid(
        snout_c + np.array([hr * 0.08, -hr * 0.04, 0.0]),
        (hr * 0.18, hr * 0.16, hr * 0.18),
        ear_col * 0.96,
        n_lat=6 if hi else 4,
        n_lon=10 if hi else 6,
    )

    for sgn in (1.0, -1.0):
        ear_base = head_c + np.array([-geom.head_length_mm * 0.16, hr * 0.65, sgn * hr * 0.62])
        ear_len = geom.ear_length_mm * ear_dev
        ear_w = geom.ear_width_mm * ear_dev
        ear_ctrl = np.array(
            [
                ear_base,
                ear_base + np.array([-ear_len * 0.12, ear_len * 0.50, sgn * ear_len * 0.30]),
                ear_base + np.array([-ear_len * 0.24, ear_len * 0.96, sgn * ear_len * 0.52]),
            ],
            dtype=np.float64,
        )
        ear_pts = _catmull_rom_chain(ear_ctrl, n_ear_st)
        es = np.linspace(0.0, 1.0, n_ear_st)
        ear_ry = ear_w * (0.14 + 0.10 * np.sin(es * math.pi))
        ear_rz = ear_w * (0.24 + 0.36 * np.sin(np.power(es, 0.72) * math.pi))

        def ear_color_fn(s: float, theta: float, pt: np.ndarray, _sgn: float = sgn) -> np.ndarray:
            inner = max(0.0, math.cos(theta) * (-_sgn) * 0.5 + 0.5)
            c = _blend(ear_col * 0.86, np.clip(ear_col * 1.12, 0.0, 1.0), inner * (1.0 - 0.35 * s))
            return np.clip(c, 0.0, 1.0)

        mb.add_lofted_tube(ear_pts, ear_ry, ear_rz, n_ear_ring, ear_color_fn)

    for sgn in (1.0, -1.0):
        eye_pos = head_c + np.array([geom.head_length_mm * 0.24, hr * 0.22, sgn * hr * 0.72])
        if eye_open < 0.35:
            mb.add_ellipsoid(
                eye_pos,
                (hr * 0.20, hr * 0.08, hr * 0.14),
                lid_col * 0.82,
                n_lat=5,
                n_lon=8,
            )
        else:
            er = hr * (0.16 + 0.08 * eye_open)
            mb.add_ellipsoid(
                eye_pos,
                (er, er * (0.55 + 0.45 * eye_open), er * 0.88),
                eye_col,
                n_lat=7 if hi else 5,
                n_lon=10 if hi else 7,
            )

    thorax_idx = int(round(0.52 * (n_body_st - 1)))
    pelvis_idx = int(round(0.24 * (n_body_st - 1)))
    tx = body_centers[thorax_idx]
    px = body_centers[pelvis_idx]
    lr = geom.limb_radius_mm

    for sgn in (1.0, -1.0):
        sh = np.array([tx[0] + geom.torso_length_mm * 0.05, max(lr * 2.2, tx[1] - geom.torso_radius_y_mm * 0.45), sgn * geom.torso_radius_z_mm * 0.62])
        el = np.array([sh[0] - lr * 0.55, sh[1] * 0.54, sgn * geom.torso_radius_z_mm * 0.68])
        wr = np.array([sh[0] + lr * 0.55, lr * 0.72, sgn * geom.torso_radius_z_mm * 0.66])
        pw = np.array([sh[0] + lr * 2.1, lr * 0.42, sgn * geom.torso_radius_z_mm * 0.66])
        fl_pts = _catmull_rom_chain(np.vstack([sh, el, wr, pw]), n_limb_st)
        ls = np.linspace(0.0, 1.0, n_limb_st)
        fl_ry = lr * (1.35 * (1.0 - 0.55 * ls) + 0.15 * np.exp(-((ls - 0.85) / 0.15) ** 2))
        fl_rz = lr * (1.15 * (1.0 - 0.42 * ls) + 0.30 * np.exp(-((ls - 0.90) / 0.14) ** 2))

        def fore_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            return _blend(coat_col, ear_col, max(0.0, (s - 0.68) / 0.32))

        mb.add_lofted_tube(fl_pts, fl_ry, fl_rz, n_limb_ring, fore_col)

        hp = np.array([px[0] - geom.torso_length_mm * 0.02, max(lr * 2.6, px[1] - geom.torso_radius_y_mm * 0.32), sgn * geom.torso_radius_z_mm * 0.72])
        kn = np.array([hp[0] + lr * 0.85, hp[1] * 0.58, sgn * geom.torso_radius_z_mm * 0.82])
        ak = np.array([hp[0] - lr * 0.45, lr * 0.82, sgn * geom.torso_radius_z_mm * 0.78])
        hpw = np.array([hp[0] + lr * 2.6, lr * 0.44, sgn * geom.torso_radius_z_mm * 0.78])
        hl_pts = _catmull_rom_chain(np.vstack([hp, kn, ak, hpw]), n_limb_st)
        hl_ry = lr * (1.85 * (1.0 - 0.62 * ls) + 0.16 * np.exp(-((ls - 0.88) / 0.14) ** 2))
        hl_rz = lr * (1.45 * (1.0 - 0.48 * ls) + 0.35 * np.exp(-((ls - 0.92) / 0.14) ** 2))

        def hind_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            return _blend(coat_col, ear_col, max(0.0, (s - 0.70) / 0.30))

        mb.add_lofted_tube(hl_pts, hl_ry, hl_rz, n_limb_ring, hind_col)

    tp = np.asarray(geom.tail_points, dtype=np.float64)
    if tp.shape[0] >= 2 and geom.tail_length_mm > 1.0:
        tail_pts = _catmull_rom_chain(tp, n_tail_st)
        ts = np.linspace(0.0, 1.0, n_tail_st)
        t_rad = geom.tail_base_radius_mm * (1.0 - ts) + geom.tail_tip_radius_mm * ts
        t_rad = np.maximum(t_rad, 0.25)

        def tail_col_fn(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            ring = 1.0 + 0.04 * math.sin(s * 55.0)
            return np.clip(_blend(coat_col, tail_col, min(1.0, s * 2.5)) * ring, 0.0, 1.0)

        mb.add_lofted_tube(tail_pts, t_rad, t_rad, n_tail_ring, tail_col_fn)

    whiskers: list[list[tuple[float, float, float]]] = []
    w_len = geom.head_length_mm * (0.45 + 0.40 * fur_cov)
    for sgn in (1.0, -1.0):
        for k in range(4):
            a_y = -0.18 + k * 0.13
            a_x = -0.10 + k * 0.09
            p0 = snout_c + np.array([-geom.snout_length_mm * 0.28, -hr * 0.12 + k * hr * 0.06, sgn * hr * 0.34])
            p1 = p0 + np.array([w_len * a_x * 0.5, w_len * a_y * 0.45, sgn * w_len * 0.55])
            p2 = p0 + np.array([w_len * (a_x - 0.18), w_len * (a_y - 0.12), sgn * w_len * 1.0])
            whiskers.append([tuple(float(c) for c in p0), tuple(float(c) for c in p1), tuple(float(c) for c in p2)])

    return mb.build("mouse", geom.label, whiskers, geom.spine_points)


def build_rabbit_mesh(
    geom: RabbitMorphologyGeometry,
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Build a smooth lofted 3D surface mesh for a Rabbit (Oryctolagus cuniculus) geometry."""
    hi = detail == "high"
    n_body_st = 34 if hi else 22
    n_body_ring = 22 if hi else 12
    n_limb_st = 10 if hi else 6
    n_limb_ring = 10 if hi else 7
    n_ear_st = 14 if hi else 9
    n_ear_ring = 12 if hi else 8

    fur_cov = max(0.0, min(1.0, float(fur_coverage)))
    eye_open = max(0.0, min(1.0, float(eye_open_fraction)))
    ear_dev = max(0.22, min(1.0, float(ear_development)))

    coat_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.coat_rgb), fur_cov)
    belly_col = _blend(NEONATE_SKIN_RGB * 1.03, _rgb01(geom.belly_rgb), fur_cov)
    point_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.point_rgb), fur_cov)
    ear_in_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.ear_inner_rgb), max(0.35, fur_cov))
    tail_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.tail_rgb), fur_cov)
    eye_col = _rgb01(geom.eye_rgb)
    lid_col = _blend(NEONATE_SKIN_RGB, coat_col, fur_cov * 0.7)
    is_himalayan = bool(np.linalg.norm(_rgb01(geom.point_rgb) - _rgb01(geom.coat_rgb)) > 0.15)

    if geom.fur_style == "angora":
        fluff = 1.0 + 0.22 * fur_cov
    elif geom.fur_style == "rex":
        fluff = 0.96
    else:
        fluff = 1.0 + max(0.0, (geom.fur_length_mm - 28.0) / 140.0) * 0.14 * fur_cov

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.14, -geom.torso_radius_y_mm * 0.12, 0.0])
    nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.30, -geom.head_radius_mm * 0.10, 0.0])
    ctrl = np.vstack([rump_back[None, :], sp, nose_tip[None, :]])
    body_centers = _catmull_rom_chain(ctrl, n_body_st)

    s_arr = np.linspace(0.0, 1.0, n_body_st)
    ry = np.zeros(n_body_st, dtype=np.float64)
    rz = np.zeros(n_body_st, dtype=np.float64)
    vbulge = np.zeros(n_body_st, dtype=np.float64)
    y_off = np.zeros(n_body_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if s < 0.14:
            u = s / 0.14
            p = math.sin(u * math.pi * 0.5) ** 0.65
            ry[i] = geom.torso_radius_y_mm * (0.28 + 0.72 * p) * fluff
            rz[i] = geom.torso_radius_z_mm * (0.28 + 0.74 * p) * fluff
            vbulge[i] = 0.32 * p
        elif s < 0.46:
            u = (s - 0.14) / 0.32
            swell = math.sin(u * math.pi)
            ry[i] = geom.torso_radius_y_mm * (0.98 + 0.12 * swell) * fluff
            rz[i] = geom.torso_radius_z_mm * (1.00 + 0.14 * swell) * fluff
            vbulge[i] = 0.36 + 0.20 * swell
            y_off[i] = -geom.torso_radius_y_mm * 0.06 * swell
        elif s < 0.66:
            u = (s - 0.46) / 0.20
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            neck_ry = max(geom.head_radius_mm * 0.82, geom.torso_radius_y_mm * 0.56)
            neck_rz = max(geom.head_radius_mm * 0.78, geom.torso_radius_z_mm * 0.54)
            ry[i] = (geom.torso_radius_y_mm * 0.96 * (1.0 - t) + neck_ry * t) * fluff
            rz[i] = (geom.torso_radius_z_mm * 0.98 * (1.0 - t) + neck_rz * t) * fluff
            vbulge[i] = 0.24 * (1.0 - t)
        elif s < 0.84:
            u = (s - 0.66) / 0.18
            dome = math.sin(u * math.pi)
            ry[i] = geom.head_radius_mm * (0.86 + 0.24 * dome) * (0.95 + 0.05 * fluff)
            rz[i] = geom.head_radius_mm * (0.84 + 0.26 * dome) * (0.95 + 0.05 * fluff)
            vbulge[i] = 0.18 * dome
            y_off[i] = geom.head_radius_mm * 0.08 * dome
        else:
            u = (s - 0.84) / 0.16
            taper = max(0.26, max(0.0, 1.0 - u) ** 0.58)
            ry[i] = geom.head_radius_mm * 0.84 * taper
            rz[i] = geom.head_radius_mm * 0.80 * taper
            y_off[i] = -geom.head_radius_mm * 0.10 * u

    def body_color(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
        dorsal = 0.5 * (math.sin(theta) + 1.0)
        base = _blend(belly_col, coat_col, dorsal ** 0.72)
        if is_himalayan and s > 0.84:
            pt_t = ((s - 0.84) / 0.16) ** 1.25
            base = _blend(base, point_col, pt_t)
        amp = 0.025 if geom.fur_style == "rex" else (0.065 if geom.fur_style == "angora" else 0.045)
        return np.clip(base * _fur_variation(s, theta, amp * fur_cov + 0.015), 0.0, 1.0)

    mb = _MeshBuilder()
    mb.add_lofted_tube(
        body_centers,
        ry,
        rz,
        n_body_ring,
        body_color,
        ventral_bulge=vbulge,
        y_offsets=y_off,
        dorsal_flatten=0.10,
    )

    head_idx = int(round(0.75 * (n_body_st - 1)))
    head_c = body_centers[head_idx]
    snout_c = body_centers[-1]
    hr = geom.head_radius_mm

    nose_col = point_col if is_himalayan else ear_in_col
    mb.add_ellipsoid(
        snout_c + np.array([hr * 0.10, -hr * 0.02, 0.0]),
        (hr * 0.18, hr * 0.16, hr * 0.22),
        nose_col,
        n_lat=6 if hi else 4,
        n_lon=10 if hi else 6,
    )

    for sgn, raw_pts in ((-1.0, geom.ear_left_points), (1.0, geom.ear_right_points)):
        ep = np.asarray(raw_pts, dtype=np.float64)
        if ep.shape[0] < 2:
            continue
        base_pt = ep[0]
        scaled_ep = base_pt + (ep - base_pt) * ear_dev
        ear_pts = _catmull_rom_chain(scaled_ep, n_ear_st)
        es = np.linspace(0.0, 1.0, n_ear_st)
        ew = geom.ear_width_mm * (0.45 + 0.55 * ear_dev)
        ear_ry = ew * (0.12 + 0.08 * np.sin(es * math.pi)) * (1.0 - 0.55 * es)
        ear_rz = ew * (0.28 + 0.34 * np.sin(np.power(es, 0.65) * math.pi)) * (1.0 - 0.45 * es ** 1.5)
        ear_ry = np.maximum(ear_ry, 1.2)
        ear_rz = np.maximum(ear_rz, 2.0)

        def ear_color_fn(s: float, theta: float, pt: np.ndarray, _sgn: float = sgn) -> np.ndarray:
            inner = max(0.0, math.sin(theta) * 0.6 + 0.4) * (1.0 - 0.45 * s)
            outer = _blend(coat_col, point_col, (s ** 0.85)) if is_himalayan else coat_col
            inner_c = _blend(ear_in_col, point_col, 0.55 * (s ** 1.2)) if is_himalayan else ear_in_col
            return np.clip(_blend(outer, inner_c, inner * 0.72), 0.0, 1.0)

        mb.add_lofted_tube(ear_pts, ear_ry, ear_rz, n_ear_ring, ear_color_fn)

    for sgn in (1.0, -1.0):
        eye_pos = head_c + np.array([geom.head_length_mm * 0.16, hr * 0.24, sgn * hr * 0.78])
        if eye_open < 0.35:
            mb.add_ellipsoid(
                eye_pos,
                (hr * 0.20, hr * 0.07, hr * 0.14),
                lid_col * 0.82,
                n_lat=5,
                n_lon=8,
            )
        else:
            er = hr * (0.16 + 0.07 * eye_open)
            mb.add_ellipsoid(
                eye_pos,
                (er, er * (0.55 + 0.45 * eye_open), er * 0.85),
                eye_col,
                n_lat=7 if hi else 5,
                n_lon=10 if hi else 7,
            )

    thorax_idx = int(round(0.54 * (n_body_st - 1)))
    pelvis_idx = int(round(0.22 * (n_body_st - 1)))
    tx = body_centers[thorax_idx]
    px = body_centers[pelvis_idx]
    lr = geom.limb_radius_mm
    paw_col = point_col if is_himalayan else _blend(coat_col, belly_col, 0.45)

    for sgn in (1.0, -1.0):
        sh = np.array([tx[0] + geom.torso_length_mm * 0.04, max(lr * 2.4, tx[1] - geom.torso_radius_y_mm * 0.42), sgn * geom.torso_radius_z_mm * 0.56])
        el = np.array([sh[0] - lr * 0.50, sh[1] * 0.52, sgn * geom.torso_radius_z_mm * 0.62])
        wr = np.array([sh[0] + lr * 0.60, lr * 0.78, sgn * geom.torso_radius_z_mm * 0.58])
        pw = np.array([sh[0] + lr * 2.20, lr * 0.46, sgn * geom.torso_radius_z_mm * 0.58])
        fl_pts = _catmull_rom_chain(np.vstack([sh, el, wr, pw]), n_limb_st)
        ls = np.linspace(0.0, 1.0, n_limb_st)
        fl_ry = lr * (1.30 * (1.0 - 0.52 * ls) + 0.16 * np.exp(-((ls - 0.88) / 0.14) ** 2))
        fl_rz = lr * (1.10 * (1.0 - 0.40 * ls) + 0.28 * np.exp(-((ls - 0.90) / 0.14) ** 2))

        def fore_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            return _blend(coat_col, paw_col, max(0.0, (s - 0.62) / 0.38))

        mb.add_lofted_tube(fl_pts, fl_ry, fl_rz, n_limb_ring, fore_col)

        hp = np.array([px[0] - geom.torso_length_mm * 0.02, max(lr * 3.0, px[1] - geom.torso_radius_y_mm * 0.18), sgn * geom.torso_radius_z_mm * 0.76])
        kn = np.array([hp[0] + geom.torso_length_mm * 0.14, hp[1] * 0.64, sgn * geom.torso_radius_z_mm * 0.90])
        ak = np.array([hp[0] - geom.torso_length_mm * 0.06, lr * 0.92, sgn * geom.torso_radius_z_mm * 0.82])
        hpw = np.array([hp[0] + geom.hindlimb_length_mm * 0.34, lr * 0.52, sgn * geom.torso_radius_z_mm * 0.82])
        hl_pts = _catmull_rom_chain(np.vstack([hp, kn, ak, hpw]), n_limb_st)
        hl_ry = lr * (2.35 * (1.0 - 0.66 * ls) + 0.18 * np.exp(-((ls - 0.90) / 0.14) ** 2))
        hl_rz = lr * (1.75 * (1.0 - 0.52 * ls) + 0.34 * np.exp(-((ls - 0.92) / 0.14) ** 2))

        def hind_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            return _blend(coat_col, paw_col, max(0.0, (s - 0.64) / 0.36))

        mb.add_lofted_tube(hl_pts, hl_ry, hl_rz, n_limb_ring, hind_col)

    tr = geom.tail_radius_mm * (0.65 + 0.35 * fur_cov)
    tail_base = body_centers[0] + np.array([-tr * 0.65, geom.torso_radius_y_mm * 0.24, 0.0])
    t_col = point_col if is_himalayan else tail_col
    mb.add_ellipsoid(
        tail_base,
        (tr * 1.15, tr * 1.18, tr * 1.08),
        t_col,
        n_lat=8 if hi else 5,
        n_lon=10 if hi else 7,
    )
    mb.add_ellipsoid(
        tail_base + np.array([-tr * 0.48, tr * 0.42, 0.0]),
        (tr * 0.82, tr * 0.88, tr * 0.78),
        np.clip(t_col * 1.05, 0.0, 1.0),
        n_lat=7 if hi else 5,
        n_lon=8 if hi else 6,
    )

    whiskers: list[list[tuple[float, float, float]]] = []
    w_len = geom.head_length_mm * (0.42 + 0.38 * fur_cov)
    is_rex = geom.fur_style == "rex"
    for sgn in (1.0, -1.0):
        for k in range(4):
            a_y = -0.16 + k * 0.12
            a_x = -0.06 + k * 0.08
            p0 = snout_c + np.array([-geom.snout_length_mm * 0.24, -hr * 0.08 + k * hr * 0.06, sgn * hr * 0.38])
            if is_rex:
                p1 = p0 + np.array([w_len * a_x * 0.45, w_len * (a_y + 0.18) * 0.45, sgn * w_len * 0.42])
                p2 = p0 + np.array([w_len * (a_x - 0.12), w_len * (a_y - 0.16), sgn * w_len * 0.70])
                p3 = p0 + np.array([w_len * (a_x - 0.05), w_len * (a_y + 0.10), sgn * w_len * 0.86])
                whiskers.append([tuple(float(c) for c in p) for p in (p0, p1, p2, p3)])
            else:
                p1 = p0 + np.array([w_len * a_x * 0.5, w_len * a_y * 0.45, sgn * w_len * 0.55])
                p2 = p0 + np.array([w_len * (a_x - 0.16), w_len * (a_y - 0.12), sgn * w_len * 0.98])
                whiskers.append([tuple(float(c) for c in p) for p in (p0, p1, p2)])

    return mb.build("rabbit", geom.label, whiskers, geom.spine_points)


def build_cat_mesh(
    geom: CatMorphologyGeometry,
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Build a smooth lofted 3D surface mesh for a Cat (Felis catus) geometry."""
    hi = detail == "high"
    n_body_st = 34 if hi else 22
    n_body_ring = 22 if hi else 12
    n_limb_st = 10 if hi else 6
    n_limb_ring = 10 if hi else 7
    n_tail_st = 16 if hi else 10
    n_tail_ring = 10 if hi else 6

    fur_cov = max(0.0, min(1.0, float(fur_coverage)))
    eye_open = max(0.0, min(1.0, float(eye_open_fraction)))
    ear_dev = max(0.30, min(1.0, float(ear_development)))

    coat_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.coat_rgb), fur_cov)
    belly_col = _blend(NEONATE_SKIN_RGB * 1.03, _rgb01(geom.belly_rgb), fur_cov)
    point_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.point_rgb), fur_cov)
    stripe_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.stripe_rgb), fur_cov)
    ear_in_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.ear_inner_rgb), max(0.35, fur_cov))
    tail_col = _blend(NEONATE_SKIN_RGB, _rgb01(geom.tail_rgb), fur_cov)
    eye_col = _rgb01(geom.eye_rgb)
    lid_col = _blend(NEONATE_SKIN_RGB, coat_col, fur_cov * 0.7)

    is_siamese = geom.coat_pattern == "siamese"
    is_tabby = geom.coat_pattern == "tabby"
    is_hairless = geom.fur_style == "hairless"

    fluff = 1.14 if geom.fur_style == "longhair" else (0.94 if is_hairless else 1.0)

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    rump_back = sp[0] + np.array([-geom.torso_length_mm * 0.12, -geom.torso_radius_y_mm * 0.08, 0.0])
    nose_tip = sp[-1] + np.array([geom.snout_length_mm * 0.34, -geom.head_radius_mm * 0.12, 0.0])
    ctrl = np.vstack([rump_back[None, :], sp, nose_tip[None, :]])
    body_centers = _catmull_rom_chain(ctrl, n_body_st)

    s_arr = np.linspace(0.0, 1.0, n_body_st)
    ry = np.zeros(n_body_st, dtype=np.float64)
    rz = np.zeros(n_body_st, dtype=np.float64)
    vbulge = np.zeros(n_body_st, dtype=np.float64)
    y_off = np.zeros(n_body_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if s < 0.14:
            u = s / 0.14
            p = math.sin(u * math.pi * 0.5) ** 0.65
            ry[i] = geom.torso_radius_y_mm * (0.30 + 0.66 * p) * fluff
            rz[i] = geom.torso_radius_z_mm * (0.30 + 0.68 * p) * fluff
        elif s < 0.54:
            u = (s - 0.14) / 0.40
            # Supple feline chest & tucked waist
            waist = 0.92 + 0.14 * math.sin(u * math.pi)
            ry[i] = geom.torso_radius_y_mm * waist * fluff
            rz[i] = geom.torso_radius_z_mm * (0.94 + 0.12 * math.sin(u * math.pi)) * fluff
            vbulge[i] = 0.20 * math.sin(u * math.pi)
        elif s < 0.72:
            u = (s - 0.54) / 0.18
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            neck_ry = max(geom.head_radius_mm * 0.66, geom.torso_radius_y_mm * 0.52)
            neck_rz = max(geom.head_radius_mm * 0.62, geom.torso_radius_z_mm * 0.52)
            ry[i] = (geom.torso_radius_y_mm * 0.92 * (1.0 - t) + neck_ry * t) * fluff
            rz[i] = (geom.torso_radius_z_mm * 0.92 * (1.0 - t) + neck_rz * t) * fluff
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

    def body_color(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
        dorsal = 0.5 * (math.sin(theta) + 1.0)
        base = _blend(belly_col, coat_col, dorsal ** 0.75)
        if is_siamese and s > 0.82:
            pt_t = ((s - 0.82) / 0.18) ** 1.15
            base = _blend(base, point_col, pt_t)
        elif is_tabby and 0.08 < s < 0.86:
            # Mackerel tabby vertical bands along torso/flanks
            band = 0.5 + 0.5 * math.sin(s * 54.0 + 0.8 * math.cos(theta))
            if band > 0.68 and dorsal > 0.30:
                base = _blend(base, stripe_col, ((band - 0.68) / 0.32) * 0.68 * dorsal)
        amp = 0.015 if is_hairless else (0.055 if geom.fur_style == "longhair" else 0.038)
        return np.clip(base * _fur_variation(s, theta, amp * fur_cov + 0.01), 0.0, 1.0)

    mb = _MeshBuilder()
    mb.add_lofted_tube(
        body_centers,
        ry,
        rz,
        n_body_ring,
        body_color,
        ventral_bulge=vbulge,
        y_offsets=y_off,
        dorsal_flatten=0.06,
    )

    head_idx = int(round(0.80 * (n_body_st - 1)))
    head_c = body_centers[head_idx]
    snout_c = body_centers[-1]
    hr = geom.head_radius_mm

    # Feline nose leather
    nose_col = point_col if is_siamese else ear_in_col
    mb.add_ellipsoid(
        snout_c + np.array([hr * 0.08, -hr * 0.02, 0.0]),
        (hr * 0.16, hr * 0.14, hr * 0.18),
        nose_col,
        n_lat=6 if hi else 4,
        n_lon=8 if hi else 6,
    )

    # Triangular upright feline ears
    el = geom.ear_length_mm * ear_dev
    ew = geom.ear_width_mm * ear_dev
    for sgn in (1.0, -1.0):
        e0 = head_c + np.array([-hr * 0.12, hr * 0.72, sgn * hr * 0.56])
        e1 = e0 + np.array([el * 0.08, el * 0.58, sgn * el * 0.22])
        e2 = e0 + np.array([el * 0.14, el * 1.04, sgn * el * 0.34])
        ear_pts = _catmull_rom_chain(np.vstack([e0, e1, e2]), 8 if hi else 5)
        es = np.linspace(0.0, 1.0, ear_pts.shape[0])
        ear_ry = np.maximum(1.5, ew * 0.18 * (1.0 - 0.78 * es))
        ear_rz = np.maximum(2.0, ew * 0.44 * (1.0 - 0.82 * es))

        def ear_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            outer = _blend(coat_col, point_col, s ** 0.7) if is_siamese else coat_col
            inner = max(0.0, math.sin(theta) * 0.5 + 0.5) * (1.0 - 0.55 * s)
            return np.clip(_blend(outer, ear_in_col, inner * 0.58), 0.0, 1.0)

        mb.add_lofted_tube(ear_pts, ear_ry, ear_rz, 8 if hi else 6, ear_col)

    # Forward-facing feline eyes
    for sgn in (1.0, -1.0):
        eye_pos = head_c + np.array([hr * 0.72, hr * 0.18, sgn * hr * 0.50])
        if eye_open < 0.35:
            mb.add_ellipsoid(eye_pos, (hr * 0.14, hr * 0.06, hr * 0.16), lid_col * 0.85, n_lat=5, n_lon=7)
        else:
            er = hr * (0.18 + 0.05 * eye_open)
            mb.add_ellipsoid(eye_pos, (er * 0.78, er * 0.92, er * 0.88), eye_col, n_lat=7 if hi else 5, n_lon=9 if hi else 6)

    # Slender athletic feline forelimbs & hindlimbs
    thorax_idx = int(round(0.56 * (n_body_st - 1)))
    pelvis_idx = int(round(0.18 * (n_body_st - 1)))
    tx = body_centers[thorax_idx]
    px = body_centers[pelvis_idx]
    lr = geom.limb_radius_mm
    paw_col = point_col if is_siamese else _blend(coat_col, belly_col, 0.30)

    for sgn in (1.0, -1.0):
        # Forelimb
        sh = np.array([tx[0] + geom.torso_length_mm * 0.05, tx[1] - geom.torso_radius_y_mm * 0.25, sgn * geom.torso_radius_z_mm * 0.64])
        el_pt = np.array([sh[0] - lr * 0.55, sh[1] * 0.55, sgn * geom.torso_radius_z_mm * 0.66])
        wr = np.array([sh[0] + lr * 0.20, lr * 1.10, sgn * geom.torso_radius_z_mm * 0.62])
        pw = np.array([sh[0] + lr * 1.65, lr * 0.52, sgn * geom.torso_radius_z_mm * 0.62])
        fl_pts = _catmull_rom_chain(np.vstack([sh, el_pt, wr, pw]), n_limb_st)
        ls = np.linspace(0.0, 1.0, n_limb_st)
        fl_ry = lr * (1.28 * (1.0 - 0.44 * ls) + 0.18 * np.exp(-((ls - 0.92) / 0.12) ** 2))
        fl_rz = lr * (1.08 * (1.0 - 0.36 * ls) + 0.22 * np.exp(-((ls - 0.92) / 0.12) ** 2))

        def limb_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            return _blend(coat_col, paw_col, max(0.0, (s - 0.55) / 0.45))

        mb.add_lofted_tube(fl_pts, fl_ry, fl_rz, n_limb_ring, limb_col)

        # Hindlimb (powerful athletic feline leg)
        hp = np.array([px[0], px[1] - geom.torso_radius_y_mm * 0.12, sgn * geom.torso_radius_z_mm * 0.72])
        kn = np.array([hp[0] + geom.torso_length_mm * 0.10, hp[1] * 0.62, sgn * geom.torso_radius_z_mm * 0.76])
        hk = np.array([hp[0] - geom.torso_length_mm * 0.10, hp[1] * 0.26, sgn * geom.torso_radius_z_mm * 0.70])
        hpw = np.array([hp[0] + lr * 1.35, lr * 0.52, sgn * geom.torso_radius_z_mm * 0.68])
        hl_pts = _catmull_rom_chain(np.vstack([hp, kn, hk, hpw]), n_limb_st)
        hl_ry = lr * (1.68 * (1.0 - 0.56 * ls) + 0.18 * np.exp(-((ls - 0.92) / 0.12) ** 2))
        hl_rz = lr * (1.32 * (1.0 - 0.44 * ls) + 0.24 * np.exp(-((ls - 0.92) / 0.12) ** 2))
        mb.add_lofted_tube(hl_pts, hl_ry, hl_rz, n_limb_ring, limb_col)

    # Graceful feline tail (or short Manx bobtail)
    tp = np.asarray(geom.tail_points, dtype=np.float64)
    if tp.shape[0] >= 2:
        t_pts = _catmull_rom_chain(tp, n_tail_st)
        ts = np.linspace(0.0, 1.0, n_tail_st)
        t_rad = np.maximum(2.5, geom.tail_radius_mm * (1.05 - 0.45 * ts))

        def tail_color_fn(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            if is_siamese:
                return _blend(coat_col, point_col, 0.35 + 0.65 * s)
            if is_tabby:
                ring = 0.5 + 0.5 * math.sin(s * 34.0)
                return _blend(tail_col, stripe_col, 0.55 if ring > 0.58 else 0.0)
            return tail_col

        mb.add_lofted_tube(t_pts, t_rad, t_rad, n_tail_ring, tail_color_fn)

    # Feline whiskers
    whiskers: list[list[tuple[float, float, float]]] = []
    if not is_hairless:
        w_len = geom.head_length_mm * (0.48 + 0.32 * fur_cov)
        for sgn in (1.0, -1.0):
            for k in range(4):
                a_y = -0.14 + k * 0.10
                p0 = snout_c + np.array([-geom.snout_length_mm * 0.20, -hr * 0.10 + k * hr * 0.06, sgn * hr * 0.36])
                p1 = p0 + np.array([w_len * 0.04, w_len * a_y * 0.4, sgn * w_len * 0.55])
                p2 = p0 + np.array([-w_len * 0.10, w_len * (a_y - 0.08), sgn * w_len * 0.98])
                whiskers.append([tuple(float(c) for c in p) for p in (p0, p1, p2)])

    return mb.build("cat", geom.label, whiskers, geom.spine_points)


def build_horse_mesh(
    geom: HorseMorphologyGeometry,
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Build a smooth lofted 3D surface mesh for a Horse (Equus caballus) geometry."""
    hi = detail == "high"
    n_body_st = 38 if hi else 24
    n_body_ring = 22 if hi else 12
    n_limb_st = 12 if hi else 7
    n_limb_ring = 10 if hi else 7
    n_tail_st = 14 if hi else 9
    n_tail_ring = 10 if hi else 6

    coat_col = _rgb01(geom.coat_rgb)
    belly_col = _rgb01(geom.belly_rgb)
    point_col = _rgb01(geom.point_rgb)
    mane_col = _rgb01(geom.mane_rgb)
    hoof_col = _rgb01(geom.hoof_rgb)
    ear_in_col = _rgb01(geom.ear_inner_rgb)
    eye_col = _rgb01(geom.eye_rgb)
    white_col = np.array([0.96, 0.95, 0.93], dtype=np.float32)

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    croup_back = sp[0] + np.array([-geom.torso_length_mm * 0.14, -geom.torso_radius_y_mm * 0.08, 0.0])
    muzzle_tip = sp[-1] + np.array([geom.snout_length_mm * 0.14, -geom.head_radius_mm * 0.18, 0.0])
    ctrl = np.vstack([croup_back[None, :], sp, muzzle_tip[None, :]])
    body_centers = _catmull_rom_chain(ctrl, n_body_st)

    s_arr = np.linspace(0.0, 1.0, n_body_st)
    ry = np.zeros(n_body_st, dtype=np.float64)
    rz = np.zeros(n_body_st, dtype=np.float64)
    vbulge = np.zeros(n_body_st, dtype=np.float64)
    y_off = np.zeros(n_body_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if s < 0.14:
            u = s / 0.14
            p = math.sin(u * math.pi * 0.5) ** 0.65
            ry[i] = geom.torso_radius_y_mm * (0.34 + 0.64 * p)
            rz[i] = geom.torso_radius_z_mm * (0.32 + 0.66 * p)
        elif s < 0.52:
            # Deep equine chest & barrel torso
            u = (s - 0.14) / 0.38
            swell = math.sin(u * math.pi)
            ry[i] = geom.torso_radius_y_mm * (0.94 + 0.14 * swell)
            rz[i] = geom.torso_radius_z_mm * (0.94 + 0.12 * swell)
            vbulge[i] = 0.28 * swell
            y_off[i] = -geom.torso_radius_y_mm * 0.05 * swell
        elif s < 0.76:
            # Long muscular arched equine neck
            u = (s - 0.52) / 0.24
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            ry[i] = geom.torso_radius_y_mm * (0.86 * (1.0 - t) + 0.44 * t)
            rz[i] = geom.torso_radius_z_mm * (0.76 * (1.0 - t) + 0.38 * t)
        elif s < 0.87:
            # Equine cranium / cheek
            u = (s - 0.76) / 0.11
            dome = math.sin(u * math.pi)
            ry[i] = geom.head_radius_mm * (0.88 + 0.26 * dome)
            rz[i] = geom.head_radius_mm * (0.74 + 0.22 * dome)
        else:
            # Elongated tapering equine muzzle
            u = (s - 0.87) / 0.13
            taper = max(0.46, 1.0 - 0.52 * u)
            ry[i] = geom.head_radius_mm * 0.82 * taper
            rz[i] = geom.head_radius_mm * 0.66 * taper

    def body_color(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
        dorsal = 0.5 * (math.sin(theta) + 1.0)
        base = _blend(belly_col, coat_col, dorsal ** 0.70)
        if s > 0.94:
            # Darker muzzle velvet
            base = _blend(base, point_col, ((s - 0.94) / 0.06) * 0.55)
        if geom.is_tobiano:
            # Classic tobiano white patches over flanks & dorsal saddle
            patch = math.sin(s * 14.0 + 0.7) * math.cos(theta * 1.4 - 0.4)
            if (0.18 < s < 0.48 and patch > 0.18) or (0.52 < s < 0.64 and dorsal > 0.55):
                base = white_col
        return np.clip(base * _fur_variation(s, theta, 0.025), 0.0, 1.0)

    mb = _MeshBuilder()
    mb.add_lofted_tube(
        body_centers,
        ry,
        rz,
        n_body_ring,
        body_color,
        ventral_bulge=vbulge,
        y_offsets=y_off,
        dorsal_flatten=0.04,
    )

    # Flowing mane ridge along neck crest
    neck_start = int(round(0.50 * (n_body_st - 1)))
    neck_end = int(round(0.79 * (n_body_st - 1)))
    mane_pts = body_centers[neck_start : neck_end + 1].copy()
    for k in range(mane_pts.shape[0]):
        idx = neck_start + k
        mane_pts[k, 1] += ry[idx] * 0.96
        mane_pts[k, 0] -= ry[idx] * 0.18
    ms = np.linspace(0.0, 1.0, mane_pts.shape[0])
    m_ry = geom.head_radius_mm * (0.28 + 0.22 * np.sin(ms * math.pi))
    m_rz = geom.head_radius_mm * (0.16 + 0.08 * np.sin(ms * math.pi))
    mb.add_lofted_tube(mane_pts, m_ry, m_rz, 8 if hi else 6, lambda s, th, pt: mane_col)

    # Upright equine ears on poll
    poll_idx = int(round(0.80 * (n_body_st - 1)))
    poll_c = body_centers[poll_idx]
    hr = geom.head_radius_mm
    el = geom.ear_length_mm * max(0.35, min(1.0, float(ear_development)))
    ew = geom.ear_width_mm * max(0.35, min(1.0, float(ear_development)))
    for sgn in (1.0, -1.0):
        e0 = poll_c + np.array([-hr * 0.15, hr * 0.85, sgn * hr * 0.44])
        e1 = e0 + np.array([el * 0.05, el * 0.60, sgn * el * 0.14])
        e2 = e0 + np.array([el * 0.12, el * 1.05, sgn * el * 0.10])
        ear_pts = _catmull_rom_chain(np.vstack([e0, e1, e2]), 8 if hi else 5)
        es = np.linspace(0.0, 1.0, ear_pts.shape[0])
        ear_ry = np.maximum(3.0, ew * 0.22 * (1.0 - 0.72 * es))
        ear_rz = np.maximum(3.5, ew * 0.42 * (1.0 - 0.78 * es))

        def ear_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            outer = _blend(coat_col, point_col, s ** 0.8)
            inner = max(0.0, math.sin(theta) * 0.5 + 0.5) * (1.0 - 0.6 * s)
            return np.clip(_blend(outer, ear_in_col, inner * 0.45), 0.0, 1.0)

        mb.add_lofted_tube(ear_pts, ear_ry, ear_rz, 8 if hi else 6, ear_col)

    # Lateral equine eyes
    eye_c = body_centers[int(round(0.84 * (n_body_st - 1)))]
    for sgn in (1.0, -1.0):
        eye_pos = eye_c + np.array([hr * 0.20, hr * 0.22, sgn * hr * 0.72])
        er = hr * 0.18
        mb.add_ellipsoid(eye_pos, (er, er * 0.92, er * 0.72), eye_col, n_lat=6 if hi else 4, n_lon=8 if hi else 6)

    # Four long slender equine legs tapering to dark hooves
    thorax_idx = int(round(0.46 * (n_body_st - 1)))
    pelvis_idx = int(round(0.14 * (n_body_st - 1)))
    tx = body_centers[thorax_idx]
    px = body_centers[pelvis_idx]
    lr = geom.limb_radius_mm

    for sgn in (1.0, -1.0):
        # Foreleg: shoulder -> knee (carpus) -> fetlock -> hoof
        sh = np.array([tx[0] + geom.torso_length_mm * 0.04, tx[1] - geom.torso_radius_y_mm * 0.22, sgn * geom.torso_radius_z_mm * 0.66])
        kn = np.array([sh[0] + lr * 0.20, sh[1] * 0.50, sgn * geom.torso_radius_z_mm * 0.64])
        ft = np.array([sh[0] + lr * 0.10, lr * 1.9, sgn * geom.torso_radius_z_mm * 0.62])
        hf = np.array([sh[0] + lr * 0.85, lr * 0.35, sgn * geom.torso_radius_z_mm * 0.62])
        fl_pts = _catmull_rom_chain(np.vstack([sh, kn, ft, hf]), n_limb_st)
        ls = np.linspace(0.0, 1.0, n_limb_st)
        fl_ry = lr * (1.65 * (1.0 - 0.56 * ls) + 0.36 * np.exp(-((ls - 0.95) / 0.08) ** 2))
        fl_rz = lr * (1.35 * (1.0 - 0.48 * ls) + 0.34 * np.exp(-((ls - 0.95) / 0.08) ** 2))

        def leg_col(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
            if s > 0.88:
                return hoof_col
            if geom.is_tobiano and s > 0.38:
                return white_col
            return _blend(coat_col, point_col, max(0.0, (s - 0.42) / 0.46))

        mb.add_lofted_tube(fl_pts, fl_ry, fl_rz, n_limb_ring, leg_col)

        # Hindleg: gaskin/stifle -> hock -> fetlock -> hoof
        hp = np.array([px[0], px[1] - geom.torso_radius_y_mm * 0.08, sgn * geom.torso_radius_z_mm * 0.72])
        st = np.array([hp[0] + geom.torso_length_mm * 0.08, hp[1] * 0.68, sgn * geom.torso_radius_z_mm * 0.76])
        hk = np.array([hp[0] - geom.torso_length_mm * 0.12, hp[1] * 0.38, sgn * geom.torso_radius_z_mm * 0.68])
        hft = np.array([hp[0] - geom.torso_length_mm * 0.08, lr * 1.9, sgn * geom.torso_radius_z_mm * 0.64])
        hhf = np.array([hp[0] - geom.torso_length_mm * 0.02 + lr * 0.75, lr * 0.35, sgn * geom.torso_radius_z_mm * 0.64])
        hl_pts = _catmull_rom_chain(np.vstack([hp, st, hk, hft, hhf]), n_limb_st)
        hl_ry = lr * (2.25 * (1.0 - 0.66 * ls) + 0.38 * np.exp(-((ls - 0.95) / 0.08) ** 2))
        hl_rz = lr * (1.65 * (1.0 - 0.56 * ls) + 0.36 * np.exp(-((ls - 0.95) / 0.08) ** 2))
        mb.add_lofted_tube(hl_pts, hl_ry, hl_rz, n_limb_ring, leg_col)

    # Flowing equine tail
    tp = np.asarray(geom.tail_points, dtype=np.float64)
    if tp.shape[0] >= 2:
        t_pts = _catmull_rom_chain(tp, n_tail_st)
        ts = np.linspace(0.0, 1.0, n_tail_st)
        t_ry = geom.tail_radius_mm * (0.95 + 0.45 * np.sin(ts * math.pi)) * (1.0 - 0.35 * ts)
        t_rz = geom.tail_radius_mm * (0.85 + 0.35 * np.sin(ts * math.pi)) * (1.0 - 0.35 * ts)
        mb.add_lofted_tube(t_pts, t_ry, t_rz, n_tail_ring, lambda s, th, pt: mane_col)

    return mb.build("horse", geom.label, [], geom.spine_points)


def build_human_mesh(
    geom: HumanMorphologyGeometry,
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Build an anatomically neutral upright bipedal 3D surface mesh for Homo sapiens."""
    hi = detail == "high"
    n_body_st = 34 if hi else 22
    n_body_ring = 22 if hi else 12
    n_limb_st = 12 if hi else 7
    n_limb_ring = 10 if hi else 7

    skin_col = _rgb01(geom.skin_rgb)
    belly_col = _rgb01(geom.belly_rgb)
    hair_col = _rgb01(geom.hair_rgb)
    eye_col = _rgb01(geom.eye_rgb)
    ear_in_col = _rgb01(geom.ear_inner_rgb)

    sp = np.asarray(geom.spine_points, dtype=np.float64)
    pelvis_bot = sp[0] + np.array([0.0, -geom.torso_length_mm * 0.10, 0.0])
    crown_top = sp[-1]
    ctrl = np.vstack([pelvis_bot[None, :], sp, crown_top[None, :]])
    body_centers = _catmull_rom_chain(ctrl, n_body_st)

    s_arr = np.linspace(0.0, 1.0, n_body_st)
    # Note: for +Y vertical tubes, ry is anteroposterior (±X), rz is mediolateral (±Z)
    ry = np.zeros(n_body_st, dtype=np.float64)
    rz = np.zeros(n_body_st, dtype=np.float64)

    for i, s in enumerate(s_arr):
        if s < 0.10:
            # Pelvis base
            u = s / 0.10
            p = math.sin(u * math.pi * 0.5) ** 0.65
            ry[i] = geom.torso_radius_x_mm * (0.45 + 0.52 * p)
            rz[i] = geom.hip_half_width_mm * (0.48 + 0.52 * p)
        elif s < 0.34:
            # Pelvis -> waist taper
            u = (s - 0.10) / 0.24
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            ry[i] = geom.torso_radius_x_mm * (0.96 - 0.10 * t)
            rz[i] = geom.hip_half_width_mm * (1.00 - 0.14 * t)
        elif s < 0.66:
            # Ribcage -> broad shoulders
            u = (s - 0.34) / 0.32
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            ry[i] = geom.torso_radius_x_mm * (0.88 + 0.16 * math.sin(u * math.pi * 0.85))
            rz[i] = geom.hip_half_width_mm * 0.86 * (1.0 - t) + geom.shoulder_half_width_mm * t
        elif s < 0.78:
            # Shoulders -> neck
            u = (s - 0.66) / 0.12
            t = 0.5 - 0.5 * math.cos(u * math.pi)
            neck_r = geom.head_radius_mm * 0.56
            ry[i] = geom.torso_radius_x_mm * 0.88 * (1.0 - t) + neck_r * t
            rz[i] = geom.shoulder_half_width_mm * (1.0 - t) + neck_r * t
        else:
            # Cranium & head dome
            u = (s - 0.78) / 0.22
            dome = math.sin(u * math.pi)
            ry[i] = geom.head_radius_mm * (0.52 + 0.58 * dome)
            rz[i] = geom.head_radius_mm * (0.48 + 0.44 * dome)

    def body_color(s: float, theta: float, pt: np.ndarray) -> np.ndarray:
        # Neutral hair cap on superior/posterior cranium (up is -X, so sin(theta) > 0 is posterior)
        if s > 0.86:
            is_back_or_top = (s > 0.94) or (math.sin(theta) > -0.15)
            if is_back_or_top:
                return hair_col
        shade = 0.5 * (1.0 - math.sin(theta))
        return np.clip(_blend(skin_col, belly_col, shade * 0.35), 0.0, 1.0)

    mb = _MeshBuilder()
    mb.add_lofted_tube(body_centers, ry, rz, n_body_ring, body_color)

    # Head landmarks: eyes, nose bridge, lateral ears
    head_c = np.asarray(geom.spine_points[5], dtype=np.float64)
    hr = geom.head_radius_mm
    mb.add_ellipsoid(
        head_c + np.array([hr * 0.96, -hr * 0.04, 0.0]),
        (hr * 0.22, hr * 0.18, hr * 0.14),
        skin_col,
        n_lat=5,
        n_lon=7,
    )
    for sgn in (1.0, -1.0):
        # Eyes facing +X
        eye_pos = head_c + np.array([hr * 0.86, hr * 0.12, sgn * hr * 0.34])
        er = hr * 0.13
        mb.add_ellipsoid(eye_pos, (er * 0.7, er * 0.85, er * 0.95), eye_col, n_lat=6 if hi else 4, n_lon=8 if hi else 6)
        # Lateral human ears
        ear_pos = head_c + np.array([0.0, 0.0, sgn * hr * 0.92])
        mb.add_ellipsoid(
            ear_pos,
            (geom.ear_width_mm * 0.38, geom.ear_length_mm * 0.48, geom.ear_width_mm * 0.22),
            ear_in_col,
            n_lat=6 if hi else 4,
            n_lon=7 if hi else 5,
        )

    # Arms (slightly abducted anatomical standing pose) & Legs (upright bipedal stance)
    sh_y = float(geom.spine_points[3][1])
    pel_y = float(geom.spine_points[0][1])
    sh_x = float(geom.spine_points[3][0])
    arm_l = geom.forelimb_length_mm
    leg_l = geom.hindlimb_length_mm
    lr = geom.limb_radius_mm

    for sgn in (1.0, -1.0):
        # Arm: shoulder -> elbow -> wrist -> hand
        a0 = np.array([sh_x, sh_y - lr * 0.35, sgn * (geom.shoulder_half_width_mm * 0.95)])
        a1 = np.array([sh_x - lr * 0.25, sh_y - arm_l * 0.44, sgn * (geom.shoulder_half_width_mm * 1.15)])
        a2 = np.array([sh_x + lr * 0.35, sh_y - arm_l * 0.82, sgn * (geom.shoulder_half_width_mm * 1.24)])
        a3 = np.array([sh_x + lr * 0.50, max(lr * 1.5, sh_y - arm_l * 1.00), sgn * (geom.shoulder_half_width_mm * 1.28)])
        arm_pts = _catmull_rom_chain(np.vstack([a0, a1, a2, a3]), n_limb_st)
        ls = np.linspace(0.0, 1.0, n_limb_st)
        a_ry = lr * (0.90 * (1.0 - 0.38 * ls) + 0.14 * np.exp(-((ls - 0.94) / 0.10) ** 2))
        a_rz = lr * (0.85 * (1.0 - 0.42 * ls) + 0.08 * np.exp(-((ls - 0.94) / 0.10) ** 2))
        mb.add_lofted_tube(arm_pts, a_ry, a_rz, n_limb_ring, lambda s, th, pt: skin_col)

        # Leg: hip -> knee -> ankle -> foot (ground plane y = 0)
        l0 = np.array([0.0, pel_y, sgn * (geom.hip_half_width_mm * 0.58)])
        l1 = np.array([lr * 0.15, pel_y - leg_l * 0.48, sgn * (geom.hip_half_width_mm * 0.56)])
        l2 = np.array([-lr * 0.10, lr * 1.2, sgn * (geom.hip_half_width_mm * 0.54)])
        l3 = np.array([lr * 2.2, lr * 0.48, sgn * (geom.hip_half_width_mm * 0.56)])
        leg_pts = _catmull_rom_chain(np.vstack([l0, l1, l2, l3]), n_limb_st)
        l_ry = lr * (1.42 * (1.0 - 0.46 * ls) + 0.24 * np.exp(-((ls - 0.92) / 0.12) ** 2))
        l_rz = lr * (1.28 * (1.0 - 0.42 * ls) + 0.22 * np.exp(-((ls - 0.92) / 0.12) ** 2))
        mb.add_lofted_tube(leg_pts, l_ry, l_rz, n_limb_ring, lambda s, th, pt: skin_col)

    return mb.build("human", geom.label, [], geom.spine_points)


def build_organism_mesh(
    geom: (
        MouseMorphologyGeometry
        | RabbitMorphologyGeometry
        | CatMorphologyGeometry
        | HorseMorphologyGeometry
        | HumanMorphologyGeometry
    ),
    *,
    detail: str = "high",
    fur_coverage: float = 1.0,
    eye_open_fraction: float = 1.0,
    ear_development: float = 1.0,
) -> OrganismSurfaceMesh:
    """Dispatch to Mouse, Rabbit, Cat, Horse, or Human 3D surface mesh builder."""
    if isinstance(geom, RabbitMorphologyGeometry):
        return build_rabbit_mesh(
            geom,
            detail=detail,
            fur_coverage=fur_coverage,
            eye_open_fraction=eye_open_fraction,
            ear_development=ear_development,
        )
    if isinstance(geom, CatMorphologyGeometry):
        return build_cat_mesh(
            geom,
            detail=detail,
            fur_coverage=fur_coverage,
            eye_open_fraction=eye_open_fraction,
            ear_development=ear_development,
        )
    if isinstance(geom, HorseMorphologyGeometry):
        return build_horse_mesh(
            geom,
            detail=detail,
            fur_coverage=fur_coverage,
            eye_open_fraction=eye_open_fraction,
            ear_development=ear_development,
        )
    if isinstance(geom, HumanMorphologyGeometry):
        return build_human_mesh(
            geom,
            detail=detail,
            fur_coverage=fur_coverage,
            eye_open_fraction=eye_open_fraction,
            ear_development=ear_development,
        )
    return build_mouse_mesh(
        geom,
        detail=detail,
        fur_coverage=fur_coverage,
        eye_open_fraction=eye_open_fraction,
        ear_development=ear_development,
    )
