"""Single-level 2D diversified de Rham complex V^0 -> V^1 -> V^2 (Paper 2 bridge, E6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

from .dthb import bspline_1d_support_cells, open_uniform_knots
from .exact_graph import LevelGraph2D


@dataclass
class DiversifiedDeRham2D:
    p: int
    n0: int
    n1: int
    n2: int
    D0: np.ndarray  # grad: (n1, n0)
    D1: np.ndarray  # scalar curl: (n2, n1)

    def verify_complex_and_betti(self, tol: float = 1e-10) -> Dict[str, float | int]:
        norm_comp = float(np.linalg.norm(self.D1 @ self.D0, ord=np.inf)) if self.D0.size and self.D1.size else 0.0
        s0 = np.linalg.svd(self.D0, compute_uv=False) if self.D0.size else np.zeros(0)
        s1 = np.linalg.svd(self.D1, compute_uv=False) if self.D1.size else np.zeros(0)
        rank0 = int(np.sum(s0 > tol * max(1.0, float(s0[0]) if len(s0) else 1.0)))
        rank1 = int(np.sum(s1 > tol * max(1.0, float(s1[0]) if len(s1) else 1.0)))
        b0 = self.n0 - rank0
        ker_d1 = self.n1 - rank1
        b1 = ker_d1 - rank0
        return {
            "n0": self.n0,
            "n1": self.n1,
            "n2": self.n2,
            "rank_D0": rank0,
            "rank_D1": rank1,
            "complex_residual": norm_comp,
            "b0": int(b0),
            "b1": int(b1),
        }


def _1d_deriv_matrix(a: float, b: float, n_el: int, p: int) -> np.ndarray:
    """Exact matrix D (n_p-1, n_p) with d/dx B_{i,p} = sum_j D_{j,i} B_{j,p-1}."""
    k = open_uniform_knots(a, b, n_el, p)
    nb_p = len(k) - p - 1
    nb_pm1 = nb_p - 1
    D = np.zeros((nb_pm1, nb_p), dtype=float)
    for i in range(nb_p):
        d1 = k[i + p] - k[i]
        d2 = k[i + p + 1] - k[i + 1]
        if i > 0 and d1 > 1e-15:
            D[i - 1, i] += p / d1
        if i < nb_pm1 and d2 > 1e-15:
            D[i, i] -= p / d2
    return D


def _build_div_basis_info(
    gl: LevelGraph2D,
    px: int,
    py: int,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, int], int], int, int]:
    nbx = gl.nx + px
    nby = gl.ny + py
    dof_verts: List[Tuple[int, ...]] = []
    tv_to_dof: Dict[Tuple[int, int], int] = {}
    for iy in range(nby):
        cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, py)
        for ix in range(nbx):
            cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, px)
            ten = ix + nbx * iy
            cells = [(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
            for comp in gl.induced_components(cells):
                g = len(dof_verts)
                ct = tuple(comp)
                dof_verts.append(ct)
                for vid in ct:
                    tv_to_dof[(ten, vid)] = g
    return dof_verts, tv_to_dof, nbx, nby


def build_diversified_derham_2d(gl: LevelGraph2D, p: int = 1, diversified: bool = True) -> DiversifiedDeRham2D:
    """Build exact 2D B-spline de Rham complex:
    V^0 = S_{p,p}, V^1 = (S_{p-1,p}, S_{p,p-1}), V^2 = S_{p-1,p-1}.
    If diversified=False, merges all vertices per tensor support (standard immersed baseline).
    """
    x0, x1, y0, y1 = gl.bbox
    Dx = _1d_deriv_matrix(x0, x1, gl.nx, p)  # (nbx-1, nbx)
    Dy = _1d_deriv_matrix(y0, y1, gl.ny, p)  # (nby-1, nby)

    if not diversified:
        # Standard immersed: 1 DOF per tensor function touching >= 1 vertex in gl
        def active_tensors(px: int, py: int) -> Tuple[Dict[int, int], int, int]:
            nbx, nby = gl.nx + px, gl.ny + py
            tmap = {}
            for iy in range(nby):
                cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, py)
                for ix in range(nbx):
                    cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, px)
                    if any((cx, cy) in gl.cell_to_verts for cy in range(cy0, cy1) for cx in range(cx0, cx1)):
                        tmap[ix + nbx * iy] = len(tmap)
            return tmap, nbx, nby

        m0, nbx0, nby0 = active_tensors(p, p)
        m1x, nbx1x, nby1x = active_tensors(p - 1, p)
        m1y, nbx1y, nby1y = active_tensors(p, p - 1)
        m2, nbx2, nby2 = active_tensors(p - 1, p - 1)

        n0 = len(m0)
        n1x = len(m1x)
        n1 = n1x + len(m1y)
        n2 = len(m2)
        D0 = np.zeros((n1, n0), dtype=float)
        D1 = np.zeros((n2, n1), dtype=float)

        for t0, g0 in m0.items():
            ix, iy = t0 % nbx0, t0 // nbx0
            for jx in np.flatnonzero(np.abs(Dx[:, ix]) > 1e-13):
                t1x = int(jx) + nbx1x * iy
                if t1x in m1x:
                    D0[m1x[t1x], g0] += Dx[jx, ix]
            for jy in np.flatnonzero(np.abs(Dy[:, iy]) > 1e-13):
                t1y = ix + nbx1y * int(jy)
                if t1y in m1y:
                    D0[n1x + m1y[t1y], g0] += Dy[jy, iy]

        # scalar curl(u_x, u_y) = d/dx u_y - d/dy u_x
        for t1x, g1x in m1x.items():
            ix, iy = t1x % nbx1x, t1x // nbx1x
            for jy in np.flatnonzero(np.abs(Dy[:, iy]) > 1e-13):
                t2 = ix + nbx2 * int(jy)
                if t2 in m2:
                    D1[m2[t2], g1x] -= Dy[jy, iy]
        for t1y, g1y in m1y.items():
            ix, iy = t1y % nbx1y, t1y // nbx1y
            for jx in np.flatnonzero(np.abs(Dx[:, ix]) > 1e-13):
                t2 = int(jx) + nbx2 * iy
                if t2 in m2:
                    D1[m2[t2], n1x + g1y] += Dx[jx, ix]
        return DiversifiedDeRham2D(p=p, n0=n0, n1=n1, n2=n2, D0=D0, D1=D1)

    v0, tv0, nbx0, nby0 = _build_div_basis_info(gl, p, p)
    v1x, tv1x, nbx1x, nby1x = _build_div_basis_info(gl, p - 1, p)
    v1y, tv1y, nbx1y, nby1y = _build_div_basis_info(gl, p, p - 1)
    v2, tv2, nbx2, nby2 = _build_div_basis_info(gl, p - 1, p - 1)

    n0 = len(v0)
    n1x = len(v1x)
    n1 = n1x + len(v1y)
    n2 = len(v2)
    D0 = np.zeros((n1, n0), dtype=float)
    D1 = np.zeros((n2, n1), dtype=float)

    # Support-Inclusion Lifting: each child component maps into unique parent via its rep vertex!
    for j1x, verts1x in enumerate(v1x):
        rep_v = verts1x[0]
        # Recover tensor index of j1x
        # Find j1x's tensor by reverse lookup on tv1x
        pass

    # Faster direct tensor->component loop
    def lift_deriv(
        src_verts: List[Tuple[int, ...]],
        src_nbx: int,
        src_nby: int,
        dst_tv: Dict[Tuple[int, int], int],
        dst_nbx: int,
        D_1d: np.ndarray,
        axis: int,
        sign: float,
        target_mat: np.ndarray,
        row_offset: int,
        col_offset: int,
        src_tensor_of: List[int],
    ) -> None:
        # Group dst dofs by tensor index
        dst_by_ten: Dict[int, List[Tuple[int, int]]] = {}
        for (dt, vid), dg in dst_tv.items():
            dst_by_ten.setdefault(dt, []).append((dg, vid))
        # Deduplicate per dg using first vid
        dst_unique: Dict[int, List[Tuple[int, int]]] = {}
        for dt, pairs in dst_by_ten.items():
            seen = {}
            for dg, vid in pairs:
                if dg not in seen:
                    seen[dg] = vid
            dst_unique[dt] = list(seen.items())

        # Quick lookup (src_ten, vid) -> sg
        src_lookup: Dict[Tuple[int, int], int] = {}
        for sg, verts in enumerate(src_verts):
            st = src_tensor_of[sg]
            for vid in verts:
                src_lookup[(st, vid)] = sg

        for dt, d_items in dst_unique.items():
            jx, jy = dt % dst_nbx, dt // dst_nbx
            if axis == 0:
                parents = np.flatnonzero(np.abs(D_1d[jx, :]) > 1e-13)
                for ix in parents:
                    st = int(ix) + src_nbx * jy
                    w = sign * float(D_1d[jx, ix])
                    for dg, vid in d_items:
                        sg = src_lookup.get((st, vid))
                        if sg is not None:
                            target_mat[row_offset + dg, col_offset + sg] += w
            else:
                parents = np.flatnonzero(np.abs(D_1d[jy, :]) > 1e-13)
                for iy in parents:
                    st = jx + src_nbx * int(iy)
                    w = sign * float(D_1d[jy, iy])
                    for dg, vid in d_items:
                        sg = src_lookup.get((st, vid))
                        if sg is not None:
                            target_mat[row_offset + dg, col_offset + sg] += w

    def extract_tensors(tv: Dict[Tuple[int, int], int], n_dofs: int) -> List[int]:
        out = [-1] * n_dofs
        for (ten, _), g in tv.items():
            out[g] = ten
        return out

    st0 = extract_tensors(tv0, n0)
    st1x = extract_tensors(tv1x, n1x)
    st1y = extract_tensors(tv1y, len(v1y))

    lift_deriv(v0, nbx0, nby0, tv1x, nbx1x, Dx, axis=0, sign=1.0, target_mat=D0, row_offset=0, col_offset=0, src_tensor_of=st0)
    lift_deriv(v0, nbx0, nby0, tv1y, nbx1y, Dy, axis=1, sign=1.0, target_mat=D0, row_offset=n1x, col_offset=0, src_tensor_of=st0)
    lift_deriv(v1x, nbx1x, nby1x, tv2, nbx2, Dy, axis=1, sign=-1.0, target_mat=D1, row_offset=0, col_offset=0, src_tensor_of=st1x)
    lift_deriv(v1y, nbx1y, nby1y, tv2, nbx2, Dx, axis=0, sign=1.0, target_mat=D1, row_offset=0, col_offset=n1x, src_tensor_of=st1y)

    return DiversifiedDeRham2D(p=p, n0=n0, n1=n1, n2=n2, D0=D0, D1=D1)
