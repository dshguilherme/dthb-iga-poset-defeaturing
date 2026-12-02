"""Three-dimensional multilevel Diversified Isogeometric de Rham Complex (Paper 3).

Constructs anisotropic-degree Split-then-Truncate D-THB differential-form spaces on the 3D Exact
Cell-Component Graph Poset (G_l, pi_l):
    V^0 (H^1) --grad--> V^1 (H(curl)) --curl--> V^2 (H(div)) --div--> V^3 (L^2)
lifts exterior derivatives d^k via Universal Support-Inclusion Lifting with trimmed Curry-Schoenberg
identities, and provides 3D mass and E_L-restricted full-face ghost-penalty assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from .dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from .exact_graph import CellVertex3D, GraphPoset3D, LevelGraph3D, _gauss_1d
from .p2_complex import _trimmed_deriv_matrix_1d, _two_scale_matrix_1d_safe


def build_baffled_box_poset_3d(
    bbox: Tuple[float, float, float, float, float, float],
    baffles: Sequence[Tuple[int, float, float, float, float, float]],
    nx0: int,
    ny0: int,
    nz0: int,
    max_level: int,
    quad_1d_n: int = 3,
) -> GraphPoset3D:
    """Exact 3D Cell-Component Graph Poset for a box with axis-aligned zero-thickness baffles.

    Each baffle is `(axis, coord, a1, b1, a2, b2)` where `axis in {0, 1, 2}` is the normal
    direction, `coord` is its position, and `[a1, b1] x [a2, b2]` is its extent in the
    remaining two coordinates (ordered `(y, z)`, `(x, z)`, or `(x, y)`).
    Enforces H^2(relint(F) cap Omega) > 0 on both grid-aligned and interior-cell baffles.
    """
    g1p, g1w = _gauss_1d(quad_1d_n)
    levels: List[LevelGraph3D] = []

    def _split_1d(c0: float, c1: float, coords: List[float]) -> List[Tuple[float, float]]:
        pts = sorted({c0, c1, *[c for c in coords if c0 + 1e-12 < c < c1 - 1e-12]})
        return [(pts[m], pts[m + 1]) for m in range(len(pts) - 1) if pts[m + 1] - pts[m] > 1e-12]

    def _baffle_covers_face(axis: int, fcoord: float, r1: Tuple[float, float], r2: Tuple[float, float]) -> bool:
        for ba, bc, a1, b1, a2, b2 in baffles:
            if ba == axis and abs(bc - fcoord) <= 1e-12:
                ov1 = min(r1[1], b1) - max(r1[0], a1)
                ov2 = min(r2[1], b2) - max(r2[0], a2)
                # Full cover of the face overlap
                if ov1 >= (r1[1] - r1[0]) - 1e-12 and ov2 >= (r2[1] - r2[0]) - 1e-12:
                    return True
        return False

    for l in range(max_level + 1):
        sc = 1 << l
        nx, ny, nz = nx0 * sc, ny0 * sc, nz0 * sc
        x0, x1, y0, y1, z0, z1 = bbox
        hx, hy, hz = (x1 - x0) / nx, (y1 - y0) / ny, (z1 - z0) / nz
        verts: List[CellVertex3D] = []
        c2v: dict = {}

        for k in range(nz):
            cz0, cz1 = z0 + k * hz, z0 + (k + 1) * hz
            for j in range(ny):
                cy0, cy1 = y0 + j * hy, y0 + (j + 1) * hy
                for i in range(nx):
                    cx0, cx1 = x0 + i * hx, x0 + (i + 1) * hx
                    # Collect baffles intersecting the interior of this cell
                    bx_c = [bc for ba, bc, a1, b1, a2, b2 in baffles if ba == 0 and min(cy1, b1) - max(cy0, a1) > 1e-12 and min(cz1, b2) - max(cz0, a2) > 1e-12]
                    by_c = [bc for ba, bc, a1, b1, a2, b2 in baffles if ba == 1 and min(cx1, b1) - max(cx0, a1) > 1e-12 and min(cz1, b2) - max(cz0, a2) > 1e-12]
                    bz_c = [bc for ba, bc, a1, b1, a2, b2 in baffles if ba == 2 and min(cx1, b1) - max(cx0, a1) > 1e-12 and min(cy1, b2) - max(cy0, a2) > 1e-12]

                    xs = _split_1d(cx0, cx1, bx_c)
                    ys = _split_1d(cy0, cy1, by_c)
                    zs = _split_1d(cz0, cz1, bz_c)

                    vids = []
                    for sz0, sz1 in zs:
                        for sy0, sy1 in ys:
                            for sx0, sx1 in xs:
                                dx, dy, dz = sx1 - sx0, sy1 - sy0, sz1 - sz0
                                px = sx0 + g1p * dx
                                py = sy0 + g1p * dy
                                pz = sz0 + g1p * dz
                                GX, GY, GZ = np.meshgrid(px, py, pz, indexing="ij")
                                WX, WY, WZ = np.meshgrid(g1w * dx, g1w * dy, g1w * dz, indexing="ij")
                                vid = len(verts)
                                verts.append(
                                    CellVertex3D(
                                        vid=vid,
                                        level=l,
                                        cell_ijk=(i, j, k),
                                        box=(cx0, cx1, cy0, cy1, cz0, cz1),
                                        sub_box=(sx0, sx1, sy0, sy1, sz0, sz1),
                                        volume=dx * dy * dz,
                                        quad_pts=np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()]),
                                        quad_wts=(WX * WY * WZ).ravel(),
                                    )
                                )
                                vids.append(vid)
                    if vids:
                        c2v[(i, j, k)] = vids

        adj = {v.vid: [] for v in verts}
        # Connect across cell-boundary faces (when not blocked by a baffle)
        for (i, j, k), v1s in c2v.items():
            for d, dijk in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
                nb_ijk = (i + dijk[0], j + dijk[1], k + dijk[2])
                face_coord = [x0 + (i + 1) * hx, y0 + (j + 1) * hy, z0 + (k + 1) * hz][d]
                dims = [0, 1, 2]
                dims.remove(d)
                for u in v1s:
                    bu = verts[u].sub_box
                    if abs(bu[2 * d + 1] - face_coord) > 1e-12:
                        continue
                    for v in c2v.get(nb_ijk, ()):
                        bv = verts[v].sub_box
                        if abs(bv[2 * d] - face_coord) > 1e-12:
                            continue
                        r1 = (max(bu[2 * dims[0]], bv[2 * dims[0]]), min(bu[2 * dims[0] + 1], bv[2 * dims[0] + 1]))
                        r2 = (max(bu[2 * dims[1]], bv[2 * dims[1]]), min(bu[2 * dims[1] + 1], bv[2 * dims[1] + 1]))
                        if r1[1] - r1[0] > 1e-12 and r2[1] - r2[0] > 1e-12:
                            if not _baffle_covers_face(d, face_coord, r1, r2):
                                adj[u].append(v)
                                adj[v].append(u)
            # Also connect sub-boxes inside the same cell if a partial baffle split the cell
            for idx_a in range(len(v1s)):
                u = v1s[idx_a]
                bu = verts[u].sub_box
                for idx_b in range(idx_a + 1, len(v1s)):
                    v = v1s[idx_b]
                    bv = verts[v].sub_box
                    for d in range(3):
                        dims = [0, 1, 2]
                        dims.remove(d)
                        if abs(bu[2 * d + 1] - bv[2 * d]) <= 1e-12 or abs(bv[2 * d + 1] - bu[2 * d]) <= 1e-12:
                            fc = bu[2 * d + 1] if abs(bu[2 * d + 1] - bv[2 * d]) <= 1e-12 else bv[2 * d + 1]
                            r1 = (max(bu[2 * dims[0]], bv[2 * dims[0]]), min(bu[2 * dims[0] + 1], bv[2 * dims[0] + 1]))
                            r2 = (max(bu[2 * dims[1]], bv[2 * dims[1]]), min(bu[2 * dims[1] + 1], bv[2 * dims[1] + 1]))
                            if r1[1] - r1[0] > 1e-12 and r2[1] - r2[0] > 1e-12:
                                if not _baffle_covers_face(d, fc, r1, r2):
                                    adj[u].append(v)
                                    adj[v].append(u)

        levels.append(LevelGraph3D(l, nx, ny, nz, hx, hy, hz, bbox, verts, c2v, adj))

    pi: List[List[int]] = []
    children_of: List[List[List[int]]] = []
    for l in range(max_level):
        gl, gl1 = levels[l], levels[l + 1]
        p_map = [-1] * len(gl1.vertices)
        c_map: List[List[int]] = [[] for _ in gl.vertices]
        for cv in gl1.vertices:
            i, j, k = cv.cell_ijk
            cand = gl.cell_to_verts[(i // 2, j // 2, k // 2)]
            cb = cv.sub_box
            cx, cy, cz = 0.5 * (cb[0] + cb[1]), 0.5 * (cb[2] + cb[3]), 0.5 * (cb[4] + cb[5])
            p_vid = cand[0]
            for pv in cand:
                pb = gl.vertices[pv].sub_box
                if pb[0] <= cx <= pb[1] and pb[2] <= cy <= pb[3] and pb[4] <= cz <= pb[5]:
                    p_vid = pv
                    break
            p_map[cv.vid] = p_vid
            c_map[p_vid].append(cv.vid)
        pi.append(p_map)
        children_of.append(c_map)

    return GraphPoset3D(levels=levels, pi=pi, children_of=children_of)


@dataclass
class DiversifiedAnisoLevel3D:
    level: int
    px: int
    py: int
    pz: int
    nx: int
    ny: int
    nz: int
    nbx: int
    nby: int
    nbz: int
    knots_x: np.ndarray
    knots_y: np.ndarray
    knots_z: np.ndarray
    funcs: List[Tuple[int, Tuple[int, ...]]]
    tensor_vid_to_dof: Dict[Tuple[int, int], int]
    dof_verts: List[Tuple[int, ...]]
    dof_tensor: List[int]


def build_aniso_level_3d(
    gl: LevelGraph3D,
    px: int,
    py: int,
    pz: int,
    diversified: bool = True,
) -> DiversifiedAnisoLevel3D:
    """Build diversified (or unsplit baseline) anisotropic-degree (px, py, pz) spline space on G_l."""
    x0, x1, y0, y1, z0, z1 = gl.bbox
    kx = open_uniform_knots(x0, x1, gl.nx, px)
    ky = open_uniform_knots(y0, y1, gl.ny, py)
    kz = open_uniform_knots(z0, z1, gl.nz, pz)
    nbx, nby, nbz = gl.nx + px, gl.ny + py, gl.nz + pz

    funcs: List[Tuple[int, Tuple[int, ...]]] = []
    dof_verts: List[Tuple[int, ...]] = []
    dof_tensor: List[int] = []
    tensor_vid_to_dof: Dict[Tuple[int, int], int] = {}

    for iz in range(nbz):
        cz0, cz1 = bspline_1d_support_cells(iz, gl.nz, pz)
        for iy in range(nby):
            cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, py)
            for ix in range(nbx):
                cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, px)
                i_ten = ix + nbx * (iy + nby * iz)
                cells = [
                    (cx, cy, cz)
                    for cz in range(cz0, cz1)
                    for cy in range(cy0, cy1)
                    for cx in range(cx0, cx1)
                ]
                comps = gl.induced_components(cells)
                if not comps:
                    continue
                if diversified:
                    for comp in comps:
                        g = len(funcs)
                        ct = tuple(comp)
                        funcs.append((i_ten, ct))
                        dof_verts.append(ct)
                        dof_tensor.append(i_ten)
                        for vid in ct:
                            tensor_vid_to_dof[(i_ten, vid)] = g
                else:
                    merged = tuple(sorted({vid for comp in comps for vid in comp}))
                    g = len(funcs)
                    funcs.append((i_ten, merged))
                    dof_verts.append(merged)
                    dof_tensor.append(i_ten)
                    for vid in merged:
                        tensor_vid_to_dof[(i_ten, vid)] = g

    return DiversifiedAnisoLevel3D(
        gl.level, px, py, pz, gl.nx, gl.ny, gl.nz,
        nbx, nby, nbz, kx, ky, kz,
        funcs, tensor_vid_to_dof, dof_verts, dof_tensor,
    )


def build_aniso_two_scale_3d(
    poset: GraphPoset3D,
    dl_c: DiversifiedAnisoLevel3D,
    dl_f: DiversifiedAnisoLevel3D,
    level_c: int,
    diversified: bool = True,
) -> sparse.csr_matrix:
    """Exact component-indexed two-scale relation from level_c to level_c+1 in 3D."""
    gl_c = poset.levels[level_c]
    x0, x1, y0, y1, z0, z1 = gl_c.bbox
    Mx = _two_scale_matrix_1d_safe(x0, x1, gl_c.nx, dl_c.px).toarray()
    My = _two_scale_matrix_1d_safe(y0, y1, gl_c.ny, dl_c.py).toarray()
    Mz = _two_scale_matrix_1d_safe(z0, z1, gl_c.nz, dl_c.pz).toarray()
    pi = poset.pi[level_c]

    fine_by_ten: List[List[int]] = [[] for _ in range(dl_f.nbx * dl_f.nby * dl_f.nbz)]
    for gf, jt in enumerate(dl_f.dof_tensor):
        fine_by_ten[jt].append(gf)

    rows, cols, vals = [], [], []
    seen_pairs = set()
    for izc in range(dl_c.nbz):
        jzs = np.flatnonzero(np.abs(Mz[izc, :]) > 1e-13)
        for iyc in range(dl_c.nby):
            jys = np.flatnonzero(np.abs(My[iyc, :]) > 1e-13)
            for ixc in range(dl_c.nbx):
                jxs = np.flatnonzero(np.abs(Mx[ixc, :]) > 1e-13)
                i_ten = ixc + dl_c.nbx * (iyc + dl_c.nby * izc)
                for jz in jzs:
                    wz = float(Mz[izc, jz])
                    for jy in jys:
                        wyz = float(My[iyc, jy]) * wz
                        for jx in jxs:
                            c_ij = float(Mx[ixc, jx]) * wyz
                            jt = int(jx) + dl_f.nbx * (int(jy) + dl_f.nby * int(jz))
                            for gf in fine_by_ten[jt]:
                                if diversified:
                                    vp = pi[dl_f.dof_verts[gf][0]]
                                    gc = dl_c.tensor_vid_to_dof.get((i_ten, vp))
                                else:
                                    gc = None
                                    for vf0 in dl_f.dof_verts[gf]:
                                        gc = dl_c.tensor_vid_to_dof.get((i_ten, pi[vf0]))
                                        if gc is not None:
                                            break
                                if gc is not None and (gc, gf) not in seen_pairs:
                                    seen_pairs.add((gc, gf))
                                    rows.append(gc)
                                    cols.append(gf)
                                    vals.append(c_ij)

    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(dl_c.funcs), len(dl_f.funcs)))


@dataclass
class DTHBAnisoSpace3D:
    poset: GraphPoset3D
    px: int
    py: int
    pz: int
    levels: List[DiversifiedAnisoLevel3D]
    two_scale_mats: List[sparse.csr_matrix]
    U_sets: List[set]
    active: List[List[int]]
    active_levels: List[int]
    active_local_dofs: List[int]
    extraction: sparse.csr_matrix  # (n_dof, n_finest_div)
    n_dof: int
    diversified: bool = True

    def _local_fine_table(self, vid_L: int) -> Tuple[List[int], List[Tuple[int, int, int]]]:
        dl_L = self.levels[-1]
        ci, cj, ck = self.poset.levels[-1].vertices[vid_L].cell_ijk
        local_g: List[int] = []
        local_ijk: List[Tuple[int, int, int]] = []
        for lz in range(self.pz + 1):
            iz = ck + lz
            for ly in range(self.py + 1):
                iy = cj + ly
                for lx in range(self.px + 1):
                    ix = ci + lx
                    jt = ix + dl_L.nbx * (iy + dl_L.nby * iz)
                    gf = dl_L.tensor_vid_to_dof.get((jt, vid_L))
                    if gf is not None:
                        local_g.append(gf)
                        local_ijk.append((ix, iy, iz))
        return local_g, local_ijk

    def eval_on_vertex(
        self,
        vid_L: int,
        pts: np.ndarray,
        max_deriv: int = 1,
        span_override: bool = False,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Evaluate active 3D D-THB basis and pure axis derivatives up to `max_deriv`.

        Returns `(act_ids, outputs)` where:
        - `max_deriv == 0`: `[N]`
        - `max_deriv == 1`: `[N, Nx, Ny, Nz]`
        - `max_deriv == 2`: `[N, Nx, Ny, Nz, Nxx, Nyy, Nzz]`
        """
        dl_L = self.levels[-1]
        v = self.poset.levels[-1].vertices[vid_L]
        ci, cj, ck = v.cell_ijk
        md = max_deriv
        sx = ci if span_override else None
        sy = cj if span_override else None
        sz = ck if span_override else None
        bx = bspline_eval_1d(dl_L.knots_x, self.px, pts[:, 0], max_deriv=min(md, self.px), span_idx=sx)
        by = bspline_eval_1d(dl_L.knots_y, self.py, pts[:, 1], max_deriv=min(md, self.py), span_idx=sy)
        bz = bspline_eval_1d(dl_L.knots_z, self.pz, pts[:, 2], max_deriv=min(md, self.pz), span_idx=sz)
        z = np.zeros(len(pts), dtype=float)

        def gx(d: int, ix: int) -> np.ndarray:
            return bx[d][:, ix] if d < len(bx) else z

        def gy(d: int, iy: int) -> np.ndarray:
            return by[d][:, iy] if d < len(by) else z

        def gz(d: int, iz: int) -> np.ndarray:
            return bz[d][:, iz] if d < len(bz) else z

        local_g, local_ijk = self._local_fine_table(vid_L)
        n_outs = 1 + 3 * md
        if not local_g:
            return np.zeros(0, dtype=int), [np.zeros((len(pts), 0))] * n_outs

        sub = self.extraction[:, local_g].tocoo()
        act_ids = np.unique(sub.row)
        if len(act_ids) == 0:
            return np.zeros(0, dtype=int), [np.zeros((len(pts), 0))] * n_outs

        row_map = {int(a): k for k, a in enumerate(act_ids)}
        M_loc = np.zeros((len(act_ids), len(local_g)), dtype=float)
        for r, c, val in zip(sub.row, sub.col, sub.data):
            M_loc[row_map[int(r)], int(c)] += val

        BV = np.column_stack([gx(0, ix) * gy(0, iy) * gz(0, iz) for ix, iy, iz in local_ijk])
        outs = [BV @ M_loc.T]
        for d in range(1, md + 1):
            BX = np.column_stack([gx(d, ix) * gy(0, iy) * gz(0, iz) for ix, iy, iz in local_ijk])
            BY = np.column_stack([gx(0, ix) * gy(d, iy) * gz(0, iz) for ix, iy, iz in local_ijk])
            BZ = np.column_stack([gx(0, ix) * gy(0, iy) * gz(d, iz) for ix, iy, iz in local_ijk])
            outs.append(BX @ M_loc.T)
            outs.append(BY @ M_loc.T)
            outs.append(BZ @ M_loc.T)
        return act_ids, outs


def build_dthb_aniso_3d(
    poset: GraphPoset3D,
    px: int,
    py: int,
    pz: int,
    U_sets: Sequence[Sequence[int]],
    diversified: bool = True,
) -> DTHBAnisoSpace3D:
    """Construct Split-then-Truncate anisotropic-degree 3D D-THB space on `(poset, U_sets)`."""
    L = len(poset.levels) - 1
    U = [set(u) for u in U_sets]
    assert U[0] == set(range(len(poset.levels[0].vertices))), "U^0 must equal V_0"
    for l in range(L):
        pi_l = poset.pi[l]
        for v in U[l + 1]:
            assert pi_l[v] in U[l], f"U^{l+1} violates pi-nestedness at vertex {v}"

    div_levels = [build_aniso_level_3d(gl, px, py, pz, diversified=diversified) for gl in poset.levels]
    two_scale = [
        build_aniso_two_scale_3d(poset, div_levels[l], div_levels[l + 1], l, diversified=diversified)
        for l in range(L)
    ]

    S_masks = []
    for l in range(L + 1):
        ul = U[l]
        mask = np.array([all(v in ul for v in verts) for verts in div_levels[l].dof_verts], dtype=bool)
        S_masks.append(mask)

    active: List[List[int]] = []
    for l in range(L):
        ch_of = poset.children_of[l]
        ul1 = U[l + 1]
        act_l = []
        for g, verts in enumerate(div_levels[l].dof_verts):
            if not S_masks[l][g]:
                continue
            fully_covered = all(all(cv in ul1 for cv in ch_of[v]) for v in verts)
            if not fully_covered:
                act_l.append(g)
        active.append(act_l)
    active.append(list(np.flatnonzero(S_masks[L])))

    trunc_mats = []
    for k in range(L):
        keep_mask = (~S_masks[k + 1]).astype(float)
        trunc_mats.append(two_scale[k].multiply(keep_mask[None, :]).tocsr())

    rows_blocks = []
    active_levels: List[int] = []
    active_local_dofs: List[int] = []
    for l in range(L + 1):
        act_l = active[l]
        if not act_l:
            continue
        nl = len(div_levels[l].funcs)
        E_l = sparse.eye(nl, format="csr")[act_l, :]
        for k in range(l, L):
            E_l = E_l @ trunc_mats[k]
        rows_blocks.append(E_l)
        active_levels.extend([l] * len(act_l))
        active_local_dofs.extend(act_l)

    if rows_blocks:
        extraction = sparse.vstack(rows_blocks, format="csr")
    else:
        extraction = sparse.csr_matrix((0, len(div_levels[-1].funcs)))

    return DTHBAnisoSpace3D(
        poset=poset,
        px=px,
        py=py,
        pz=pz,
        levels=div_levels,
        two_scale_mats=two_scale,
        U_sets=U,
        active=active,
        active_levels=active_levels,
        active_local_dofs=active_local_dofs,
        extraction=extraction,
        n_dof=extraction.shape[0],
        diversified=diversified,
    )


def _lift_horizontal_deriv_sparse_3d(
    src_level: DiversifiedAnisoLevel3D,
    dst_level: DiversifiedAnisoLevel3D,
    D_1d: np.ndarray,
    axis: int,
    sign: float = 1.0,
    diversified: bool = True,
) -> sparse.csr_matrix:
    """Universal Support-Inclusion Lifting for a 1D partial derivative at fixed level in 3D."""
    dst_unique: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    for dg, (dt, verts) in enumerate(zip(dst_level.dof_tensor, dst_level.dof_verts)):
        dst_unique.setdefault(dt, []).append((dg, verts))

    rows, cols, vals = [], [], []
    seen = set()
    nbxy_dst = dst_level.nbx * dst_level.nby
    for dt, d_items in dst_unique.items():
        jx = dt % dst_level.nbx
        rem = dt // dst_level.nbx
        jy = rem % dst_level.nby
        jz = rem // dst_level.nby

        if axis == 0:
            parents = np.flatnonzero(np.abs(D_1d[jx, :]) > 1e-13)
            coord_list = [(int(ix), jy, jz, float(D_1d[jx, ix])) for ix in parents]
        elif axis == 1:
            parents = np.flatnonzero(np.abs(D_1d[jy, :]) > 1e-13)
            coord_list = [(jx, int(iy), jz, float(D_1d[jy, iy])) for iy in parents]
        else:
            parents = np.flatnonzero(np.abs(D_1d[jz, :]) > 1e-13)
            coord_list = [(jx, jy, int(iz), float(D_1d[jz, iz])) for iz in parents]

        for ix, iy, iz, dval in coord_list:
            st = ix + src_level.nbx * (iy + src_level.nby * iz)
            w = sign * dval
            for dg, verts in d_items:
                if diversified:
                    sg = src_level.tensor_vid_to_dof.get((st, verts[0]))
                else:
                    sg = None
                    for vid in verts:
                        sg = src_level.tensor_vid_to_dof.get((st, vid))
                        if sg is not None:
                            break
                if sg is not None and (dg, sg) not in seen:
                    seen.add((dg, sg))
                    rows.append(dg)
                    cols.append(sg)
                    vals.append(w)

    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(dst_level.funcs), len(src_level.funcs)))


@dataclass
class DiversifiedDTHBComplex3D:
    p: int
    diversified: bool
    V0: DTHBAnisoSpace3D
    V1x: DTHBAnisoSpace3D
    V1y: DTHBAnisoSpace3D
    V1z: DTHBAnisoSpace3D
    V2x: DTHBAnisoSpace3D
    V2y: DTHBAnisoSpace3D
    V2z: DTHBAnisoSpace3D
    V3: DTHBAnisoSpace3D
    n0: int
    n1: int
    n2: int
    n3: int
    D0: sparse.csr_matrix
    D1: sparse.csr_matrix
    D2: sparse.csr_matrix
    lift_residual_0: float
    lift_residual_1: float
    lift_residual_2: float

    def verify_complex_and_betti(self, tol: float = 1e-10) -> Dict[str, float | int]:
        c10 = (self.D1 @ self.D0).toarray() if self.n0 and self.n1 and self.n2 else np.zeros((1, 1))
        c21 = (self.D2 @ self.D1).toarray() if self.n1 and self.n2 and self.n3 else np.zeros((1, 1))
        norm_10 = float(np.max(np.abs(c10))) if c10.size else 0.0
        norm_21 = float(np.max(np.abs(c21))) if c21.size else 0.0

        def _rank(M: sparse.csr_matrix) -> int:
            if M.shape[0] == 0 or M.shape[1] == 0:
                return 0
            s = np.linalg.svd(M.toarray(), compute_uv=False)
            return int(np.sum(s > tol * max(1.0, float(s[0]) if len(s) else 1.0)))

        r0 = _rank(self.D0)
        r1 = _rank(self.D1)
        r2 = _rank(self.D2)
        b0 = self.n0 - r0
        b1 = (self.n1 - r1) - r0
        b2 = (self.n2 - r2) - r1
        return {
            "n0": int(self.n0),
            "n1": int(self.n1),
            "n2": int(self.n2),
            "n3": int(self.n3),
            "rank_D0": int(r0),
            "rank_D1": int(r1),
            "rank_D2": int(r2),
            "complex_residual_10": norm_10,
            "complex_residual_21": norm_21,
            "lift_residual_0": float(self.lift_residual_0),
            "lift_residual_1": float(self.lift_residual_1),
            "lift_residual_2": float(self.lift_residual_2),
            "b0": int(b0),
            "b1": int(b1),
            "b2": int(b2),
        }


def build_dthb_complex_3d(
    poset: GraphPoset3D,
    p: int,
    U0_sets: Sequence[Sequence[int]],
    U1_sets: Optional[Sequence[Sequence[int]]] = None,
    U2_sets: Optional[Sequence[Sequence[int]]] = None,
    U3_sets: Optional[Sequence[Sequence[int]]] = None,
    diversified: bool = True,
) -> DiversifiedDTHBComplex3D:
    """Build 3D multilevel D-THB de Rham complex V^0 -> V^1 -> V^2 -> V^3."""
    if p < 1:
        raise ValueError("3D de Rham complex requires p >= 1")
    if U1_sets is None:
        U1_sets = U0_sets
    if U2_sets is None:
        U2_sets = U1_sets
    if U3_sets is None:
        U3_sets = U2_sets

    V0 = build_dthb_aniso_3d(poset, p, p, p, U0_sets, diversified=diversified)
    V1x = build_dthb_aniso_3d(poset, p - 1, p, p, U1_sets, diversified=diversified)
    V1y = build_dthb_aniso_3d(poset, p, p - 1, p, U1_sets, diversified=diversified)
    V1z = build_dthb_aniso_3d(poset, p, p, p - 1, U1_sets, diversified=diversified)
    V2x = build_dthb_aniso_3d(poset, p, p - 1, p - 1, U2_sets, diversified=diversified)
    V2y = build_dthb_aniso_3d(poset, p - 1, p, p - 1, U2_sets, diversified=diversified)
    V2z = build_dthb_aniso_3d(poset, p - 1, p - 1, p, U2_sets, diversified=diversified)
    V3 = build_dthb_aniso_3d(poset, p - 1, p - 1, p - 1, U3_sets, diversified=diversified)

    gl_L = poset.levels[-1]
    x0, x1, y0, y1, z0, z1 = gl_L.bbox
    Dx_L = _trimmed_deriv_matrix_1d(x0, x1, gl_L.nx, p)
    Dy_L = _trimmed_deriv_matrix_1d(y0, y1, gl_L.ny, p)
    Dz_L = _trimmed_deriv_matrix_1d(z0, z1, gl_L.nz, p)

    def _project_op(E_src: sparse.csr_matrix, E_dst: sparse.csr_matrix, D_fine: sparse.csr_matrix) -> Tuple[sparse.csr_matrix, float]:
        if E_src.shape[0] == 0 or E_dst.shape[0] == 0:
            return sparse.csr_matrix((E_dst.shape[0], E_src.shape[0])), 0.0
        target = (D_fine @ E_src.T).toarray()
        gram = (E_dst @ E_dst.T).tocsc()
        rhs = E_dst @ target
        D_act = spsolve(gram, rhs)
        if D_act.ndim == 1:
            D_act = D_act.reshape(E_dst.shape[0], E_src.shape[0])
        res = float(np.max(np.abs(E_dst.T @ D_act - target)))
        D_act[np.abs(D_act) < 1e-13] = 0.0
        return sparse.csr_matrix(D_act), res

    # grad: V0 -> (V1x, V1y, V1z)
    D0x_f = _lift_horizontal_deriv_sparse_3d(V0.levels[-1], V1x.levels[-1], Dx_L, axis=0, sign=1.0, diversified=diversified)
    D0y_f = _lift_horizontal_deriv_sparse_3d(V0.levels[-1], V1y.levels[-1], Dy_L, axis=1, sign=1.0, diversified=diversified)
    D0z_f = _lift_horizontal_deriv_sparse_3d(V0.levels[-1], V1z.levels[-1], Dz_L, axis=2, sign=1.0, diversified=diversified)
    D0x, r0x = _project_op(V0.extraction, V1x.extraction, D0x_f)
    D0y, r0y = _project_op(V0.extraction, V1y.extraction, D0y_f)
    D0z, r0z = _project_op(V0.extraction, V1z.extraction, D0z_f)
    D0 = sparse.vstack([D0x, D0y, D0z], format="csr")

    # curl: (V1x, V1y, V1z) -> (V2x, V2y, V2z)
    # (d_y w_z - d_z w_y, d_z w_x - d_x w_z, d_x w_y - d_y w_x)
    C_xy_f = _lift_horizontal_deriv_sparse_3d(V1y.levels[-1], V2x.levels[-1], Dz_L, axis=2, sign=-1.0, diversified=diversified)
    C_xz_f = _lift_horizontal_deriv_sparse_3d(V1z.levels[-1], V2x.levels[-1], Dy_L, axis=1, sign=1.0, diversified=diversified)
    C_yx_f = _lift_horizontal_deriv_sparse_3d(V1x.levels[-1], V2y.levels[-1], Dz_L, axis=2, sign=1.0, diversified=diversified)
    C_yz_f = _lift_horizontal_deriv_sparse_3d(V1z.levels[-1], V2y.levels[-1], Dx_L, axis=0, sign=-1.0, diversified=diversified)
    C_zx_f = _lift_horizontal_deriv_sparse_3d(V1x.levels[-1], V2z.levels[-1], Dy_L, axis=1, sign=-1.0, diversified=diversified)
    C_zy_f = _lift_horizontal_deriv_sparse_3d(V1y.levels[-1], V2z.levels[-1], Dx_L, axis=0, sign=1.0, diversified=diversified)

    C_xy, r1_xy = _project_op(V1y.extraction, V2x.extraction, C_xy_f)
    C_xz, r1_xz = _project_op(V1z.extraction, V2x.extraction, C_xz_f)
    C_yx, r1_yx = _project_op(V1x.extraction, V2y.extraction, C_yx_f)
    C_yz, r1_yz = _project_op(V1z.extraction, V2y.extraction, C_yz_f)
    C_zx, r1_zx = _project_op(V1x.extraction, V2z.extraction, C_zx_f)
    C_zy, r1_zy = _project_op(V1y.extraction, V2z.extraction, C_zy_f)

    Z_1x2x = sparse.csr_matrix((V2x.n_dof, V1x.n_dof))
    Z_1y2y = sparse.csr_matrix((V2y.n_dof, V1y.n_dof))
    Z_1z2z = sparse.csr_matrix((V2z.n_dof, V1z.n_dof))
    D1 = sparse.bmat([
        [Z_1x2x, C_xy, C_xz],
        [C_yx, Z_1y2y, C_yz],
        [C_zx, C_zy, Z_1z2z],
    ], format="csr")

    # div: (V2x, V2y, V2z) -> V3
    D2x_f = _lift_horizontal_deriv_sparse_3d(V2x.levels[-1], V3.levels[-1], Dx_L, axis=0, sign=1.0, diversified=diversified)
    D2y_f = _lift_horizontal_deriv_sparse_3d(V2y.levels[-1], V3.levels[-1], Dy_L, axis=1, sign=1.0, diversified=diversified)
    D2z_f = _lift_horizontal_deriv_sparse_3d(V2z.levels[-1], V3.levels[-1], Dz_L, axis=2, sign=1.0, diversified=diversified)
    D2x, r2x = _project_op(V2x.extraction, V3.extraction, D2x_f)
    D2y, r2y = _project_op(V2y.extraction, V3.extraction, D2y_f)
    D2z, r2z = _project_op(V2z.extraction, V3.extraction, D2z_f)
    D2 = sparse.hstack([D2x, D2y, D2z], format="csr")

    return DiversifiedDTHBComplex3D(
        p=p,
        diversified=diversified,
        V0=V0, V1x=V1x, V1y=V1y, V1z=V1z,
        V2x=V2x, V2y=V2y, V2z=V2z, V3=V3,
        n0=V0.n_dof,
        n1=V1x.n_dof + V1y.n_dof + V1z.n_dof,
        n2=V2x.n_dof + V2y.n_dof + V2z.n_dof,
        n3=V3.n_dof,
        D0=D0, D1=D1, D2=D2,
        lift_residual_0=max(r0x, r0y, r0z),
        lift_residual_1=max(r1_xy, r1_xz, r1_yx, r1_yz, r1_zx, r1_zy),
        lift_residual_2=max(r2x, r2y, r2z),
    )


def assemble_mass_matrix_3d(
    space: DTHBAnisoSpace3D,
    weight_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> sparse.csr_matrix:
    """Assemble L^2 mass matrix M_{ij} = int_Omega w(x) B_i(x) B_j(x) dx on 3D D-THB space."""
    rows, cols, vals = [], [], []
    for v in space.poset.levels[-1].vertices:
        act, [N] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        if len(act) == 0:
            continue
        w = v.quad_wts if weight_fn is None else v.quad_wts * weight_fn(v.quad_pts)
        Ke = (N * w[:, None]).T @ N
        ii, jj = np.meshgrid(act, act, indexing="ij")
        rows.append(ii.ravel())
        cols.append(jj.ravel())
        vals.append(Ke.ravel())
    if not rows:
        return sparse.csr_matrix((space.n_dof, space.n_dof))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(space.n_dof, space.n_dof),
    )


def assemble_full_face_ghost_3d(
    space: DTHBAnisoSpace3D,
    gamma_g: float = 1e-2,
    max_order: Optional[int] = None,
) -> sparse.csr_matrix:
    """Assemble E_L-restricted full-face ghost penalty in 3D across shared interior faces."""
    gl = space.poset.levels[-1]
    p_max = max(space.px, space.py, space.pz)
    if max_order is None:
        max_order = p_max
    if max_order < 1 or gamma_g <= 0.0:
        return sparse.csr_matrix((space.n_dof, space.n_dof))

    g1p, g1w = _gauss_1d(max(2, p_max + 1))
    rows, cols, vals = [], [], []
    seen_edges = set()

    for u_vid in range(len(gl.vertices)):
        vu = gl.vertices[u_vid]
        bu = vu.sub_box
        iu, ju, ku = vu.cell_ijk
        for v_vid in gl.adj[u_vid]:
            edge = (min(u_vid, v_vid), max(u_vid, v_vid))
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            vv = gl.vertices[v_vid]
            bv = vv.sub_box
            iv, jv, kv = vv.cell_ijk
            di, dj, dk = iv - iu, jv - ju, kv - ku
            if abs(di) + abs(dj) + abs(dk) != 1:
                continue

            if di != 0:
                axis = 0
                xf = vu.box[1] if di > 0 else vu.box[0]
                a1, b1 = max(bu[2], bv[2]), min(bu[3], bv[3])
                a2, b2 = max(bu[4], bv[4]), min(bu[5], bv[5])
                if b1 - a1 <= 1e-12 or b2 - a2 <= 1e-12:
                    continue
                p1 = a1 + g1p * (b1 - a1)
                p2 = a2 + g1p * (b2 - a2)
                G1, G2 = np.meshgrid(p1, p2, indexing="ij")
                W1, W2 = np.meshgrid(g1w * (b1 - a1), g1w * (b2 - a2), indexing="ij")
                f_pts = np.column_stack([np.full(G1.size, xf), G1.ravel(), G2.ravel()])
                f_wts = (W1 * W2).ravel()
                h_f = gl.hx
            elif dj != 0:
                axis = 1
                yf = vu.box[3] if dj > 0 else vu.box[2]
                a0, b0 = max(bu[0], bv[0]), min(bu[1], bv[1])
                a2, b2 = max(bu[4], bv[4]), min(bu[5], bv[5])
                if b0 - a0 <= 1e-12 or b2 - a2 <= 1e-12:
                    continue
                p0 = a0 + g1p * (b0 - a0)
                p2 = a2 + g1p * (b2 - a2)
                G0, G2 = np.meshgrid(p0, p2, indexing="ij")
                W0, W2 = np.meshgrid(g1w * (b0 - a0), g1w * (b2 - a2), indexing="ij")
                f_pts = np.column_stack([G0.ravel(), np.full(G0.size, yf), G2.ravel()])
                f_wts = (W0 * W2).ravel()
                h_f = gl.hy
            else:
                axis = 2
                zf = vu.box[5] if dk > 0 else vu.box[4]
                a0, b0 = max(bu[0], bv[0]), min(bu[1], bv[1])
                a1, b1 = max(bu[2], bv[2]), min(bu[3], bv[3])
                if b0 - a0 <= 1e-12 or b1 - a1 <= 1e-12:
                    continue
                p0 = a0 + g1p * (b0 - a0)
                p1 = a1 + g1p * (b1 - a1)
                G0, G1 = np.meshgrid(p0, p1, indexing="ij")
                W0, W1 = np.meshgrid(g1w * (b0 - a0), g1w * (b1 - a1), indexing="ij")
                f_pts = np.column_stack([G0.ravel(), G1.ravel(), np.full(G0.size, zf)])
                f_wts = (W0 * W1).ravel()
                h_f = gl.hz

            md = min(max_order, [space.px, space.py, space.pz][axis])
            if md < 1:
                continue
            au, ou = space.eval_on_vertex(u_vid, f_pts, max_deriv=md, span_override=True)
            av, ov = space.eval_on_vertex(v_vid, f_pts, max_deriv=md, span_override=True)
            union = np.union1d(au, av)
            if len(union) == 0:
                continue
            um = {int(g): idx for idx, g in enumerate(au)}
            vm = {int(g): idx for idx, g in enumerate(av)}
            Ke = np.zeros((len(union), len(union)), dtype=float)
            for k in range(1, md + 1):
                idx_out = 1 + 3 * (k - 1) + axis
                Ju = np.zeros((len(f_pts), len(union)), dtype=float)
                Jv = np.zeros((len(f_pts), len(union)), dtype=float)
                for col_i, g in enumerate(union):
                    gi = um.get(int(g))
                    if gi is not None:
                        Ju[:, col_i] = ou[idx_out][:, gi]
                    gj = vm.get(int(g))
                    if gj is not None:
                        Jv[:, col_i] = ov[idx_out][:, gj]
                J = Ju - Jv
                Ke += gamma_g * (h_f ** (2 * k - 1)) * ((J * f_wts[:, None]).T @ J)

            ii, jj = np.meshgrid(union, union, indexing="ij")
            rows.append(ii.ravel())
            cols.append(jj.ravel())
            vals.append(Ke.ravel())

    if not rows:
        return sparse.csr_matrix((space.n_dof, space.n_dof))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(space.n_dof, space.n_dof),
    )
