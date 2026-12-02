"""Multilevel Diversified Isogeometric de Rham Complexes and 1-Form Hodge-Laplacian (Paper 2).

Constructs anisotropic-degree Split-then-Truncate D-THB differential-form spaces on the Exact
Cell-Component Graph Poset (G_l, pi_l), lifts exterior derivatives d^k via Universal
Support-Inclusion Lifting (with trimmed Curry-Schoenberg identities), projects onto active
D-THB bases, and evaluates discrete Betti numbers and 1-form Hodge-Laplacian spectra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from .dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots, two_scale_matrix_1d
from .exact_graph import GraphPoset2D, LevelGraph2D


def _two_scale_matrix_1d_safe(a: float, b: float, n_el_coarse: int, p: int) -> sparse.csr_matrix:
    """Exact two-scale matrix M (n_c, n_f) supporting degree p >= 0 (including p = 0 piecewise constants)."""
    if p == 0:
        rows, cols, vals = [], [], []
        for c in range(n_el_coarse):
            rows.extend([c, c])
            cols.extend([2 * c, 2 * c + 1])
            vals.extend([1.0, 1.0])
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_el_coarse, 2 * n_el_coarse))
    return two_scale_matrix_1d(a, b, n_el_coarse, p)


def _trimmed_deriv_matrix_1d(a: float, b: float, n_el: int, p: int) -> np.ndarray:
    """Exact trimmed Curry-Schoenberg matrix D (n_{p-1}, n_p): d/dx B_{i,p} = sum_j D_{j,i} B_{j,p-1}.

    Satisfies D_{i-1,i} = +p / (xi_{i+p} - xi_i) and D_{i,i} = -p / (xi_{i+p+1} - xi_{i+1}).
    """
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


@dataclass
class DiversifiedAnisoLevel2D:
    level: int
    px: int
    py: int
    nx: int
    ny: int
    nbx: int
    nby: int
    knots_x: np.ndarray
    knots_y: np.ndarray
    funcs: List[Tuple[int, Tuple[int, ...]]]
    tensor_vid_to_dof: Dict[Tuple[int, int], int]
    dof_verts: List[Tuple[int, ...]]
    dof_tensor: List[int]


def build_aniso_level_2d(
    gl: LevelGraph2D,
    px: int,
    py: int,
    diversified: bool = True,
) -> DiversifiedAnisoLevel2D:
    """Build diversified (or unsplit baseline) anisotropic-degree (px, py) spline space on G_l."""
    x0, x1, y0, y1 = gl.bbox
    kx = open_uniform_knots(x0, x1, gl.nx, px)
    ky = open_uniform_knots(y0, y1, gl.ny, py)
    nbx = gl.nx + px
    nby = gl.ny + py

    funcs: List[Tuple[int, Tuple[int, ...]]] = []
    tensor_vid_to_dof: Dict[Tuple[int, int], int] = {}
    dof_verts: List[Tuple[int, ...]] = []
    dof_tensor: List[int] = []

    for iy in range(nby):
        cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, py)
        for ix in range(nbx):
            cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, px)
            i_tensor = ix + nbx * iy
            cells = [(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
            if diversified:
                comps = gl.induced_components(cells)
            else:
                vids = sorted({vid for ij in cells for vid in gl.cell_to_verts.get(ij, ())})
                comps = [vids] if vids else []
            for comp in comps:
                g = len(funcs)
                comp_t = tuple(comp)
                funcs.append((i_tensor, comp_t))
                dof_verts.append(comp_t)
                dof_tensor.append(i_tensor)
                for vid in comp_t:
                    tensor_vid_to_dof[(i_tensor, vid)] = g

    return DiversifiedAnisoLevel2D(
        level=gl.level,
        px=px,
        py=py,
        nx=gl.nx,
        ny=gl.ny,
        nbx=nbx,
        nby=nby,
        knots_x=kx,
        knots_y=ky,
        funcs=funcs,
        tensor_vid_to_dof=tensor_vid_to_dof,
        dof_verts=dof_verts,
        dof_tensor=dof_tensor,
    )


def build_aniso_two_scale_2d(
    poset: GraphPoset2D,
    dl_c: DiversifiedAnisoLevel2D,
    dl_f: DiversifiedAnisoLevel2D,
    level_c: int,
    diversified: bool = True,
) -> sparse.csr_matrix:
    """Exact component-indexed (or unsplit) two-scale matrix M (n_c, n_f) for anisotropic (px, py)."""
    x0, x1, y0, y1 = poset.levels[level_c].bbox
    Mx = _two_scale_matrix_1d_safe(x0, x1, dl_c.nx, dl_c.px).toarray()
    My = _two_scale_matrix_1d_safe(y0, y1, dl_c.ny, dl_c.py).toarray()
    pi = poset.pi[level_c]

    fine_by_tensor: List[List[int]] = [[] for _ in range(dl_f.nbx * dl_f.nby)]
    for gf, j_ten in enumerate(dl_f.dof_tensor):
        fine_by_tensor[j_ten].append(gf)

    rows, cols, vals = [], [], []
    seen_pairs = set()
    for iy_c in range(dl_c.nby):
        jy_nz = np.flatnonzero(np.abs(My[iy_c, :]) > 1e-13)
        for ix_c in range(dl_c.nbx):
            ix_nz = np.flatnonzero(np.abs(Mx[ix_c, :]) > 1e-13)
            i_ten = ix_c + dl_c.nbx * iy_c
            for jy in jy_nz:
                wy = float(My[iy_c, jy])
                for jx in ix_nz:
                    c_ij = float(Mx[ix_c, jx]) * wy
                    j_ten = int(jx) + dl_f.nbx * int(jy)
                    for gf in fine_by_tensor[j_ten]:
                        if diversified:
                            vf0 = dl_f.dof_verts[gf][0]
                            vp0 = pi[vf0]
                            gc = dl_c.tensor_vid_to_dof.get((i_ten, vp0))
                        else:
                            # Unsplit: map to unique tensor entry at level_c intersecting fine support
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
class DTHBAnisoSpace2D:
    poset: GraphPoset2D
    px: int
    py: int
    levels: List[DiversifiedAnisoLevel2D]
    two_scale_mats: List[sparse.csr_matrix]
    U_sets: List[set]
    active: List[List[int]]
    active_levels: List[int]
    active_local_dofs: List[int]
    extraction: sparse.csr_matrix  # (n_dof, n_finest_div)
    n_dof: int
    diversified: bool = True

    def _local_fine_table(self, vid_L: int) -> Tuple[List[int], List[Tuple[int, int]]]:
        dl_L = self.levels[-1]
        ci, cj = self.poset.levels[-1].vertices[vid_L].cell_ij
        local_g: List[int] = []
        local_ij: List[Tuple[int, int]] = []
        for ly in range(self.py + 1):
            iy = cj + ly
            for lx in range(self.px + 1):
                ix = ci + lx
                jt = ix + dl_L.nbx * iy
                gf = dl_L.tensor_vid_to_dof.get((jt, vid_L))
                if gf is not None:
                    local_g.append(gf)
                    local_ij.append((ix, iy))
        return local_g, local_ij

    def eval_on_vertex(
        self,
        vid_L: int,
        pts: np.ndarray,
        max_deriv: int = 1,
        span_override: bool = False,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Evaluate active D-THB basis and derivatives up to `max_deriv` (<= 3) on `vid_L`.

        Returns `(act_ids, outputs)` where:
        - `max_deriv == 0`: `[N]`
        - `max_deriv == 1`: `[N, Nx, Ny]`
        - `max_deriv == 2`: `[N, Nx, Ny, Nxx, Nyy]`
        - `max_deriv == 3`: `[N, Nx, Ny, Nxx, Nyy, Nxxx, Nyyy]`
        """
        dl_L = self.levels[-1]
        v = self.poset.levels[-1].vertices[vid_L]
        ci, cj = v.cell_ij
        md = max_deriv
        sx = ci if span_override else None
        sy = cj if span_override else None
        bx = bspline_eval_1d(dl_L.knots_x, self.px, pts[:, 0], max_deriv=min(md, self.px), span_idx=sx)
        by = bspline_eval_1d(dl_L.knots_y, self.py, pts[:, 1], max_deriv=min(md, self.py), span_idx=sy)
        z = np.zeros(len(pts), dtype=float)

        def get_bx(d: int, ix: int) -> np.ndarray:
            return bx[d][:, ix] if d < len(bx) else z

        def get_by(d: int, iy: int) -> np.ndarray:
            return by[d][:, iy] if d < len(by) else z

        local_g, local_ij = self._local_fine_table(vid_L)
        n_outs = 1 + 2 * md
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

        BV = np.column_stack([get_bx(0, ix) * get_by(0, iy) for ix, iy in local_ij])
        outs = [BV @ M_loc.T]
        for d in range(1, md + 1):
            BX = np.column_stack([get_bx(d, ix) * get_by(0, iy) for ix, iy in local_ij])
            BY = np.column_stack([get_bx(0, ix) * get_by(d, iy) for ix, iy in local_ij])
            outs.append(BX @ M_loc.T)
            outs.append(BY @ M_loc.T)
        return act_ids, outs


def build_dthb_aniso_2d(
    poset: GraphPoset2D,
    px: int,
    py: int,
    U_sets: Sequence[Sequence[int]],
    diversified: bool = True,
) -> DTHBAnisoSpace2D:
    """Construct Split-then-Truncate anisotropic-degree D-THB space on `(poset, U_sets)`."""
    L = len(poset.levels) - 1
    U = [set(u) for u in U_sets]
    assert U[0] == set(range(len(poset.levels[0].vertices))), "U^0 must equal V_0"
    for l in range(L):
        pi_l = poset.pi[l]
        for v in U[l + 1]:
            assert pi_l[v] in U[l], f"U^{l+1} violates pi-nestedness at vertex {v}"

    div_levels = [build_aniso_level_2d(gl, px, py, diversified=diversified) for gl in poset.levels]
    two_scale = [
        build_aniso_two_scale_2d(poset, div_levels[l], div_levels[l + 1], l, diversified=diversified)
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
    active_levels = []
    active_local_dofs = []
    for l in range(L + 1):
        act_l = active[l]
        if not act_l:
            continue
        nl = len(div_levels[l].funcs)
        E_l = sparse.eye(nl, format="csr")[act_l, :]
        for k in range(l, L):
            E_l = E_l @ trunc_mats[k]
        rows_blocks.append(E_l)
        for g in act_l:
            active_levels.append(l)
            active_local_dofs.append(g)

    n_fine = len(div_levels[-1].funcs)
    extraction = sparse.vstack(rows_blocks, format="csr") if rows_blocks else sparse.csr_matrix((0, n_fine))
    extraction.eliminate_zeros()

    return DTHBAnisoSpace2D(
        poset=poset,
        px=px,
        py=py,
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


def _lift_horizontal_deriv_sparse(
    src_level: DiversifiedAnisoLevel2D,
    dst_level: DiversifiedAnisoLevel2D,
    D_1d: np.ndarray,
    axis: int,
    sign: float = 1.0,
    diversified: bool = True,
) -> sparse.csr_matrix:
    """Universal Support-Inclusion Lifting (Lemma 2.1) for a 1D partial derivative at fixed level."""
    dst_unique: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    for dg, (dt, verts) in enumerate(zip(dst_level.dof_tensor, dst_level.dof_verts)):
        dst_unique.setdefault(dt, []).append((dg, verts))

    rows, cols, vals = [], [], []
    seen = set()
    for dt, d_items in dst_unique.items():
        jx, jy = dt % dst_level.nbx, dt // dst_level.nbx
        if axis == 0:
            parents = np.flatnonzero(np.abs(D_1d[jx, :]) > 1e-13)
            for ix in parents:
                st = int(ix) + src_level.nbx * jy
                w = sign * float(D_1d[jx, ix])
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
        else:
            parents = np.flatnonzero(np.abs(D_1d[jy, :]) > 1e-13)
            for iy in parents:
                st = jx + src_level.nbx * int(iy)
                w = sign * float(D_1d[jy, iy])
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
class DiversifiedDTHBComplex2D:
    p: int
    diversified: bool
    V0: DTHBAnisoSpace2D
    V1x: DTHBAnisoSpace2D
    V1y: DTHBAnisoSpace2D
    V2: DTHBAnisoSpace2D
    n0: int
    n1: int
    n2: int
    D0: np.ndarray
    D1: np.ndarray
    lift_residual_0: float
    lift_residual_1: float

    def verify_complex_and_betti(self, tol: float = 1e-10) -> Dict[str, float | int]:
        norm_comp = float(np.linalg.norm(self.D1 @ self.D0, ord=np.inf)) if self.D0.size and self.D1.size else 0.0
        s0 = np.linalg.svd(self.D0, compute_uv=False) if self.D0.size else np.zeros(0)
        s1 = np.linalg.svd(self.D1, compute_uv=False) if self.D1.size else np.zeros(0)
        rank0 = int(np.sum(s0 > tol * max(1.0, float(s0[0]) if len(s0) else 1.0)))
        rank1 = int(np.sum(s1 > tol * max(1.0, float(s1[0]) if len(s1) else 1.0)))
        b0 = self.n0 - rank0
        b1 = (self.n1 - rank1) - rank0
        return {
            "n0": int(self.n0),
            "n1": int(self.n1),
            "n2": int(self.n2),
            "rank_D0": int(rank0),
            "rank_D1": int(rank1),
            "complex_residual": norm_comp,
            "lift_residual_0": float(self.lift_residual_0),
            "lift_residual_1": float(self.lift_residual_1),
            "b0": int(b0),
            "b1": int(b1),
        }


def build_dthb_complex_2d(
    poset: GraphPoset2D,
    p: int,
    U0_sets: Sequence[Sequence[int]],
    U1_sets: Optional[Sequence[Sequence[int]]] = None,
    U2_sets: Optional[Sequence[Sequence[int]]] = None,
    diversified: bool = True,
) -> DiversifiedDTHBComplex2D:
    """Build multilevel D-THB 2D de Rham complex V^0 -> V^1 -> V^2 (grad -> rot)."""
    if U1_sets is None:
        U1_sets = U0_sets
    if U2_sets is None:
        U2_sets = U1_sets

    V0 = build_dthb_aniso_2d(poset, p, p, U0_sets, diversified=diversified)
    V1x = build_dthb_aniso_2d(poset, p - 1, p, U1_sets, diversified=diversified)
    V1y = build_dthb_aniso_2d(poset, p, p - 1, U1_sets, diversified=diversified)
    V2 = build_dthb_aniso_2d(poset, p - 1, p - 1, U2_sets, diversified=diversified)

    gl_L = poset.levels[-1]
    x0, x1, y0, y1 = gl_L.bbox
    Dx_L = _trimmed_deriv_matrix_1d(x0, x1, gl_L.nx, p)
    Dy_L = _trimmed_deriv_matrix_1d(y0, y1, gl_L.ny, p)

    D0x_L = _lift_horizontal_deriv_sparse(V0.levels[-1], V1x.levels[-1], Dx_L, axis=0, sign=1.0, diversified=diversified)
    D0y_L = _lift_horizontal_deriv_sparse(V0.levels[-1], V1y.levels[-1], Dy_L, axis=1, sign=1.0, diversified=diversified)
    # rot(u_x, u_y) = d/dx u_y - d/dy u_x
    D1x_L = _lift_horizontal_deriv_sparse(V1x.levels[-1], V2.levels[-1], Dy_L, axis=1, sign=-1.0, diversified=diversified)
    D1y_L = _lift_horizontal_deriv_sparse(V1y.levels[-1], V2.levels[-1], Dx_L, axis=0, sign=1.0, diversified=diversified)

    def _project_op(E_src: sparse.csr_matrix, E_dst: sparse.csr_matrix, D_fine: sparse.csr_matrix) -> Tuple[np.ndarray, float]:
        if E_src.shape[0] == 0 or E_dst.shape[0] == 0:
            return np.zeros((E_dst.shape[0], E_src.shape[0]), dtype=float), 0.0
        target = (D_fine @ E_src.T).toarray()  # (n_fine_dst, n_act_src)
        gram = (E_dst @ E_dst.T).tocsc()
        rhs = E_dst @ target
        D_act = spsolve(gram, rhs)
        if D_act.ndim == 1:
            D_act = D_act.reshape(E_dst.shape[0], E_src.shape[0])
        res = float(np.max(np.abs(E_dst.T @ D_act - target)))
        return np.asarray(D_act, dtype=float), res

    D0x, r0x = _project_op(V0.extraction, V1x.extraction, D0x_L)
    D0y, r0y = _project_op(V0.extraction, V1y.extraction, D0y_L)
    D1x, r1x = _project_op(V1x.extraction, V2.extraction, D1x_L)
    D1y, r1y = _project_op(V1y.extraction, V2.extraction, D1y_L)

    D0 = np.vstack([D0x, D0y])
    D1 = np.hstack([D1x, D1y])
    return DiversifiedDTHBComplex2D(
        p=p,
        diversified=diversified,
        V0=V0,
        V1x=V1x,
        V1y=V1y,
        V2=V2,
        n0=V0.n_dof,
        n1=V1x.n_dof + V1y.n_dof,
        n2=V2.n_dof,
        D0=D0,
        D1=D1,
        lift_residual_0=max(r0x, r0y),
        lift_residual_1=max(r1x, r1y),
    )


def assemble_mass_matrix_2d(space: DTHBAnisoSpace2D) -> np.ndarray:
    """Exact L^2 mass matrix integrated strictly over physical vertices v in V_L."""
    n = space.n_dof
    M = np.zeros((n, n), dtype=float)
    for v in space.poset.levels[-1].vertices:
        ids, [N] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        if len(ids) == 0:
            continue
        M[np.ix_(ids, ids)] += (N.T * v.quad_wts) @ N
    return 0.5 * (M + M.T)


def compute_hodge_laplacian_1_spectrum(
    cpx: DiversifiedDTHBComplex2D,
    n_eigs: int = 8,
    zero_tol: float = 1e-8,
) -> Dict[str, object]:
    """Solve 1-form discrete Hodge-Laplacian (M1 D0 M0^{-1} D0^T M1 + D1^T M2 D1) w = lam M1 w."""
    M0 = assemble_mass_matrix_2d(cpx.V0)
    M1x = assemble_mass_matrix_2d(cpx.V1x)
    M1y = assemble_mass_matrix_2d(cpx.V1y)
    M2 = assemble_mass_matrix_2d(cpx.V2)
    M1 = linalg.block_diag(M1x, M1y)

    M0_reg = M0 + 1e-14 * (np.trace(M0) / max(1, M0.shape[0])) * np.eye(M0.shape[0])
    C = linalg.solve(M0_reg, cpx.D0.T @ M1, assume_a="pos")
    L_co = M1 @ cpx.D0 @ C
    L_curl = cpx.D1.T @ M2 @ cpx.D1
    L1 = 0.5 * ((L_co + L_curl) + (L_co + L_curl).T)

    M1_sym = 0.5 * (M1 + M1.T)
    m1_evals = linalg.eigvalsh(M1_sym)
    if float(m1_evals[0]) > 1e-14 * max(1.0, float(m1_evals[-1])):
        evals = linalg.eigh(L1, M1_sym, eigvals_only=True)
    else:
        M1_reg = M1_sym + 1e-13 * max(1e-15, float(m1_evals[-1])) * np.eye(M1_sym.shape[0])
        evals = linalg.eigh(L1, M1_reg, eigvals_only=True)
    evals = np.maximum(np.sort(evals), 0.0)

    n_zero = int(np.sum(evals < zero_tol))
    return {
        "evals": evals[:n_eigs].tolist(),
        "n_zero": n_zero,
        "lambda_min_pos": float(evals[n_zero]) if n_zero < len(evals) else float("inf"),
        "dim_M0": int(M0.shape[0]),
        "dim_M1": int(M1.shape[0]),
        "dim_M2": int(M2.shape[0]),
    }
