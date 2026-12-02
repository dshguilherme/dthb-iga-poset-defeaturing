"""Split-then-Truncate D-THB splines (p = 1..3, L >= 0) and Truncate-then-Split baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from .exact_graph import GraphPoset2D, GraphPoset3D, LevelGraph2D, LevelGraph3D


def open_uniform_knots(a: float, b: float, n_el: int, p: int) -> np.ndarray:
    interior = np.linspace(a, b, n_el + 1)
    return np.concatenate([np.full(p, a), interior, np.full(p, b)])


def _deriv_step_1d(knots: np.ndarray, q: int, prev: np.ndarray) -> np.ndarray:
    """Compute one Cox-de Boor derivative step from degree q-1 array `prev`."""
    nx, n_prev = prev.shape
    n_cur = n_prev - 1
    out = np.zeros((nx, n_cur), dtype=float)
    if q < 1:
        return out
    for i in range(n_cur):
        d1 = knots[i + q] - knots[i]
        d2 = knots[i + q + 1] - knots[i + 1]
        if d1 > 1e-15:
            out[:, i] += (q / d1) * prev[:, i]
        if d2 > 1e-15:
            out[:, i] -= (q / d2) * prev[:, i + 1]
    return out


def bspline_eval_1d(
    knots: np.ndarray,
    p: int,
    x: np.ndarray,
    max_deriv: int = 1,
    span_idx: Optional[int] = None,
) -> List[np.ndarray]:
    """Evaluate all n_basis 1D B-splines and derivatives up to max_deriv (<= 3) at points x.

    When `span_idx` is given (0 <= span_idx < n_el), evaluates the exact polynomial continuation
    from knot span [knots[p+span_idx], knots[p+span_idx+1]) at arbitrary coordinates x.
    Returns list `out` of length max_deriv+1 where `out[d]` has shape (len(x), n_basis).
    """
    m = len(knots) - 1
    n_basis = m - p
    x = np.asarray(x, dtype=float)
    nx = len(x)

    N0 = np.zeros((nx, m), dtype=float)
    if span_idx is not None:
        N0[:, p + span_idx] = 1.0
    else:
        for i in range(p, m - p):
            t0, t1 = knots[i], knots[i + 1]
            if i == m - p - 1:
                mask = (x >= t0 - 1e-14) & (x <= t1 + 1e-14)
            else:
                mask = (x >= t0 - 1e-14) & (x < t1)
            N0[mask, i] = 1.0

    tables = [N0]
    for k in range(1, p + 1):
        prev = tables[-1]
        cur = np.zeros((nx, m - k), dtype=float)
        for i in range(m - k):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 > 1e-15:
                cur[:, i] += ((x - knots[i]) / d1) * prev[:, i]
            if d2 > 1e-15:
                cur[:, i] += ((knots[i + k + 1] - x) / d2) * prev[:, i + 1]
        tables.append(cur)

    out = [tables[p]]
    if max_deriv >= 1:
        D1 = _deriv_step_1d(knots, p, tables[p - 1]) if p >= 1 else np.zeros((nx, n_basis), dtype=float)
        out.append(D1)

    if max_deriv >= 2:
        if p >= 2:
            D1_pm1 = _deriv_step_1d(knots, p - 1, tables[p - 2])
            D2 = _deriv_step_1d(knots, p, D1_pm1)
        else:
            D2 = np.zeros((nx, n_basis), dtype=float)
        out.append(D2)

    if max_deriv >= 3:
        if p >= 3:
            D1_pm2 = _deriv_step_1d(knots, p - 2, tables[p - 3])
            D2_pm1 = _deriv_step_1d(knots, p - 1, D1_pm2)
            D3 = _deriv_step_1d(knots, p, D2_pm1)
        else:
            D3 = np.zeros((nx, n_basis), dtype=float)
        out.append(D3)

    return out


def two_scale_matrix_1d(a: float, b: float, n_el_coarse: int, p: int) -> sparse.csr_matrix:
    """Exact two-scale subdivision matrix M of shape (n_coarse, n_fine) with B^c = M @ B^f."""
    kc = open_uniform_knots(a, b, n_el_coarse, p)
    kf = open_uniform_knots(a, b, 2 * n_el_coarse, p)
    nf = len(kf) - p - 1
    nc = len(kc) - p - 1

    # Greville abscissae on fine grid give a well-conditioned collocation set for S_p(kf)
    grev = np.array([np.mean(kf[j + 1 : j + p + 1]) for j in range(nf)])
    Bf = bspline_eval_1d(kf, p, grev, max_deriv=0)[0]  # (nf, nf)
    Bc = bspline_eval_1d(kc, p, grev, max_deriv=0)[0]  # (nf, nc)
    M_T = np.linalg.solve(Bf, Bc)  # (nf, nc), so Bc = Bf @ M_T -> B^c = M_T^T B^f
    M = M_T.T
    # Clean numerical roundoff (< 1e-13 -> 0) and enforce partition of unity
    M[np.abs(M) < 1e-13] = 0.0
    return sparse.csr_matrix(M)


def bspline_1d_support_cells(i: int, n_el: int, p: int) -> Tuple[int, int]:
    """Return cell index range [c0, c1) in 0..n_el covered by supp(B_i)."""
    # Open knot vector: knots[p + c] = a + c*h for c = 0..n_el
    # Basis i has support [knots[i], knots[i+p+1]]
    c0 = max(0, i - p)
    c1 = min(n_el, i + 1)
    return c0, c1


@dataclass
class DiversifiedLevel2D:
    level: int
    p: int
    nx: int
    ny: int
    nbx: int
    nby: int
    knots_x: np.ndarray
    knots_y: np.ndarray
    # List of (i_tensor, comp_vid_tuple)
    funcs: List[Tuple[int, Tuple[int, ...]]]
    # Map (i_tensor, vid) -> global diversified dof index
    tensor_vid_to_dof: Dict[Tuple[int, int], int]
    # For each diversified dof g: its vertex set (tuple) and host cells
    dof_verts: List[Tuple[int, ...]]
    dof_tensor: List[int]


def build_diversified_level_2d(gl: LevelGraph2D, p: int) -> DiversifiedLevel2D:
    x0, x1, y0, y1 = gl.bbox
    kx = open_uniform_knots(x0, x1, gl.nx, p)
    ky = open_uniform_knots(y0, y1, gl.ny, p)
    nbx = gl.nx + p
    nby = gl.ny + p

    funcs: List[Tuple[int, Tuple[int, ...]]] = []
    tensor_vid_to_dof: Dict[Tuple[int, int], int] = {}
    dof_verts: List[Tuple[int, ...]] = []
    dof_tensor: List[int] = []

    for iy in range(nby):
        cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, p)
        for ix in range(nbx):
            cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, p)
            i_tensor = ix + nbx * iy
            cells = [(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
            comps = gl.induced_components(cells)
            for comp in comps:
                g = len(funcs)
                comp_t = tuple(comp)
                funcs.append((i_tensor, comp_t))
                dof_verts.append(comp_t)
                dof_tensor.append(i_tensor)
                for vid in comp_t:
                    tensor_vid_to_dof[(i_tensor, vid)] = g

    return DiversifiedLevel2D(
        level=gl.level,
        p=p,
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


def build_diversified_two_scale_2d(
    poset: GraphPoset2D,
    dl_c: DiversifiedLevel2D,
    dl_f: DiversifiedLevel2D,
    level_c: int,
) -> sparse.csr_matrix:
    """Exact component-indexed two-scale matrix M_div (n_c, n_f) satisfying B^c = M_div @ B^f."""
    x0, x1, y0, y1 = poset.levels[level_c].bbox
    Mx = two_scale_matrix_1d(x0, x1, dl_c.nx, dl_c.p).toarray()
    My = two_scale_matrix_1d(y0, y1, dl_c.ny, dl_c.p).toarray()
    pi = poset.pi[level_c]
    gl_f = poset.levels[level_c + 1]

    # Group fine diversified dofs by their tensor index
    fine_by_tensor: List[List[int]] = [[] for _ in range(dl_f.nbx * dl_f.nby)]
    for gf, j_ten in enumerate(dl_f.dof_tensor):
        fine_by_tensor[j_ten].append(gf)

    rows, cols, vals = [], [], []
    # For each fine dof gf, pick one representative vertex vf, find parent vp = pi[vf],
    # and assign its weight to the unique coarse copy of tensor i containing vp.
    # Let's iterate over coarse dofs (or tensor pairs) cleanly:
    for iy_c in range(dl_c.nby):
        jy_nz = np.flatnonzero(np.abs(My[iy_c, :]) > 1e-13)
        for ix_c in range(dl_c.nbx):
            ix_nz = np.flatnonzero(np.abs(Mx[ix_c, :]) > 1e-13)
            i_ten = ix_c + dl_c.nbx * iy_c
            # Check if coarse tensor i_ten has any active components
            for jy in jy_nz:
                wy = float(My[iy_c, jy])
                for jx in ix_nz:
                    c_ij = float(Mx[ix_c, jx]) * wy
                    j_ten = int(jx) + dl_f.nbx * int(jy)
                    for gf in fine_by_tensor[j_ten]:
                        vf0 = dl_f.dof_verts[gf][0]
                        vp0 = pi[vf0]
                        gc = dl_c.tensor_vid_to_dof.get((i_ten, vp0))
                        if gc is not None:
                            rows.append(gc)
                            cols.append(gf)
                            vals.append(c_ij)

    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(dl_c.funcs), len(dl_f.funcs)))


@dataclass
class DTHBSpace2D:
    poset: GraphPoset2D
    p: int
    levels: List[DiversifiedLevel2D]
    two_scale_mats: List[sparse.csr_matrix]
    U_sets: List[set]  # U_sets[l] subset of level-l vids
    active: List[List[int]]  # active[l] = list of active diversified dof indices at level l
    active_levels: List[int]  # global active index -> level l
    active_local_dofs: List[int]  # global active index -> local dof g on level l
    extraction: sparse.csr_matrix  # shape (n_active, n_finest_div) expressing tau = extraction @ B^L
    n_dof: int

    def eval_on_vertex(
        self, vid_L: int, pts: np.ndarray, max_deriv: int = 1
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Evaluate all active D-THB functions that are nonzero on finest vertex vid_L.

        Returns (active_dof_indices, [val, dx, dy]) where each array has shape (len(pts), len(active_dof_indices)).
        """
        dl_L = self.levels[-1]
        v = self.poset.levels[-1].vertices[vid_L]
        ci, cj = v.cell_ij
        px = pts[:, 0]
        py = pts[:, 1]
        bx = bspline_eval_1d(dl_L.knots_x, self.p, px, max_deriv=max_deriv)
        by = bspline_eval_1d(dl_L.knots_y, self.p, py, max_deriv=max_deriv)

        # Local finest tensor functions nonzero on cell (ci, cj)
        local_g = []
        local_vals = []
        local_dx = []
        local_dy = []
        for ly in range(self.p + 1):
            iy = cj + ly
            for lx in range(self.p + 1):
                ix = ci + lx
                j_ten = ix + dl_L.nbx * iy
                gf = dl_L.tensor_vid_to_dof.get((j_ten, vid_L))
                if gf is not None:
                    local_g.append(gf)
                    local_vals.append(bx[0][:, ix] * by[0][:, iy])
                    if max_deriv >= 1:
                        local_dx.append(bx[1][:, ix] * by[0][:, iy])
                        local_dy.append(bx[0][:, ix] * by[1][:, iy])

        if not local_g:
            return np.zeros(0, dtype=int), [np.zeros((len(pts), 0))] * (1 + 2 * max_deriv)

        sub = self.extraction[:, local_g].tocoo()
        act_ids = np.unique(sub.row)
        if len(act_ids) == 0:
            return np.zeros(0, dtype=int), [np.zeros((len(pts), 0))] * (1 + 2 * max_deriv)

        row_map = {int(a): k for k, a in enumerate(act_ids)}
        M_loc = np.zeros((len(act_ids), len(local_g)), dtype=float)
        for r, c, val in zip(sub.row, sub.col, sub.data):
            M_loc[row_map[int(r)], int(c)] += val

        BV = np.column_stack(local_vals)  # (Q, n_loc_f)
        out = [BV @ M_loc.T]
        if max_deriv >= 1:
            BDX = np.column_stack(local_dx)
            BDY = np.column_stack(local_dy)
            out.append(BDX @ M_loc.T)
            out.append(BDY @ M_loc.T)
        return act_ids, out


def build_dthb_2d(poset: GraphPoset2D, p: int, U_sets: Sequence[Sequence[int]]) -> DTHBSpace2D:
    """Construct Split-then-Truncate D-THB space over (poset, U_sets).

    Enforces pi_l-nestedness: U^0 = V_0, U^{l+1} subset pi_l^{-1}(U^l).
    """
    L = len(poset.levels) - 1
    U = [set(u) for u in U_sets]
    assert U[0] == set(range(len(poset.levels[0].vertices))), "U^0 must equal V_0"
    for l in range(L):
        pi_l = poset.pi[l]
        for v in U[l + 1]:
            assert pi_l[v] in U[l], f"U^{l+1} violates pi-nestedness at vertex {v}"

    div_levels = [build_diversified_level_2d(gl, p) for gl in poset.levels]
    two_scale = [
        build_diversified_two_scale_2d(poset, div_levels[l], div_levels[l + 1], l)
        for l in range(L)
    ]

    # S^l = {g : V(C) subset U^l}
    S_masks = []
    for l in range(L + 1):
        ul = U[l]
        mask = np.array([all(v in ul for v in verts) for verts in div_levels[l].dof_verts], dtype=bool)
        S_masks.append(mask)

    # A^l = {g in S^l : pi_l^{-1}(V(C)) not subset U^{l+1}}
    active: List[List[int]] = []
    for l in range(L):
        ch_of = poset.children_of[l]
        ul1 = U[l + 1]
        act_l = []
        for g, verts in enumerate(div_levels[l].dof_verts):
            if not S_masks[l][g]:
                continue
            # Check if every child of every v in verts is in U^{l+1}
            fully_covered = all(all(cv in ul1 for cv in ch_of[v]) for v in verts)
            if not fully_covered:
                act_l.append(g)
        active.append(act_l)
    active.append(list(np.flatnonzero(S_masks[L])))

    # Truncation operators T_k (shape n_k x n_{k+1}) mapping level k to level k+1
    # trunc_G^{k+1} drops children in S^{k+1} (i.e., V(D) subset U^{k+1})
    trunc_mats = []
    for k in range(L):
        keep_mask = (~S_masks[k + 1]).astype(float)
        Tk = two_scale[k].multiply(keep_mask[None, :]).tocsr()
        trunc_mats.append(Tk)

    # Compute extraction rows to level L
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

    extraction = sparse.vstack(rows_blocks, format="csr") if rows_blocks else sparse.csr_matrix((0, len(div_levels[-1].funcs)))
    extraction.eliminate_zeros()

    return DTHBSpace2D(
        poset=poset,
        p=p,
        levels=div_levels,
        two_scale_mats=two_scale,
        U_sets=U,
        active=active,
        active_levels=active_levels,
        active_local_dofs=active_local_dofs,
        extraction=extraction,
        n_dof=extraction.shape[0],
    )


def build_tts_space_2d(
    poset: GraphPoset2D,
    p: int,
    bg_cell_sets: Sequence[Sequence[Tuple[int, int]]],
) -> Tuple[DTHBSpace2D, Dict[str, float]]:
    """Construct Truncate-then-Split (TTS) space over background cell regions bg_cell_sets.

    Performs classical background THB truncation on B first, then splits each truncated
    background spline tau_i^{l,bg} over connected components of its support in Omega.
    Returns (space_as_DTHBSpace2D, diagnostics_dict) so it can be evaluated directly on V_L.
    """
    L = len(poset.levels) - 1
    x0, x1, y0, y1 = poset.levels[0].bbox
    bg_cells = [set(c) for c in bg_cell_sets]

    # Build background tensor-product supports per level
    bg_nb = []
    bg_S = []
    bg_A = []
    bg_M = []
    for l in range(L + 1):
        gl = poset.levels[l]
        nbx, nby = gl.nx + p, gl.ny + p
        bg_nb.append((nbx, nby))
        S_l = np.zeros(nbx * nby, dtype=bool)
        for iy in range(nby):
            cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, p)
            for ix in range(nbx):
                cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, p)
                cells = [(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
                if all(c in bg_cells[l] for c in cells):
                    S_l[ix + nbx * iy] = True
        bg_S.append(S_l)

    for l in range(L):
        gl = poset.levels[l]
        nbx, nby = bg_nb[l]
        A_l = []
        for iy in range(nby):
            cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, p)
            for ix in range(nbx):
                cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, p)
                i_ten = ix + nbx * iy
                if not S_l_check(bg_S[l], i_ten):
                    continue
                child_cells = [(2 * cx + dx, 2 * cy + dy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)
                               for dy in (0, 1) for dx in (0, 1)]
                if not all(c in bg_cells[l + 1] for c in child_cells):
                    A_l.append(i_ten)
        bg_A.append(A_l)
    bg_A.append(list(np.flatnonzero(bg_S[L])))

    for l in range(L):
        gl = poset.levels[l]
        Mx = two_scale_matrix_1d(x0, x1, gl.nx, p)
        My = two_scale_matrix_1d(y0, y1, gl.ny, p)
        M_2d = sparse.kron(My, Mx, format="csr")
        bg_M.append(M_2d)

    # Background truncation to finest level L
    div_L = build_diversified_level_2d(poset.levels[-1], p)
    gl_L = poset.levels[-1]
    nbx_L, nby_L = bg_nb[-1]

    # Map fine tensor index -> list of fine diversified dofs
    fine_by_ten: List[List[int]] = [[] for _ in range(nbx_L * nby_L)]
    for gf, jt in enumerate(div_L.dof_tensor):
        fine_by_ten[jt].append(gf)

    rows_blocks = []
    active_levels = []
    active_local_dofs = []
    spurious_splits = 0

    for l in range(L + 1):
        act_l = bg_A[l]
        if not act_l:
            continue
        nl = bg_nb[l][0] * bg_nb[l][1]
        E_bg = sparse.eye(nl, format="csr")[act_l, :]
        for k in range(l, L):
            keep = (~bg_S[k + 1]).astype(float)
            Tk = bg_M[k].multiply(keep[None, :]).tocsr()
            E_bg = E_bg @ Tk
        E_bg = E_bg.tocsr()

        # For each active background spline tau_i^{l,bg}, determine connected components
        # of its active fine support in G_L!
        for r_idx in range(E_bg.shape[0]):
            row = E_bg.getrow(r_idx)
            nz_cols = row.indices
            nz_vals = row.data
            # Collect all fine vertices covered by nz_cols
            active_cells = set()
            coeff_by_ten = {int(c): float(v) for c, v in zip(nz_cols, nz_vals) if abs(v) > 1e-13}
            for jt in coeff_by_ten:
                jx, jy = jt % nbx_L, jt // nbx_L
                cx0, cx1 = bspline_1d_support_cells(jx, gl_L.nx, p)
                cy0, cy1 = bspline_1d_support_cells(jy, gl_L.ny, p)
                for cy in range(cy0, cy1):
                    for cx in range(cx0, cx1):
                        active_cells.add((cx, cy))
            comps = gl_L.induced_components(active_cells)
            # Check how many components of the UNTRUNCATED background spline in Omega existed
            i_ten = act_l[r_idx]
            gl_l = poset.levels[l]
            ix, iy = i_ten % bg_nb[l][0], i_ten // bg_nb[l][0]
            cx0, cx1 = bspline_1d_support_cells(ix, gl_l.nx, p)
            cy0, cy1 = bspline_1d_support_cells(iy, gl_l.ny, p)
            orig_comps = gl_l.induced_components([(cx, cy) for cy in range(cy0, cy1) for cx in range(cx0, cx1)])
            if len(comps) > len(orig_comps):
                spurious_splits += len(comps) - len(orig_comps)

            for comp in comps:
                comp_set = set(comp)
                r_cols, r_vals = [], []
                for jt, coeff in coeff_by_ten.items():
                    for gf in fine_by_ten[jt]:
                        if div_L.dof_verts[gf][0] in comp_set:
                            r_cols.append(gf)
                            r_vals.append(coeff)
                if r_cols:
                    rows_blocks.append(sparse.csr_matrix((r_vals, ([0] * len(r_cols), r_cols)), shape=(1, len(div_L.funcs))))
                    active_levels.append(l)
                    active_local_dofs.append(int(i_ten))

    extraction = sparse.vstack(rows_blocks, format="csr") if rows_blocks else sparse.csr_matrix((0, len(div_L.funcs)))
    # Measure PoU error on all finest vertices
    dummy_space = DTHBSpace2D(
        poset=poset,
        p=p,
        levels=[div_L],
        two_scale_mats=[],
        U_sets=[],
        active=[],
        active_levels=active_levels,
        active_local_dofs=active_local_dofs,
        extraction=extraction,
        n_dof=extraction.shape[0],
    )
    # Build dummy levels list aligned with levels[-1]
    dummy_space.levels = [div_L] * (L + 1)

    max_pou_err = 0.0
    min_pou_sum = 1e9
    for v in poset.levels[-1].vertices:
        ids, outs = dummy_space.eval_on_vertex(v.vid, v.quad_pts[:4], max_deriv=0)
        s = outs[0].sum(axis=1)
        max_pou_err = max(max_pou_err, float(np.max(np.abs(1.0 - s))))
        min_pou_sum = min(min_pou_sum, float(np.min(s)))

    return dummy_space, {
        "n_dof": int(dummy_space.n_dof),
        "spurious_splits": int(spurious_splits),
        "max_pou_err": float(max_pou_err),
        "min_pou_sum": float(min_pou_sum),
    }


def S_l_check(S_l: np.ndarray, idx: int) -> bool:
    return bool(S_l[idx])


# ---------- 3D D-THB Space (for Experiment E7) ----------

@dataclass
class DiversifiedLevel3D:
    level: int
    p: int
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


def build_diversified_level_3d(gl: LevelGraph3D, p: int) -> DiversifiedLevel3D:
    x0, x1, y0, y1, z0, z1 = gl.bbox
    kx = open_uniform_knots(x0, x1, gl.nx, p)
    ky = open_uniform_knots(y0, y1, gl.ny, p)
    kz = open_uniform_knots(z0, z1, gl.nz, p)
    nbx, nby, nbz = gl.nx + p, gl.ny + p, gl.nz + p

    funcs, dof_verts, dof_tensor = [], [], []
    tensor_vid_to_dof: Dict[Tuple[int, int], int] = {}
    for iz in range(nbz):
        cz0, cz1 = bspline_1d_support_cells(iz, gl.nz, p)
        for iy in range(nby):
            cy0, cy1 = bspline_1d_support_cells(iy, gl.ny, p)
            for ix in range(nbx):
                cx0, cx1 = bspline_1d_support_cells(ix, gl.nx, p)
                i_ten = ix + nbx * (iy + nby * iz)
                cells = [(cx, cy, cz) for cz in range(cz0, cz1) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]
                for comp in gl.induced_components(cells):
                    g = len(funcs)
                    ct = tuple(comp)
                    funcs.append((i_ten, ct))
                    dof_verts.append(ct)
                    dof_tensor.append(i_ten)
                    for vid in ct:
                        tensor_vid_to_dof[(i_ten, vid)] = g
    return DiversifiedLevel3D(gl.level, p, gl.nx, gl.ny, gl.nz, nbx, nby, nbz, kx, ky, kz, funcs, tensor_vid_to_dof, dof_verts, dof_tensor)


@dataclass
class DTHBSpace3D:
    poset: GraphPoset3D
    p: int
    levels: List[DiversifiedLevel3D]
    U_sets: List[set]
    active: List[List[int]]
    active_levels: np.ndarray
    extraction: sparse.csr_matrix
    n_dof: int

    def eval_on_vertex(self, vid_L: int, pts: np.ndarray, max_deriv: int = 1) -> Tuple[np.ndarray, List[np.ndarray]]:
        dl_L = self.levels[-1]
        v = self.poset.levels[-1].vertices[vid_L]
        ci, cj, ck = v.cell_ijk
        bx = bspline_eval_1d(dl_L.knots_x, self.p, pts[:, 0], max_deriv=max_deriv)
        by = bspline_eval_1d(dl_L.knots_y, self.p, pts[:, 1], max_deriv=max_deriv)
        bz = bspline_eval_1d(dl_L.knots_z, self.p, pts[:, 2], max_deriv=max_deriv)

        local_g, l_val, l_dx, l_dy, l_dz = [], [], [], [], []
        for lz in range(self.p + 1):
            iz = ck + lz
            for ly in range(self.p + 1):
                iy = cj + ly
                for lx in range(self.p + 1):
                    ix = ci + lx
                    jt = ix + dl_L.nbx * (iy + dl_L.nby * iz)
                    gf = dl_L.tensor_vid_to_dof.get((jt, vid_L))
                    if gf is not None:
                        local_g.append(gf)
                        l_val.append(bx[0][:, ix] * by[0][:, iy] * bz[0][:, iz])
                        if max_deriv >= 1:
                            l_dx.append(bx[1][:, ix] * by[0][:, iy] * bz[0][:, iz])
                            l_dy.append(bx[0][:, ix] * by[1][:, iy] * bz[0][:, iz])
                            l_dz.append(bx[0][:, ix] * by[0][:, iy] * bz[1][:, iz])
        if not local_g:
            return np.zeros(0, dtype=int), [np.zeros((len(pts), 0))] * (1 + 3 * max_deriv)
        sub = self.extraction[:, local_g].tocoo()
        act_ids = np.unique(sub.row)
        row_map = {int(a): k for k, a in enumerate(act_ids)}
        M_loc = np.zeros((len(act_ids), len(local_g)), dtype=float)
        for r, c, val in zip(sub.row, sub.col, sub.data):
            M_loc[row_map[int(r)], int(c)] += val
        out = [np.column_stack(l_val) @ M_loc.T]
        if max_deriv >= 1:
            out.append(np.column_stack(l_dx) @ M_loc.T)
            out.append(np.column_stack(l_dy) @ M_loc.T)
            out.append(np.column_stack(l_dz) @ M_loc.T)
        return act_ids, out


def build_dthb_3d(poset: GraphPoset3D, p: int, U_sets: Sequence[Sequence[int]]) -> DTHBSpace3D:
    L = len(poset.levels) - 1
    U = [set(u) for u in U_sets]
    for l in range(L):
        for v in U[l + 1]:
            assert poset.pi[l][v] in U[l]
    div_levels = [build_diversified_level_3d(gl, p) for gl in poset.levels]

    two_scale = []
    for l in range(L):
        gl = poset.levels[l]
        x0, x1, y0, y1, z0, z1 = gl.bbox
        Mx = two_scale_matrix_1d(x0, x1, gl.nx, p).toarray()
        My = two_scale_matrix_1d(y0, y1, gl.ny, p).toarray()
        Mz = two_scale_matrix_1d(z0, z1, gl.nz, p).toarray()
        dc, df = div_levels[l], div_levels[l + 1]
        pi = poset.pi[l]
        fine_by_ten: List[List[int]] = [[] for _ in range(df.nbx * df.nby * df.nbz)]
        for gf, jt in enumerate(df.dof_tensor):
            fine_by_ten[jt].append(gf)
        rows, cols, vals = [], [], []
        for izc in range(dc.nbz):
            jzs = np.flatnonzero(np.abs(Mz[izc, :]) > 1e-13)
            for iyc in range(dc.nby):
                jys = np.flatnonzero(np.abs(My[iyc, :]) > 1e-13)
                for ixc in range(dc.nbx):
                    jxs = np.flatnonzero(np.abs(Mx[ixc, :]) > 1e-13)
                    it = ixc + dc.nbx * (iyc + dc.nby * izc)
                    for jz in jzs:
                        wz = float(Mz[izc, jz])
                        for jy in jys:
                            wyz = float(My[iyc, jy]) * wz
                            for jx in jxs:
                                w = float(Mx[ixc, jx]) * wyz
                                jt = int(jx) + df.nbx * (int(jy) + df.nby * int(jz))
                                for gf in fine_by_ten[jt]:
                                    vp = pi[df.dof_verts[gf][0]]
                                    gc = dc.tensor_vid_to_dof.get((it, vp))
                                    if gc is not None:
                                        rows.append(gc)
                                        cols.append(gf)
                                        vals.append(w)
        two_scale.append(sparse.csr_matrix((vals, (rows, cols)), shape=(len(dc.funcs), len(df.funcs))))

    S_masks = [np.array([all(v in U[l] for v in verts) for verts in div_levels[l].dof_verts], dtype=bool) for l in range(L + 1)]
    active = []
    for l in range(L):
        ch_of = poset.children_of[l]
        ul1 = U[l + 1]
        active.append([
            g for g, verts in enumerate(div_levels[l].dof_verts)
            if S_masks[l][g] and not all(all(cv in ul1 for cv in ch_of[v]) for v in verts)
        ])
    active.append(list(np.flatnonzero(S_masks[L])))

    trunc_mats = [two_scale[k].multiply((~S_masks[k + 1]).astype(float)[None, :]).tocsr() for k in range(L)]
    blocks = []
    for l in range(L + 1):
        if not active[l]:
            continue
        E_l = sparse.eye(len(div_levels[l].funcs), format="csr")[active[l], :]
        for k in range(l, L):
            E_l = E_l @ trunc_mats[k]
        blocks.append(E_l)
    ext = sparse.vstack(blocks, format="csr")
    ext.eliminate_zeros()
    act_lvls = np.array([l for l in range(L + 1) for _ in active[l]], dtype=int)
    return DTHBSpace3D(
        poset=poset,
        p=p,
        levels=div_levels,
        U_sets=U,
        active=active,
        active_levels=act_lvls,
        extraction=ext,
        n_dof=ext.shape[0],
    )
