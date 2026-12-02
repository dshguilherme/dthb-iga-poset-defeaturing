"""Nitsche solvers, E_l-restricted ghost penalty, G_l-restricted AgFEM, and CMR extension."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .dthb import DTHBSpace2D, DTHBSpace3D, bspline_eval_1d
from .exact_graph import _gauss_1d


def lame_2d(E: float = 1.0, nu: float = 0.3, plane_strain: bool = True) -> np.ndarray:
    if plane_strain:
        fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return fac * np.array([
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ])
    fac = E / (1.0 - nu * nu)
    return fac * np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - nu)],
    ])


def lame_3d(E: float = 1.0, nu: float = 0.3) -> np.ndarray:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6), dtype=float)
    D[:3, :3] = lam
    D[0, 0] = D[1, 1] = D[2, 2] = lam + 2.0 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def _eval_space_2d_face_derivs(
    space: DTHBSpace2D,
    vid_L: int,
    pts: np.ndarray,
    max_deriv: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact branch-polynomial continuation P_{vid_L} and axial derivatives up to order 3."""
    dl_L = space.levels[-1]
    v = space.poset.levels[-1].vertices[vid_L]
    ci, cj = v.cell_ij
    md = min(max_deriv, 3)
    bx = bspline_eval_1d(dl_L.knots_x, space.p, pts[:, 0], max_deriv=md, span_idx=ci)
    by = bspline_eval_1d(dl_L.knots_y, space.p, pts[:, 1], max_deriv=md, span_idx=cj)

    local_g = []
    lv, ldx, ldy, ldxx, ldyy, ldxxx, ldyyy = [], [], [], [], [], [], []
    z = np.zeros(len(pts), dtype=float)
    for ly in range(space.p + 1):
        iy = cj + ly
        for lx in range(space.p + 1):
            ix = ci + lx
            jt = ix + dl_L.nbx * iy
            gf = dl_L.tensor_vid_to_dof.get((jt, vid_L))
            if gf is not None:
                local_g.append(gf)
                lv.append(bx[0][:, ix] * by[0][:, iy])
                ldx.append((bx[1][:, ix] * by[0][:, iy]) if md >= 1 else z)
                ldy.append((bx[0][:, ix] * by[1][:, iy]) if md >= 1 else z)
                ldxx.append((bx[2][:, ix] * by[0][:, iy]) if md >= 2 else z)
                ldyy.append((bx[0][:, ix] * by[2][:, iy]) if md >= 2 else z)
                ldxxx.append((bx[3][:, ix] * by[0][:, iy]) if md >= 3 else z)
                ldyyy.append((bx[0][:, ix] * by[3][:, iy]) if md >= 3 else z)

    sub = space.extraction[:, local_g].tocoo()
    act_ids = np.unique(sub.row)
    row_map = {int(a): k for k, a in enumerate(act_ids)}
    M = np.zeros((len(act_ids), len(local_g)), dtype=float)
    for r, c, val in zip(sub.row, sub.col, sub.data):
        M[row_map[int(r)], int(c)] += val
    return (
        act_ids,
        np.column_stack(lv) @ M.T,
        np.column_stack(ldx) @ M.T,
        np.column_stack(ldy) @ M.T,
        np.column_stack(ldxx) @ M.T,
        np.column_stack(ldyy) @ M.T,
        np.column_stack(ldxxx) @ M.T,
        np.column_stack(ldyyy) @ M.T,
    )


def _vertex_local_h_2d(space: DTHBSpace2D, act_ids: np.ndarray) -> float:
    """Compute local active mesh size h_v from the finest active D-THB level on the vertex."""
    gl0 = space.poset.levels[0]
    h0 = min(gl0.hx, gl0.hy)
    if len(act_ids) == 0:
        return min(space.poset.levels[-1].hx, space.poset.levels[-1].hy)
    l_act = max(int(space.active_levels[int(g)]) for g in act_ids)
    return h0 * (0.5 ** l_act)


@dataclass
class BoundarySegment2D:
    vid_L: int
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    normal: Tuple[float, float]  # outward normal (nx, ny)
    g_fn: Callable[[np.ndarray], np.ndarray]  # (Q, d)


def _assemble_nitsche_2d_scalar(
    space: DTHBSpace2D,
    dirichlet_segs: Sequence[BoundarySegment2D],
    gamma_n: float = 20.0,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    gl = space.poset.levels[-1]
    h_cell = min(gl.hx, gl.hy)
    gp, gw = _gauss_1d(space.p + 2)
    rows, cols, vals = [], [], []
    rhs = np.zeros(space.n_dof, dtype=float)

    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        ids, [N, Nx, Ny] = space.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        if len(ids) == 0:
            continue
        dN = nx * Nx + ny * Ny
        h_v = _vertex_local_h_2d(space, ids)
        pen = gamma_n * (space.p + 1) ** 2 / h_v
        Aloc = - (N.T * wts) @ dN - (dN.T * wts) @ N + pen * (N.T * wts) @ N
        gval = seg.g_fn(pts).reshape(-1)
        floc = - (dN.T * wts) @ gval + pen * (N.T * wts) @ gval

        for a_i, ga in enumerate(ids):
            rhs[ga] += floc[a_i]
            for b_i, gb in enumerate(ids):
                rows.append(ga)
                cols.append(gb)
                vals.append(Aloc[a_i, b_i])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(space.n_dof, space.n_dof)), rhs


def assemble_poisson_2d(
    space: DTHBSpace2D,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    gamma_n: float = 20.0,
    alpha_fict: float = 0.0,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    gl = space.poset.levels[-1]
    rows, cols, vals = [], [], []
    rhs = np.zeros(space.n_dof, dtype=float)

    for v in gl.vertices:
        ids, [N, Nx, Ny] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        if len(ids) == 0:
            continue
        w = v.quad_wts
        Kloc = (Nx.T * w) @ Nx + (Ny.T * w) @ Ny
        fval = rhs_fn(v.quad_pts).reshape(-1)
        floc = N.T @ (w * fval)
        for a_i, ga in enumerate(ids):
            rhs[ga] += floc[a_i]
            for b_i, gb in enumerate(ids):
                rows.append(ga)
                cols.append(gb)
                vals.append(Kloc[a_i, b_i])

    K = sparse.csr_matrix((vals, (rows, cols)), shape=(space.n_dof, space.n_dof))
    Kn, rn = _assemble_nitsche_2d_scalar(space, dirichlet_segs, gamma_n=gamma_n)
    return (K + Kn).tocsr(), rhs + rn


def assemble_elasticity_2d(
    space: DTHBSpace2D,
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    E: float = 1.0,
    nu: float = 0.3,
    plane_strain: bool = True,
    gamma_n: float = 20.0,
    neumann_segs: Sequence[BoundarySegment2D] = (),
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    D = lame_2d(E, nu, plane_strain=plane_strain)
    gl = space.poset.levels[-1]
    h_cell = min(gl.hx, gl.hy)
    ndof = 2 * space.n_dof
    rows, cols, vals = [], [], []
    rhs = np.zeros(ndof, dtype=float)

    for v in gl.vertices:
        ids, [N, Nx, Ny] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        if len(ids) == 0:
            continue
        Q, m = N.shape
        B = np.zeros((Q, 3, 2 * m), dtype=float)
        B[:, 0, 0::2] = Nx
        B[:, 1, 1::2] = Ny
        B[:, 2, 0::2] = Ny
        B[:, 2, 1::2] = Nx
        DB = np.einsum("ij,qjm->qim", D, B)
        Kloc = np.einsum("q,qia,qib->ab", v.quad_wts, B, DB)
        bf = body_fn(v.quad_pts)  # (Q, 2)
        floc = np.zeros(2 * m, dtype=float)
        floc[0::2] = N.T @ (v.quad_wts * bf[:, 0])
        floc[1::2] = N.T @ (v.quad_wts * bf[:, 1])

        gdofs = np.empty(2 * m, dtype=int)
        gdofs[0::2] = 2 * ids
        gdofs[1::2] = 2 * ids + 1
        rhs[gdofs] += floc
        I_idx, J_idx = np.meshgrid(gdofs, gdofs, indexing="ij")
        rows.append(I_idx.ravel())
        cols.append(J_idx.ravel())
        vals.append(Kloc.ravel())

    gp, gw = _gauss_1d(space.p + 2)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        ids, [N, Nx, Ny] = space.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        if len(ids) == 0:
            continue
        Q, m = N.shape
        B = np.zeros((Q, 3, 2 * m), dtype=float)
        B[:, 0, 0::2] = Nx
        B[:, 1, 1::2] = Ny
        B[:, 2, 0::2] = Ny
        B[:, 2, 1::2] = Nx
        Nmat = np.zeros((Q, 2, 2 * m), dtype=float)
        Nmat[:, 0, 0::2] = N
        Nmat[:, 1, 1::2] = N
        # Traction operator T = n_voigt @ D @ B
        N_voigt = np.array([[nx, 0.0, ny], [0.0, ny, nx]])
        Tmat = np.einsum("ki,ij,qjm->qkm", N_voigt, D, B)

        h_v = _vertex_local_h_2d(space, ids)
        pen = gamma_n * E * (space.p + 1) ** 2 / h_v
        Aloc = (
            - np.einsum("q,qka,qkb->ab", wts, Nmat, Tmat)
            - np.einsum("q,qka,qkb->ab", wts, Tmat, Nmat)
            + pen * np.einsum("q,qka,qkb->ab", wts, Nmat, Nmat)
        )
        gval = seg.g_fn(pts)  # (Q, 2)
        floc = -np.einsum("q,qka,qk->a", wts, Tmat, gval) + pen * np.einsum("q,qka,qk->a", wts, Nmat, gval)
        gdofs = np.empty(2 * m, dtype=int)
        gdofs[0::2] = 2 * ids
        gdofs[1::2] = 2 * ids + 1
        rhs[gdofs] += floc
        I_idx, J_idx = np.meshgrid(gdofs, gdofs, indexing="ij")
        rows.append(I_idx.ravel())
        cols.append(J_idx.ravel())
        vals.append(Aloc.ravel())

    for seg in neumann_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 1e-14:
            continue
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        ids, [N, _, _] = space.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        if len(ids) == 0:
            continue
        tval = seg.g_fn(pts)
        rhs[2 * ids] += N.T @ (wts * tval[:, 0])
        rhs[2 * ids + 1] += N.T @ (wts * tval[:, 1])

    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    return A, rhs


def assemble_ghost_penalty_2d(
    space: DTHBSpace2D,
    gamma_g: float = 0.05,
    n_comp: int = 1,
    E_scale: float = 1.0,
    cut_only: bool = True,
    full_face: bool = True,
) -> sparse.csr_matrix:
    """E_l-restricted face ghost penalty over full grid faces F using branch-polynomial extensions."""
    gl = space.poset.levels[-1]
    gp, gw = _gauss_1d(max(3, space.p + 2))
    h_face = min(gl.hx, gl.hy)
    max_d = min(space.p, 3)
    ndof = n_comp * space.n_dof
    rows, cols, vals = [], [], []

    for edge in gl.edges:
        u, v = edge.u, edge.v
        if cut_only and gl.vertices[u].is_uncut and gl.vertices[v].is_uncut:
            continue
        if full_face:
            cu = gl.vertices[u].cell_ij
            if edge.axis == 0:
                a0 = gl.bbox[2] + cu[1] * gl.hy
                face_spans = [(a0, a0 + gl.hy)]
            else:
                a0 = gl.bbox[0] + cu[0] * gl.hx
                face_spans = [(a0, a0 + gl.hx)]
        else:
            face_spans = list(edge.intervals)

        for a, b in face_spans:
            L = b - a
            if L < 1e-13:
                continue
            t = a + gp * L
            w = gw * L
            if edge.axis == 0:
                pts = np.column_stack([np.full_like(t, edge.coord), t])
            else:
                pts = np.column_stack([t, np.full_like(t, edge.coord)])

            iu, _, ux, uy, uxx, uyy, uxxx, uyyy = _eval_space_2d_face_derivs(space, u, pts, max_deriv=max_d)
            iv, _, vx, vy, vxx, vyy, vxxx, vyyy = _eval_space_2d_face_derivs(space, v, pts, max_deriv=max_d)
            h_face = min(_vertex_local_h_2d(space, iu), _vertex_local_h_2d(space, iv))

            all_ids = np.unique(np.concatenate([iu, iv]))
            id_map = {int(g): k for k, g in enumerate(all_ids)}
            m = len(all_ids)

            def lift(ids_loc: np.ndarray, arr: np.ndarray) -> np.ndarray:
                out = np.zeros((len(pts), m), dtype=float)
                for k, g in enumerate(ids_loc):
                    out[:, id_map[int(g)]] += arr[:, k]
                return out

            du_list = [ux if edge.axis == 0 else uy]
            dv_list = [vx if edge.axis == 0 else vy]
            if max_d >= 2:
                du_list.append(uxx if edge.axis == 0 else uyy)
                dv_list.append(vxx if edge.axis == 0 else vyy)
            if max_d >= 3:
                du_list.append(uxxx if edge.axis == 0 else uyyy)
                dv_list.append(vxxx if edge.axis == 0 else vyyy)

            Gloc = np.zeros((m, m), dtype=float)
            for j_idx, (du_j, dv_j) in enumerate(zip(du_list, dv_list), start=1):
                jump_j = lift(iu, du_j) - lift(iv, dv_j)
                Gloc += gamma_g * E_scale * (h_face ** (2 * j_idx - 1)) * ((jump_j.T * w) @ jump_j)

            if n_comp == 1:
                I_idx, J_idx = np.meshgrid(all_ids, all_ids, indexing="ij")
                rows.append(I_idx.ravel())
                cols.append(J_idx.ravel())
                vals.append(Gloc.ravel())
            else:
                for c in range(n_comp):
                    gd = n_comp * all_ids + c
                    I_idx, J_idx = np.meshgrid(gd, gd, indexing="ij")
                    rows.append(I_idx.ravel())
                    cols.append(J_idx.ravel())
                    vals.append(Gloc.ravel())

    if not rows:
        return sparse.csr_matrix((ndof, ndof))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))


def _compute_dthb_monomial_coeffs_2d(space: DTHBSpace2D) -> Tuple[np.ndarray, int]:
    """Compute exact Q_p monomial coefficients P_mat (n_dof, (p+1)^2) independent of cut-cell conditioning."""
    dl_L = space.levels[-1]
    p = space.p
    mon_exps = [(a, b) for b in range(p + 1) for a in range(p + 1)]
    gx = np.array([np.mean(dl_L.knots_x[j + 1 : j + p + 1]) for j in range(dl_L.nbx)])
    gy = np.array([np.mean(dl_L.knots_y[j + 1 : j + p + 1]) for j in range(dl_L.nby)])
    Bx = bspline_eval_1d(dl_L.knots_x, p, gx, max_deriv=0)[0]
    By = bspline_eval_1d(dl_L.knots_y, p, gy, max_deriv=0)[0]
    cx = [np.linalg.solve(Bx, gx ** a) for a in range(p + 1)]
    cy = [np.linalg.solve(By, gy ** b) for b in range(p + 1)]

    n_fine = space.extraction.shape[1]
    C_fine = np.zeros((n_fine, len(mon_exps)), dtype=float)
    for gf, jt in enumerate(dl_L.dof_tensor):
        ix = jt % dl_L.nbx
        iy = jt // dl_L.nbx
        for m_idx, (a, b) in enumerate(mon_exps):
            C_fine[gf, m_idx] = cx[a][ix] * cy[b][iy]

    # Since tau(x) = E B_fine(x) and tau is LI, E^T P_mat = C_fine uniquely determines P_mat with O(1) cond.
    E = space.extraction
    P_mat = spsolve((E @ E.T).tocsc(), E @ C_fine)
    if P_mat.ndim == 1:
        P_mat = P_mat.reshape(-1, 1)
    return np.asarray(P_mat, dtype=float), len(mon_exps)


def build_agfem_extension_2d(
    space: DTHBSpace2D,
    eta0: float = 0.25,
    k_max: int = 8,
) -> Tuple[Optional[sparse.csr_matrix], Dict[str, object]]:
    """Construct G_L-restricted AgFEM discrete extension matrix C_ext (n_total, n_master).

    Checks explicit (eta0, k_max)-root reachability inside G_L.
    Returns (None, info) with root_reachable=False if any vertex cannot reach a root.
    """
    gl = space.poset.levels[-1]
    cell_area = gl.hx * gl.hy
    roots = {v.vid for v in gl.vertices if v.area >= eta0 * cell_area - 1e-13}
    if not roots:
        return None, {"root_reachable": False, "n_roots": 0, "max_dist": -1, "reason": "zero root cells"}

    # Multi-source BFS on G_L to verify (eta0, k_max)-root reachability
    dist = {r: 0 for r in roots}
    root_of = {r: r for r in roots}
    q = deque(sorted(roots))
    while q:
        cur = q.popleft()
        if dist[cur] >= k_max:
            continue
        for nbr, _ in gl.adj[cur]:
            if nbr not in dist:
                dist[nbr] = dist[cur] + 1
                root_of[nbr] = root_of[cur]
                q.append(nbr)

    if len(dist) < len(gl.vertices):
        return None, {
            "root_reachable": False,
            "n_roots": len(roots),
            "reached": len(dist),
            "total": len(gl.vertices),
            "reason": "disconnected or > k_max from roots",
        }

    # Classify active D-THB DOFs: master if their support intersects at least one root vertex
    is_master = np.zeros(space.n_dof, dtype=bool)
    for r in roots:
        ids, _ = space.eval_on_vertex(r, gl.vertices[r].quad_pts[:1], max_deriv=0)
        is_master[ids] = True

    master_ids = np.flatnonzero(is_master)
    slave_ids = np.flatnonzero(~is_master)
    m_map = {int(g): k for k, g in enumerate(master_ids)}

    if len(slave_ids) == 0:
        return sparse.eye(space.n_dof, format="csr"), {
            "root_reachable": True,
            "n_roots": len(roots),
            "n_master": int(len(master_ids)),
            "n_slave": 0,
            "max_dist": max(dist.values()),
        }

    P_mat, _ = _compute_dthb_monomial_coeffs_2d(space)

    # Map each vertex -> active master dofs on it, and each dof -> vertices it touches
    vert_masters: Dict[int, np.ndarray] = {}
    for r in roots:
        ids, _ = space.eval_on_vertex(r, gl.vertices[r].quad_pts[:1], max_deriv=0)
        vert_masters[r] = np.array([g for g in ids if is_master[g]], dtype=int)

    dof_to_verts: List[List[int]] = [[] for _ in range(space.n_dof)]
    for v in gl.vertices:
        ids, _ = space.eval_on_vertex(v.vid, v.quad_pts[:1], max_deriv=0)
        for g in ids:
            dof_to_verts[int(g)].append(v.vid)

    rows, cols, vals = [], [], []
    for k, g in enumerate(master_ids):
        rows.append(int(g))
        cols.append(k)
        vals.append(1.0)

    for s in slave_ids:
        # Closest root vertex in G_L to any vertex touched by slave s
        best_r = min((root_of[v] for v in dof_to_verts[int(s)]), key=lambda r: dist[r])
        M_r = vert_masters[best_r]
        # Solve P_mat[M_r, :].T @ w = P_mat[s, :].T (min-norm solution for exact polynomial reproduction)
        A_loc = P_mat[M_r, :].T  # (n_mon, len(M_r))
        b_loc = P_mat[int(s), :]  # (n_mon,)
        w_loc, *_ = np.linalg.lstsq(A_loc, b_loc, rcond=None)
        for gm, wval in zip(M_r, w_loc):
            if abs(wval) > 1e-13:
                rows.append(int(s))
                cols.append(m_map[int(gm)])
                vals.append(float(wval))

    C_ext = sparse.csr_matrix((vals, (rows, cols)), shape=(space.n_dof, len(master_ids)))
    return C_ext, {
        "root_reachable": True,
        "n_roots": int(len(roots)),
        "n_master": int(len(master_ids)),
        "n_slave": int(len(slave_ids)),
        "max_dist": int(max(dist.values())),
    }


def build_cmr_extension_2d(
    space: DTHBSpace2D,
    eta_thresh: float = 0.15,
) -> Tuple[sparse.csr_matrix, Dict[str, int]]:
    """Chu-Martin-Reif (2022) local extension stabilization for thin walls with no uncut cells.

    Selects stable D-THB splines (support area >= eta_thresh * h^2) and extends unstable
    sliver splines from neighboring stable splines along G_L while preserving Q_p locally.
    """
    gl = space.poset.levels[-1]
    cell_area = gl.hx * gl.hy
    # Compute support physical area of each D-THB dof
    dof_area = np.zeros(space.n_dof, dtype=float)
    dof_verts: List[List[int]] = [[] for _ in range(space.n_dof)]
    for v in gl.vertices:
        ids, _ = space.eval_on_vertex(v.vid, v.quad_pts[:1], max_deriv=0)
        for g in ids:
            dof_area[int(g)] += v.area
            dof_verts[int(g)].append(v.vid)

    # Mark stable vs unstable splines
    stable = dof_area >= eta_thresh * cell_area
    if not np.any(stable):
        stable[np.argmax(dof_area)] = True

    master_ids = np.flatnonzero(stable)
    slave_ids = np.flatnonzero(~stable)
    m_map = {int(g): k for k, g in enumerate(master_ids)}

    if len(slave_ids) == 0:
        return sparse.eye(space.n_dof, format="csr"), {"n_master": int(len(master_ids)), "n_slave": 0}

    # Global polynomial coordinates P_mat (exact in D-THB, independent of cut-cell conditioning)
    P_mat, n_mon = _compute_dthb_monomial_coeffs_2d(space)

    rows, cols, vals = [], [], []
    for k, g in enumerate(master_ids):
        rows.append(int(g))
        cols.append(k)
        vals.append(1.0)

    for s in slave_ids:
        # Gather neighboring stable splines within <=2 graph hops in G_L
        seed = set(dof_verts[int(s)])
        ring = set(seed)
        for _ in range(2):
            ring |= {nbr for v in list(ring) for nbr, _ in gl.adj[v]}
        cand_masters = sorted({
            int(gm) for v in ring for gm in space.eval_on_vertex(v, gl.vertices[v].quad_pts[:1], max_deriv=0)[0]
            if stable[int(gm)]
        })
        if len(cand_masters) < n_mon:
            cand_masters = list(master_ids)
        A_loc = P_mat[cand_masters, :].T
        b_loc = P_mat[int(s), :]
        w_loc, *_ = np.linalg.lstsq(A_loc, b_loc, rcond=None)
        for gm, wval in zip(cand_masters, w_loc):
            if abs(wval) > 1e-13:
                rows.append(int(s))
                cols.append(m_map[int(gm)])
                vals.append(float(wval))

    return sparse.csr_matrix((vals, (rows, cols)), shape=(space.n_dof, len(master_ids))), {
        "n_master": int(len(master_ids)),
        "n_slave": int(len(slave_ids)),
    }


def apply_vector_extension(C_scalar: sparse.csr_matrix, n_comp: int = 2) -> sparse.csr_matrix:
    if n_comp == 1:
        return C_scalar
    return sparse.kron(C_scalar, sparse.eye(n_comp, format="csr"), format="csr")


def solve_linear_system(A: sparse.csr_matrix, rhs: np.ndarray) -> Tuple[np.ndarray, float]:
    u = spsolve(A, rhs)
    # Condition number estimate via dense eigvalsh on small/medium matrices
    Ad = A.toarray()
    Ad = 0.5 * (Ad + Ad.T)
    evals = np.linalg.eigvalsh(Ad)
    abs_ev = np.abs(evals)
    cond = float(np.max(abs_ev) / max(1e-18, np.min(abs_ev)))
    return u, cond


def eval_field_errors_2d(
    space: DTHBSpace2D,
    u_vec: np.ndarray,
    exact_u: Callable[[np.ndarray], np.ndarray],
    exact_grad: Callable[[np.ndarray], np.ndarray],
    n_comp: int = 1,
    vertex_filter: Optional[Callable[[int], bool]] = None,
) -> Tuple[float, float]:
    l2_num = l2_den = h1_num = h1_den = 0.0
    for v in space.poset.levels[-1].vertices:
        if vertex_filter is not None and not vertex_filter(v.vid):
            continue
        ids, [N, Nx, Ny] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        w = v.quad_wts
        ue = exact_u(v.quad_pts)
        ge = exact_grad(v.quad_pts)
        if n_comp == 1:
            uh = N @ u_vec[ids]
            gxh = Nx @ u_vec[ids]
            gyh = Ny @ u_vec[ids]
            ue1 = ue.reshape(-1)
            l2_num += float(np.sum(w * (uh - ue1) ** 2))
            l2_den += float(np.sum(w * ue1 ** 2))
            h1_num += float(np.sum(w * ((gxh - ge[:, 0]) ** 2 + (gyh - ge[:, 1]) ** 2)))
            h1_den += float(np.sum(w * (ge[:, 0] ** 2 + ge[:, 1] ** 2)))
        else:
            ux = N @ u_vec[2 * ids]
            uy = N @ u_vec[2 * ids + 1]
            duxdx = Nx @ u_vec[2 * ids]
            duxdy = Ny @ u_vec[2 * ids]
            duydx = Nx @ u_vec[2 * ids + 1]
            duydy = Ny @ u_vec[2 * ids + 1]
            l2_num += float(np.sum(w * ((ux - ue[:, 0]) ** 2 + (uy - ue[:, 1]) ** 2)))
            l2_den += float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))
            h1_num += float(np.sum(w * (
                (duxdx - ge[:, 0, 0]) ** 2 + (duxdy - ge[:, 0, 1]) ** 2
                + (duydx - ge[:, 1, 0]) ** 2 + (duydy - ge[:, 1, 1]) ** 2
            )))
            h1_den += float(np.sum(w * np.sum(ge ** 2, axis=(1, 2))))

    rel_l2 = float(np.sqrt(l2_num / max(1e-30, l2_den)))
    rel_h1 = float(np.sqrt(h1_num / max(1e-30, h1_den)))
    return rel_l2, rel_h1


def _vertex_local_h_3d(space: DTHBSpace3D, act_ids: np.ndarray) -> float:
    """Compute local active mesh size h_v in 3D from the finest active D-THB level on the vertex."""
    gl0 = space.poset.levels[0]
    h0 = min(gl0.hx, gl0.hy, gl0.hz)
    if len(act_ids) == 0:
        glL = space.poset.levels[-1]
        return min(glL.hx, glL.hy, glL.hz)
    l_act = max(int(space.active_levels[int(g)]) for g in act_ids)
    return h0 * (0.5 ** l_act)


def assemble_elasticity_3d(
    space: DTHBSpace3D,
    body_fn: Callable[[np.ndarray], np.ndarray],
    clamp_faces: Sequence[Tuple[int, float, Callable[[np.ndarray], np.ndarray]]],  # (vid_L, x_const, g_fn)
    E: float = 1.0,
    nu: float = 0.3,
    gamma_n: float = 20.0,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """3D linear elasticity with Nitsche clamp on x = x_const faces."""
    D = lame_3d(E, nu)
    gl = space.poset.levels[-1]
    h_cell = min(gl.hx, gl.hy, gl.hz)
    ndof = 3 * space.n_dof
    rows, cols, vals = [], [], []
    rhs = np.zeros(ndof, dtype=float)

    for v in gl.vertices:
        ids, [N, Nx, Ny, Nz] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        if len(ids) == 0:
            continue
        Q, m = N.shape
        B = np.zeros((Q, 6, 3 * m), dtype=float)
        B[:, 0, 0::3] = Nx
        B[:, 1, 1::3] = Ny
        B[:, 2, 2::3] = Nz
        B[:, 3, 0::3] = Ny; B[:, 3, 1::3] = Nx
        B[:, 4, 1::3] = Nz; B[:, 4, 2::3] = Ny
        B[:, 5, 0::3] = Nz; B[:, 5, 2::3] = Nx
        DB = np.einsum("ij,qjm->qim", D, B)
        Kloc = np.einsum("q,qia,qib->ab", v.quad_wts, B, DB)
        bf = body_fn(v.quad_pts)
        floc = np.zeros(3 * m, dtype=float)
        for c in range(3):
            floc[c::3] = N.T @ (v.quad_wts * bf[:, c])
        gdofs = np.empty(3 * m, dtype=int)
        gdofs[0::3] = 3 * ids
        gdofs[1::3] = 3 * ids + 1
        gdofs[2::3] = 3 * ids + 2
        rhs[gdofs] += floc
        I_idx, J_idx = np.meshgrid(gdofs, gdofs, indexing="ij")
        rows.append(I_idx.ravel())
        cols.append(J_idx.ravel())
        vals.append(Kloc.ravel())

    gp, gw = _gauss_1d(space.p + 2)
    N_voigt = np.array([
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    ])  # outward normal (-1, 0, 0) on x = x_const clamp face
    for vid_L, x_c, g_fn in clamp_faces:
        sb = gl.vertices[vid_L].sub_box
        dy, dz = sb[3] - sb[2], sb[5] - sb[4]
        py = sb[2] + gp * dy
        pz = sb[4] + gp * dz
        GY, GZ = np.meshgrid(py, pz, indexing="ij")
        WY, WZ = np.meshgrid(gw * dy, gw * dz, indexing="ij")
        pts = np.column_stack([np.full(GY.size, x_c), GY.ravel(), GZ.ravel()])
        wts = (WY * WZ).ravel()
        ids, [N, Nx, Ny, Nz] = space.eval_on_vertex(vid_L, pts, max_deriv=1)
        if len(ids) == 0:
            continue
        Q, m = N.shape
        B = np.zeros((Q, 6, 3 * m), dtype=float)
        B[:, 0, 0::3] = Nx
        B[:, 1, 1::3] = Ny
        B[:, 2, 2::3] = Nz
        B[:, 3, 0::3] = Ny; B[:, 3, 1::3] = Nx
        B[:, 4, 1::3] = Nz; B[:, 4, 2::3] = Ny
        B[:, 5, 0::3] = Nz; B[:, 5, 2::3] = Nx
        Nmat = np.zeros((Q, 3, 3 * m), dtype=float)
        Nmat[:, 0, 0::3] = N
        Nmat[:, 1, 1::3] = N
        Nmat[:, 2, 2::3] = N
        Tmat = np.einsum("ki,ij,qjm->qkm", N_voigt, D, B)
        h_v = _vertex_local_h_3d(space, ids)
        pen = gamma_n * E * (space.p + 1) ** 2 / h_v
        Aloc = (
            - np.einsum("q,qka,qkb->ab", wts, Nmat, Tmat)
            - np.einsum("q,qka,qkb->ab", wts, Tmat, Nmat)
            + pen * np.einsum("q,qka,qkb->ab", wts, Nmat, Nmat)
        )
        gval = g_fn(pts)
        floc = -np.einsum("q,qka,qk->a", wts, Tmat, gval) + pen * np.einsum("q,qka,qk->a", wts, Nmat, gval)
        gdofs = np.empty(3 * m, dtype=int)
        gdofs[0::3] = 3 * ids
        gdofs[1::3] = 3 * ids + 1
        gdofs[2::3] = 3 * ids + 2
        rhs[gdofs] += floc
        I_idx, J_idx = np.meshgrid(gdofs, gdofs, indexing="ij")
        rows.append(I_idx.ravel())
        cols.append(J_idx.ravel())
        vals.append(Aloc.ravel())

    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)), rhs
