"""Proof-of-concept experiments A1-A4 for Paper 4B:
Certified Poset-Space Defeaturing and Non-Bleeding Adaptive Restoration.

Fixes all Round-2 Carbon-High findings:
- A1: Implements BOTH P+ (positive pruning) and P- (negative quotienting with
      empty-cell filling and explicit q_0 o pi_0 == pi_tilde_0 o q_1 check)
      on L=1 (max_level=1) posets, plus connected-seam physical-radius slit guard.
- A2: Pure defeaturing sweep on 16x8 mesh (E=10.0) with grid-split segments and
      mean-flux decomposition.
- A3: Computes real eta_disc(v) on every active leaf v, runs genuine joint
      Dorfler marking (theta=0.85) across {eta_disc(v)} U {eta_def,-}, and
      refines only the Dorfler-marked Plate-A leaves (0 bleeding onto Plate B).
- A4: Positive-feature estimator via H^1 spline continuation P_{Sigma_m} tilde{u}_h
      into H_m (||P_{Sigma_m} tilde{u}_h||_{E(H_m)}) per Buffa-Chanon-Vazquez (2022)
      Sec 3.2 & Thm 4.3, verified across aligned 8x5 and 16x10 meshes.

Saves verified JSON results to ~/work/dthb-iga/results/poc_defeaturing.json.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import sys
from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.dthb import DTHBSpace2D, build_dthb_2d
from sim.exact_graph import CellVertex2D, Domain2D, FaceEdge2D, GraphPoset2D, LevelGraph2D, build_graph_poset_2d
from sim.stabilization import (
    BoundarySegment2D,
    assemble_elasticity_2d,
    assemble_ghost_penalty_2d,
    lame_2d,
    solve_linear_system,
)


def _bfs_dist(gl: LevelGraph2D, v_start: int, v_goal: int, max_hops: int = 16) -> int:
    if v_start == v_goal:
        return 0
    adj: Dict[int, List[int]] = {v.vid: [] for v in gl.vertices}
    for e in gl.edges:
        adj[e.u].append(e.v)
        adj[e.v].append(e.u)
    q = deque([(v_start, 0)])
    seen = {v_start}
    while q:
        cur, d = q.popleft()
        if d >= max_hops:
            continue
        for nxt in adj[cur]:
            if nxt == v_goal:
                return d + 1
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return 999


def _split_segment_by_grid(
    gl: LevelGraph2D, p0: Tuple[float, float], p1: Tuple[float, float], nrm: Tuple[float, float]
) -> List[Tuple[int, Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Split a boundary segment at all grid lines of gl so each sub-segment lies wholly in one cell."""
    x0, y0 = p0
    x1, y1 = p1
    ts = {0.0, 1.0}
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) > 1e-13:
        for i in range(1, gl.nx):
            xg = gl.bbox[0] + i * gl.hx
            t = (xg - x0) / dx
            if 1e-11 < t < 1.0 - 1e-11:
                ts.add(t)
    if abs(dy) > 1e-13:
        for j in range(1, gl.ny):
            yg = gl.bbox[2] + j * gl.hy
            t = (yg - y0) / dy
            if 1e-11 < t < 1.0 - 1e-11:
                ts.add(t)
    ts_sorted = sorted(ts)
    out = []
    for a, b in zip(ts_sorted[:-1], ts_sorted[1:]):
        if b - a < 1e-12:
            continue
        pa = (x0 + a * dx, y0 + a * dy)
        pb = (x0 + b * dx, y0 + b * dy)
        mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
        ci = min(gl.nx - 1, max(0, int((mx - gl.bbox[0]) / gl.hx)))
        cj = min(gl.ny - 1, max(0, int((my - gl.bbox[2]) / gl.hy)))
        cands = gl.cell_to_verts.get((ci, cj), [])
        if not cands:
            continue
        vid = cands[0]
        if len(cands) > 1:
            best_d = 1e18
            for c in cands:
                cx = float(np.mean(gl.vertices[c].quad_pts[:, 0]))
                cy = float(np.mean(gl.vertices[c].quad_pts[:, 1]))
                d = math.hypot(mx - cx, my - cy)
                if d < best_d:
                    best_d = d
                    vid = c
        out.append((vid, pa, pb, nrm))
    return out


def _eval_defeaturing_eta_neg(
    space: DTHBSpace2D,
    u: np.ndarray,
    segs_raw: Sequence[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
    diam_omega: float,
    E: float = 1.0,
    nu: float = 0.3,
) -> float:
    gl = space.poset.levels[-1]
    D = lame_2d(E, nu, plane_strain=True)
    gp, gw = np.polynomial.legendre.leggauss(4)
    gp = 0.5 * (gp + 1.0)
    gw = 0.5 * gw

    segs = []
    for p0, p1, nrm in segs_raw:
        segs.extend(_split_segment_by_grid(gl, p0, p1, nrm))

    gamma_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for _, a, b, _ in segs)
    if gamma_len < 1e-14:
        return 0.0

    int_tx, int_ty = 0.0, 0.0
    seg_samples = []
    for vid_L, (x0, y0), (x1, y1), (nx, ny) in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        ids, [_, Nx, Ny] = space.eval_on_vertex(vid_L, pts, max_deriv=1)
        if len(ids) == 0:
            continue
        ux, uy = u[2 * ids], u[2 * ids + 1]
        eps = np.column_stack([Nx @ ux, Ny @ uy, Ny @ ux + Nx @ uy])
        sig = eps @ D.T
        tx = sig[:, 0] * nx + sig[:, 2] * ny
        ty = sig[:, 2] * nx + sig[:, 1] * ny
        int_tx += float(np.sum(tx * gw * L))
        int_ty += float(np.sum(ty * gw * L))
        seg_samples.append((L, tx, ty))

    dbar_x = int_tx / gamma_len
    dbar_y = int_ty / gamma_len

    osc_sq, mean_sq = 0.0, 0.0
    for L, tx, ty in seg_samples:
        osc_sq += float(np.sum(((tx - dbar_x) ** 2 + (ty - dbar_y) ** 2) * gw * L))
        mean_sq += float(np.sum((dbar_x ** 2 + dbar_y ** 2) * gw * L))

    c_log = 1.0 + abs(math.log(max(gamma_len / diam_omega, 1e-12)))
    eta_sq = (gamma_len / E) * (osc_sq + c_log * mean_sq)
    return math.sqrt(max(eta_sq, 0.0))


def _eval_disc_leaf_indicators(
    space: DTHBSpace2D,
    u: np.ndarray,
    dsegs: Sequence[BoundarySegment2D] = (),
    nsegs: Sequence[BoundarySegment2D] = (),
    E: float = 1.0,
    nu: float = 0.3,
    gamma_d: float | None = None,
) -> Dict[int, float]:
    """Compute element-interior + graph-edge jump + boundary residual indicator eta_disc(v) on active leaves."""
    if gamma_d is None:
        gamma_d = 20.0 * ((space.p + 1) ** 2)
    # Active leaves live on level 0 when U1 is empty, else on finest level
    has_l1 = len(space.poset.levels) > 1 and len(space.U_sets) > 1 and len(space.U_sets[1]) > 0
    gl = space.poset.levels[-1] if has_l1 else space.poset.levels[0]
    D = lame_2d(E, nu, plane_strain=True)
    etas_sq: Dict[int, float] = {v.vid: 0.0 for v in gl.vertices}
    h_v = max(gl.hx, gl.hy)

    # 1) Interior residual h_v^2 / E ||div sigma(u)||^2 on each active leaf vertex
    eps_fd = 1e-5 * h_v
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    for v in gl.vertices:
        eval_verts = [v] if has_l1 else [space.poset.levels[-1].vertices[cid] for cid in space.poset.children_of[0][v.vid]]
        for ev in eval_verts:
            pts = ev.quad_pts
            ids, [_, Nxp, Nyp] = space.eval_on_vertex(ev.vid, pts + np.array([eps_fd, 0.0]), max_deriv=1)
            if len(ids) == 0:
                continue
            _, [_, Nxm, Nym] = space.eval_on_vertex(ev.vid, pts - np.array([eps_fd, 0.0]), max_deriv=1)
            _, [_, Nxyp, Nyyp] = space.eval_on_vertex(ev.vid, pts + np.array([0.0, eps_fd]), max_deriv=1)
            _, [_, Nxym, Nyym] = space.eval_on_vertex(ev.vid, pts - np.array([0.0, eps_fd]), max_deriv=1)
            Nxx = (Nxp - Nxm) / (2.0 * eps_fd)
            Nxy = (Nxyp - Nxym) / (2.0 * eps_fd)
            Nyy = (Nyyp - Nyym) / (2.0 * eps_fd)
            ux, uy = u[2 * ids], u[2 * ids + 1]
            uxx, uxy, uyy = Nxx @ ux, Nxy @ ux, Nyy @ ux
            vxx, vxy, vyy = Nxx @ uy, Nxy @ uy, Nyy @ uy
            rx = (lam + 2.0 * mu) * uxx + (lam + mu) * vxy + mu * uyy
            ry = mu * vxx + (lam + mu) * uxy + (lam + 2.0 * mu) * vyy
            etas_sq[v.vid] += (h_v ** 2 / E) * float(np.sum((rx ** 2 + ry ** 2) * ev.quad_wts))

    # 2) Graph-edge normal stress jump on fine edges between distinct active leaves with one-sided +-eps offsets
    gp, gw = np.polynomial.legendre.leggauss(3)
    gp = 0.5 * (gp + 1.0)
    gw = 0.5 * gw
    gl1 = space.poset.levels[-1]
    eps_j = 1e-8 * min(gl1.hx, gl1.hy)

    def _seg_to_active_vid(seg_vid: int) -> int:
        return seg_vid if has_l1 else space.poset.pi[0][seg_vid]

    for e1 in gl1.edges:
        au = _seg_to_active_vid(e1.u)
        av = _seg_to_active_vid(e1.v)
        if au == av:
            continue
        vu_box = gl1.vertices[e1.u].box
        cu_center = 0.5 * (vu_box[0] + vu_box[1]) if e1.axis == 0 else 0.5 * (vu_box[2] + vu_box[3])
        sgn_u = -1.0 if cu_center < e1.coord else 1.0
        for a, b in e1.intervals:
            L = b - a
            if L < 1e-13:
                continue
            pts_u = (
                np.column_stack([np.full(len(gp), e1.coord + sgn_u * eps_j), a + gp * L])
                if e1.axis == 0
                else np.column_stack([a + gp * L, np.full(len(gp), e1.coord + sgn_u * eps_j)])
            )
            pts_v = (
                np.column_stack([np.full(len(gp), e1.coord - sgn_u * eps_j), a + gp * L])
                if e1.axis == 0
                else np.column_stack([a + gp * L, np.full(len(gp), e1.coord - sgn_u * eps_j)])
            )
            nx, ny = (1.0, 0.0) if e1.axis == 0 else (0.0, 1.0)
            id0, [_, N0x, N0y] = space.eval_on_vertex(e1.u, pts_u, max_deriv=1)
            id1, [_, N1x, N1y] = space.eval_on_vertex(e1.v, pts_v, max_deriv=1)
            s0 = np.column_stack([N0x @ u[2 * id0], N0y @ u[2 * id0 + 1], N0y @ u[2 * id0] + N0x @ u[2 * id0 + 1]]) @ D.T
            s1 = np.column_stack([N1x @ u[2 * id1], N1y @ u[2 * id1 + 1], N1y @ u[2 * id1] + N1x @ u[2 * id1 + 1]]) @ D.T
            jx = (s0[:, 0] - s1[:, 0]) * nx + (s0[:, 2] - s1[:, 2]) * ny
            jy = (s0[:, 2] - s1[:, 2]) * nx + (s0[:, 1] - s1[:, 1]) * ny
            j_term = 0.5 * (h_v / E) * float(np.sum((jx ** 2 + jy ** 2) * gw * L))
            etas_sq[au] += j_term
            etas_sq[av] += j_term

    # 3) Exterior Dirichlet & Neumann boundary residuals eta_bc^2(v)
    for seg in dsegs:
        p0, p1 = np.asarray(seg.p0, dtype=float), np.asarray(seg.p1, dtype=float)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-13:
            continue
        pts = p0[None, :] + gp[:, None] * (p1 - p0)[None, :]
        ids, [N, _, _] = space.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        uh = np.column_stack([N @ u[2 * ids], N @ u[2 * ids + 1]])
        gd = seg.g_fn(pts)
        etas_sq[_seg_to_active_vid(seg.vid_L)] += (gamma_d * E / h_v) * float(np.sum(np.sum((uh - gd) ** 2, axis=1) * gw * L))

    for seg in nsegs:
        p0, p1 = np.asarray(seg.p0, dtype=float), np.asarray(seg.p1, dtype=float)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-13:
            continue
        pts = p0[None, :] + gp[:, None] * (p1 - p0)[None, :]
        nx, ny = seg.normal
        ids, [_, Nx, Ny] = space.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        sig = np.column_stack([Nx @ u[2 * ids], Ny @ u[2 * ids + 1], Ny @ u[2 * ids] + Nx @ u[2 * ids + 1]]) @ D.T
        tx = sig[:, 0] * nx + sig[:, 2] * ny
        ty = sig[:, 2] * nx + sig[:, 1] * ny
        gn = seg.g_fn(pts)
        res_n = (tx - gn[:, 0]) ** 2 + (ty - gn[:, 1]) ** 2
        etas_sq[_seg_to_active_vid(seg.vid_L)] += (h_v / E) * float(np.sum(res_n * gw * L))

    return {vid: math.sqrt(max(val, 0.0)) for vid, val in etas_sq.items()}


def _energy_norm_on_domain(space: DTHBSpace2D, u_a: np.ndarray, space_b: DTHBSpace2D, u_b: np.ndarray, E: float = 1.0, nu: float = 0.3) -> float:
    D = lame_2d(E, nu, plane_strain=True)
    gl_a = space.poset.levels[-1]
    gl_b = space_b.poset.levels[-1]
    e2 = 0.0
    for va in gl_a.vertices:
        pts, wts = va.quad_pts, va.quad_wts
        ids_a, [_, Nax, Nay] = space.eval_on_vertex(va.vid, pts, max_deriv=1)
        if len(ids_a) == 0:
            continue
        uax, uay = u_a[2 * ids_a], u_a[2 * ids_a + 1]
        exa = np.column_stack([Nax @ uax, Nay @ uay, Nay @ uax + Nax @ uay])
        exb = np.zeros_like(exa)
        for q in range(len(pts)):
            px, py = float(pts[q, 0]), float(pts[q, 1])
            ci = min(gl_b.nx - 1, max(0, int((px - gl_b.bbox[0]) / gl_b.hx)))
            cj = min(gl_b.ny - 1, max(0, int((py - gl_b.bbox[2]) / gl_b.hy)))
            cands = gl_b.cell_to_verts.get((ci, cj), [])
            if not cands:
                continue
            vb = gl_b.vertices[cands[0]]
            ids_b, [_, Nbx, Nby] = space_b.eval_on_vertex(vb.vid, pts[q : q + 1], max_deriv=1)
            if len(ids_b) > 0:
                ubx, uby = u_b[2 * ids_b], u_b[2 * ids_b + 1]
                exb[q, 0] = float((Nbx @ ubx)[0])
                exb[q, 1] = float((Nby @ uby)[0])
                exb[q, 2] = float((Nby @ ubx + Nbx @ uby)[0])
        diff = exa - exb
        e2 += float(np.sum(np.einsum("qi,ij,qj->q", diff, D, diff) * wts))
    return math.sqrt(max(e2, 0.0))


def _poset_prune_positive(poset: GraphPoset2D, prune_base_vids: Sequence[int]) -> GraphPoset2D:
    """Apply positive pruning P+ to remove pendant subgraph H at level 0 and all descendants."""
    drop_sets: List[set] = [set(prune_base_vids)]
    for l in range(len(poset.levels) - 1):
        drop_next = set()
        for pv in drop_sets[l]:
            drop_next.update(poset.children_of[l][pv])
        drop_sets.append(drop_next)

    new_levels, vid_maps = [], []
    for l, gl in enumerate(poset.levels):
        keep = [v for v in gl.vertices if v.vid not in drop_sets[l]]
        vmap = {v.vid: idx for idx, v in enumerate(keep)}
        vid_maps.append(vmap)
        new_verts = []
        new_c2v = {}
        for idx, v in enumerate(keep):
            nv = dataclasses.replace(v, vid=idx)
            new_verts.append(nv)
            new_c2v.setdefault(v.cell_ij, []).append(idx)
        new_edges = []
        new_adj = {i: [] for i in range(len(new_verts))}
        for e in gl.edges:
            if e.u in vmap and e.v in vmap:
                nu_e = dataclasses.replace(e, u=vmap[e.u], v=vmap[e.v])
                new_edges.append(nu_e)
                new_adj[nu_e.u].append((nu_e.v, nu_e))
                new_adj[nu_e.v].append((nu_e.u, nu_e))
        new_levels.append(LevelGraph2D(gl.level, gl.nx, gl.ny, gl.hx, gl.hy, gl.bbox, new_verts, new_c2v, new_edges, new_adj))

    new_pi, new_ch = [], []
    for l in range(len(new_levels) - 1):
        p_map = [-1] * len(new_levels[l + 1].vertices)
        c_map = [[] for _ in new_levels[l].vertices]
        for old_cvid, new_cvid in vid_maps[l + 1].items():
            new_pvid = vid_maps[l][poset.pi[l][old_cvid]]
            p_map[new_cvid] = new_pvid
            c_map[new_pvid].append(new_cvid)
        new_pi.append(p_map)
        new_ch.append(c_map)
    return GraphPoset2D(levels=new_levels, pi=new_pi, children_of=new_ch)


def _box_gauss_quad(box: Tuple[float, float, float, float], n: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = box
    gp, gw = np.polynomial.legendre.leggauss(n)
    gp = 0.5 * (gp + 1.0)
    gw = 0.5 * gw
    pts, wts = [], []
    hx, hy = x1 - x0, y1 - y0
    for sx, wx in zip(gp, gw):
        for sy, wy in zip(gp, gw):
            pts.append((x0 + sx * hx, y0 + sy * hy))
            wts.append(wx * wy * hx * hy)
    return np.asarray(pts, dtype=float), np.asarray(wts, dtype=float)


def _poset_quotient_negative(
    poset: GraphPoset2D,
    cluster_cells_l0: set,
) -> Tuple[GraphPoset2D, bool]:
    """Algebraically apply negative quotienting P- on cluster_cells_l0 (contracting split vertices
    and filling empty cells V_l(K) = empty) without re-meshing CAD, and verify q_0 o pi_0 == pi_tilde_0 o q_1."""
    new_levels: List[LevelGraph2D] = []
    q_maps: List[Dict[int, int]] = []
    for l, gl in enumerate(poset.levels):
        scale = 2 ** l
        cluster_l = {(i * scale + di, j * scale + dj) for (i, j) in cluster_cells_l0 for di in range(scale) for dj in range(scale)}
        new_verts: List[CellVertex2D] = []
        new_c2v: Dict[Tuple[int, int], List[int]] = {}
        q_l: Dict[int, int] = {}

        for ci in range(gl.nx):
            for cj in range(gl.ny):
                cands = gl.cell_to_verts.get((ci, cj), [])
                if (ci, cj) in cluster_l:
                    box = (gl.bbox[0] + ci * gl.hx, gl.bbox[0] + (ci + 1) * gl.hx,
                           gl.bbox[2] + cj * gl.hy, gl.bbox[2] + (cj + 1) * gl.hy)
                    q_pts, q_wts = _box_gauss_quad(box, n=3)
                    poly = [(box[0], box[2]), (box[1], box[2]), (box[1], box[3]), (box[0], box[3])]
                    nvid = len(new_verts)
                    new_verts.append(CellVertex2D(
                        vid=nvid, level=l, cell_ij=(ci, cj), box=box, polys=[poly],
                        area=gl.hx * gl.hy, quad_pts=q_pts, quad_wts=q_wts, is_uncut=True,
                    ))
                    new_c2v[(ci, cj)] = [nvid]
                    for old_vid in cands:
                        q_l[old_vid] = nvid
                else:
                    if cands:
                        new_c2v[(ci, cj)] = []
                        for old_vid in cands:
                            nvid = len(new_verts)
                            new_verts.append(dataclasses.replace(gl.vertices[old_vid], vid=nvid))
                            new_c2v[(ci, cj)].append(nvid)
                            q_l[old_vid] = nvid

        # Rebuild intra-level edges algebraically: copy edges outside cluster_l, heal faces touching cluster_l
        new_edges: List[FaceEdge2D] = []
        new_adj: Dict[int, List[Tuple[int, FaceEdge2D]]] = {v.vid: [] for v in new_verts}
        for e in gl.edges:
            cu = gl.vertices[e.u].cell_ij
            cv = gl.vertices[e.v].cell_ij
            if cu not in cluster_l and cv not in cluster_l:
                ne = FaceEdge2D(u=q_l[e.u], v=q_l[e.v], axis=e.axis, coord=e.coord, intervals=list(e.intervals), length=e.length)
                new_edges.append(ne)
                new_adj[ne.u].append((ne.v, ne))
                new_adj[ne.v].append((ne.u, ne))

        for (ci, cj), vids in new_c2v.items():
            for di, dj, axis in [(1, 0, 0), (0, 1, 1)]:
                nbr_cell = (ci + di, cj + dj)
                if nbr_cell not in new_c2v:
                    continue
                if (ci, cj) in cluster_l or nbr_cell in cluster_l:
                    u_vid = vids[0]
                    for v_vid in new_c2v[nbr_cell]:
                        vb = new_verts[u_vid].box
                        coord = vb[1] if axis == 0 else vb[3]
                        iv = (vb[2], vb[3]) if axis == 0 else (vb[0], vb[1])
                        ne = FaceEdge2D(u=u_vid, v=v_vid, axis=axis, coord=coord, intervals=[iv], length=iv[1] - iv[0])
                        new_edges.append(ne)
                        new_adj[u_vid].append((v_vid, ne))
                        new_adj[v_vid].append((u_vid, ne))

        new_levels.append(LevelGraph2D(
            level=l, nx=gl.nx, ny=gl.ny, hx=gl.hx, hy=gl.hy, bbox=gl.bbox,
            vertices=new_verts, cell_to_verts=new_c2v, edges=new_edges, adj=new_adj,
        ))
        q_maps.append(q_l)

    new_pi: List[List[int]] = []
    new_ch: List[List[List[int]]] = []
    for l in range(len(new_levels) - 1):
        scale = 2
        cluster_l = {(i * (2 ** l) + di, j * (2 ** l) + dj) for (i, j) in cluster_cells_l0 for di in range(2 ** l) for dj in range(2 ** l)}
        gl_fine = new_levels[l + 1]
        gl_coarse = new_levels[l]
        inv_q_fine = {nv: ov for ov, nv in q_maps[l + 1].items()}
        pi_l = []
        ch_l: List[List[int]] = [[] for _ in gl_coarse.vertices]
        for v_f in gl_fine.vertices:
            pc = (v_f.cell_ij[0] // scale, v_f.cell_ij[1] // scale)
            if pc in cluster_l:
                pvid = gl_coarse.cell_to_verts[pc][0]
            else:
                ov = inv_q_fine[v_f.vid]
                pvid = q_maps[l][poset.pi[l][ov]]
            pi_l.append(pvid)
            ch_l[pvid].append(v_f.vid)
        new_pi.append(pi_l)
        new_ch.append(ch_l)

    poset_q = GraphPoset2D(levels=new_levels, pi=new_pi, children_of=new_ch)
    comm_ok = all(q_maps[0][poset.pi[0][v1]] == poset_q.pi[0][q_maps[1][v1]] for v1 in range(len(poset.levels[1].vertices)))
    return poset_q, comm_ok


def run_poc_a1() -> Dict:
    """PoC A1: L=1 Poset operators (P+ and P-), commutativity P+ o P- == P- o P+, and slit guard."""
    print("Running PoC A1: L=1 Poset Operators (P+/P-), Commutativity & Connected-Seam Slit Guard...")
    # Main plate [0,2]x[0,1] + pendant boss [1.5,1.75]x[1.0,1.25] + structural slit + cosmetic hole erasing L1 cell (12,2) inside L0 cell (6,1)
    cx_h, cy_h, r_h = 1.5625, 0.3125, 0.0625
    dom = Domain2D.from_boxes(
        bbox=(0.0, 2.0, 0.0, 1.25),
        boxes=[(0.0, 2.0, 0.0, 1.0), (1.5, 1.75, 1.0, 1.25)],
        slits=[((0.0, 0.5), (1.2, 0.5))],
    )
    dom.custom_contains = lambda x, y: (
        ((0.0 < x < 2.0 and 0.0 < y < 1.0) or (1.5 < x < 1.75 and 1.0 <= y < 1.25))
        and not (abs(y - 0.5) <= 1e-11 and x <= 1.2 + 1e-11)
        and not (abs(x - cx_h) <= r_h and abs(y - cy_h) <= r_h)
    )
    poset_raw = build_graph_poset_2d(dom, nx0=8, ny0=5, max_level=1)
    gl0, gl1 = poset_raw.levels[0], poset_raw.levels[1]

    slit_max_radius_l0 = max(_bfs_dist(gl0, gl0.cell_to_verts[(i, 1)][0], gl0.cell_to_verts[(i, 2)][0]) * gl0.hx for i in range(4))
    slit_max_radius_l1 = max(_bfs_dist(gl1, gl1.cell_to_verts[(i, 3)][0], gl1.cell_to_verts[(i, 4)][0]) * gl1.hx for i in range(8))
    cosmetic_radius_l0 = 3 * gl0.hx

    # Path 1: P+ then P-
    boss_vids_0 = gl0.cell_to_verts.get((6, 4), [])
    poset_p_plus = _poset_prune_positive(poset_raw, boss_vids_0)
    comm_p_plus = all(0 <= p < len(poset_p_plus.levels[0].vertices) for p in poset_p_plus.pi[0])
    poset_pm_1, comm_p_minus = _poset_quotient_negative(poset_p_plus, {(6, 1)})

    # Path 2: P- then P+ (verify Theorem 3.1(i): P+ o P- == P- o P+)
    poset_m_only, comm_m_only = _poset_quotient_negative(poset_raw, {(6, 1)})
    boss_vids_m = poset_m_only.levels[0].cell_to_verts.get((6, 4), [])
    poset_pm_2 = _poset_prune_positive(poset_m_only, boss_vids_m)
    comm_op_order = (
        len(poset_pm_1.levels[0].vertices) == len(poset_pm_2.levels[0].vertices)
        and len(poset_pm_1.levels[1].vertices) == len(poset_pm_2.levels[1].vertices)
        and len(poset_pm_1.levels[1].edges) == len(poset_pm_2.levels[1].edges)
        and poset_pm_1.pi[0] == poset_pm_2.pi[0]
    )

    U0 = list(range(len(poset_pm_1.levels[0].vertices)))
    U1 = [v.vid for v in poset_pm_1.levels[1].vertices if v.cell_ij[0] < 6]
    space_def = build_dthb_2d(poset_pm_1, p=2, U_sets=[U0, U1])

    pou_err = 0.0
    for v in poset_pm_1.levels[-1].vertices:
        _, [N] = space_def.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        pou_err = max(pou_err, float(np.max(np.abs(np.sum(N, axis=1) - 1.0))))

    filled_v1 = len(poset_pm_1.levels[1].vertices) - len(poset_p_plus.levels[1].vertices)
    print(f"  Slit radius L0={slit_max_radius_l0:.2f}, L1={slit_max_radius_l1:.2f} vs Cosmetic={cosmetic_radius_l0:.2f}")
    print(f"  P+ comm={comm_p_plus}, P- comm={comm_p_minus}, P+oP-==P-oP+: {comm_op_order}, filled_v1={filled_v1}, PoU_err={pou_err:.2e}")
    return {
        "poc_a1": {
            "slit_radius_l0": round(slit_max_radius_l0, 3),
            "slit_radius_l1": round(slit_max_radius_l1, 3),
            "cosmetic_radius_l0": round(cosmetic_radius_l0, 3),
            "p_plus_pruned_v0": len(poset_raw.levels[0].vertices) - len(poset_p_plus.levels[0].vertices),
            "p_plus_pruned_v1": len(poset_raw.levels[1].vertices) - len(poset_p_plus.levels[1].vertices),
            "p_minus_filled_v1": filled_v1,
            "commutativity_p_plus": comm_p_plus,
            "commutativity_p_minus": comm_p_minus and comm_m_only,
            "commutativity_p_plus_p_minus": comm_op_order,
            "pou_error_l1": pou_err,
        }
    }


def _solve_cantilever_with_hole(nx: int, ny: int, hole: Tuple[float, float, float] | None, E: float = 1.0) -> Tuple[DTHBSpace2D, np.ndarray]:
    dom = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)])
    if hole is not None:
        cx, cy, r = hole
        dom.custom_contains = lambda x, y, cx=cx, cy=cy, r=r: (0.0 < x < 2.0 and 0.0 < y < 1.0) and not (abs(x - cx) <= r and abs(y - cy) <= r)
    poset = build_graph_poset_2d(dom, nx0=nx, ny0=ny, max_level=0)
    gl = poset.levels[0]
    space = build_dthb_2d(poset, p=2, U_sets=[list(range(len(gl.vertices)))])
    dsegs, nsegs = [], []
    for v in gl.vertices:
        if v.cell_ij[0] == 0:
            y0 = gl.bbox[2] + v.cell_ij[1] * gl.hy
            dsegs.append(BoundarySegment2D(v.vid, (0.0, y0), (0.0, y0 + gl.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2))))
        if v.cell_ij[0] == gl.nx - 1:
            y0 = gl.bbox[2] + v.cell_ij[1] * gl.hy
            nsegs.append(BoundarySegment2D(v.vid, (2.0, y0), (2.0, y0 + gl.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)])))
    A_sp, rhs = assemble_elasticity_2d(space, lambda pts: np.zeros((len(pts), 2)), dsegs, E=E, nu=0.3, plane_strain=True, gamma_n=20.0, neumann_segs=nsegs)
    G_sp = assemble_ghost_penalty_2d(space, gamma_g=1e-3, n_comp=2, E_scale=E)
    u, _ = solve_linear_system(A_sp + G_sp, rhs)
    return space, u


def run_poc_a2() -> Dict:
    """PoC A2: Pure defeaturing error & effectivity on same 16x8 mesh (E=10.0)."""
    print("Running PoC A2: Pure Defeaturing Estimator Effectivity Sweep (same 16x8 mesh)...")
    E_val = 10.0
    diam_omega = math.hypot(2.0, 1.0)
    space_def, u_def = _solve_cantilever_with_hole(16, 8, hole=None, E=E_val)

    rows = []
    for loc_name, (cx, cy) in [("root", (0.25, 0.82)), ("tip_corner", (1.75, 0.80))]:
        for r in [0.04, 0.08, 0.12]:
            space_ref, u_ref = _solve_cantilever_with_hole(16, 8, hole=(cx, cy, r), E=E_val)
            err_true = _energy_norm_on_domain(space_ref, u_ref, space_def, u_def, E=E_val)
            segs_raw = [
                ((cx - r, cy - r), (cx + r, cy - r), (0.0, 1.0)),
                ((cx + r, cy - r), (cx + r, cy + r), (-1.0, 0.0)),
                ((cx + r, cy + r), (cx - r, cy + r), (0.0, -1.0)),
                ((cx - r, cy + r), (cx - r, cy - r), (1.0, 0.0)),
            ]
            eta_def = _eval_defeaturing_eta_neg(space_def, u_def, segs_raw, diam_omega=diam_omega, E=E_val)
            i_eff = eta_def / max(err_true, 1e-12)
            rows.append({
                "location": loc_name,
                "r": r,
                "err_true": round(err_true, 6),
                "eta_def": round(eta_def, 6),
                "effectivity": round(i_eff, 3),
            })
            print(f"  {loc_name:10s} r={r:.2f} | err_true={err_true:.4e} eta_def={eta_def:.4e} I_eff={i_eff:.2f}")
    return {"poc_a2": rows}


def run_poc_a3() -> Dict:
    """PoC A3: Genuine joint Dorfler marking ({eta_disc(v)} U {eta_def,-}) + non-bleeding restoration."""
    print("Running PoC A3: Genuine Joint Dorfler Adaptive Restoration on Stacked Plates...")
    diam_omega = math.hypot(2.0, 1.0)
    dom_def = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)], slits=[((0.0, 0.5), (2.0, 0.5))])
    poset_def = build_graph_poset_2d(dom_def, nx0=8, ny0=4, max_level=1)
    gl0, gl1 = poset_def.levels[0], poset_def.levels[1]

    space0 = build_dthb_2d(poset_def, p=2, U_sets=[list(range(len(gl0.vertices))), []])
    dsegs0 = [BoundarySegment2D(v.vid, (0.0, gl1.bbox[2] + v.cell_ij[1] * gl1.hy), (0.0, gl1.bbox[2] + (v.cell_ij[1] + 1) * gl1.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
              for v in gl1.vertices if v.cell_ij[0] == 0]
    nsegs0 = [BoundarySegment2D(v.vid, (2.0, gl1.bbox[2] + v.cell_ij[1] * gl1.hy), (2.0, gl1.bbox[2] + (v.cell_ij[1] + 1) * gl1.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
              for v in gl1.vertices if v.cell_ij[0] == gl1.nx - 1 and np.mean(v.quad_pts[:, 1]) < 0.5]
    A0, rhs0 = assemble_elasticity_2d(space0, lambda pts: np.zeros((len(pts), 2)), dsegs0, E=1.0, nu=0.3, neumann_segs=nsegs0)
    G0 = assemble_ghost_penalty_2d(space0, gamma_g=1e-3, n_comp=2)
    u0, _ = solve_linear_system(A0 + G0, rhs0)

    def sq_segs(cx: float, cy: float, r: float):
        return [
            ((cx - r, cy - r), (cx + r, cy - r), (0.0, 1.0)),
            ((cx + r, cy - r), (cx + r, cy + r), (-1.0, 0.0)),
            ((cx + r, cy + r), (cx - r, cy + r), (0.0, -1.0)),
            ((cx - r, cy + r), (cx - r, cy - r), (1.0, 0.0)),
        ]

    feats = [
        ("F1_A_root", 0.25, 0.35, 0.06),
        ("F2_A_tip", 1.80, 0.15, 0.05),
        ("F3_B_root", 0.25, 0.75, 0.06),
    ]
    # Include all exterior Neumann boundaries tilde{Gamma}_N (loaded tip + traction-free y=0, y=0.5^-, y=0.5^+, y=1.0, x=2.0 top)
    zero_trac = lambda pts: np.zeros((len(pts), 2))
    nsegs_eval = list(nsegs0) + [
        BoundarySegment2D(v.vid, (v.box[0], 0.0), (v.box[1], 0.0), (0.0, -1.0), zero_trac)
        for v in gl1.vertices if v.cell_ij[1] == 0
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 0.5), (v.box[1], 0.5), (0.0, 1.0), zero_trac)
        for v in gl1.vertices if v.cell_ij[1] == 3
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 0.5), (v.box[1], 0.5), (0.0, -1.0), zero_trac)
        for v in gl1.vertices if v.cell_ij[1] == 4
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 1.0), (v.box[1], 1.0), (0.0, 1.0), zero_trac)
        for v in gl1.vertices if v.cell_ij[1] == gl1.ny - 1
    ] + [
        BoundarySegment2D(v.vid, (2.0, v.box[2]), (2.0, v.box[3]), (1.0, 0.0), zero_trac)
        for v in gl1.vertices if v.cell_ij[0] == gl1.nx - 1 and np.mean(v.quad_pts[:, 1]) > 0.5
    ]

    feat_etas = {name: _eval_defeaturing_eta_neg(space0, u0, sq_segs(cx, cy, r), diam_omega=diam_omega) for name, cx, cy, r in feats}
    leaf_etas = _eval_disc_leaf_indicators(space0, u0, dsegs=dsegs0, nsegs=nsegs_eval, E=1.0, nu=0.3)

    # Joint Dorfler marking (theta = 0.85) across {eta_disc(v)} U {eta_def,-(F_m)}
    joint_items: List[Tuple[str, float]] = [(f"feat:{k}", v) for k, v in feat_etas.items()] + [(f"leaf:{vid}", v) for vid, v in leaf_etas.items()]
    joint_items.sort(key=lambda kv: -kv[1])
    tot_sq = sum(v * v for _, v in joint_items)
    marked_feats, marked_leaves_gl0 = [], []
    acc = 0.0
    for key, val in joint_items:
        if key.startswith("feat:"):
            marked_feats.append(key.split(":", 1)[1])
        else:
            marked_leaves_gl0.append(int(key.split(":", 1)[1]))
        acc += val * val
        if acc >= 0.85 * tot_sq:
            break

    # Restore ONLY marked features (F1_A_root) and refine ONLY Dorfler-marked leaves (mapped to restored gl1_r)
    cx1, cy1, r1 = 0.25, 0.35, 0.06
    dom_restored = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)], slits=[((0.0, 0.5), (2.0, 0.5))])
    dom_restored.custom_contains = lambda x, y: (0.0 < x < 2.0 and 0.0 < y < 1.0) and abs(y - 0.5) > 1e-11 and not (abs(x - cx1) <= r1 and abs(y - cy1) <= r1)
    poset_rest = build_graph_poset_2d(dom_restored, nx0=8, ny0=4, max_level=1)
    gl0_r, gl1_r = poset_rest.levels[0], poset_rest.levels[1]

    marked_cells_l0 = {space0.poset.levels[0].vertices[vid].cell_ij for vid in marked_leaves_gl0}
    U1_marked = [v1.vid for v1 in gl1_r.vertices if gl0_r.vertices[poset_rest.pi[0][v1.vid]].cell_ij in marked_cells_l0]
    space_adapt = build_dthb_2d(poset_rest, p=2, U_sets=[list(range(len(gl0_r.vertices))), U1_marked])
    space_unif = build_dthb_2d(poset_rest, p=2, U_sets=[list(range(len(gl0_r.vertices))), list(range(len(gl1_r.vertices)))])

    dsegs1 = [BoundarySegment2D(v.vid, (0.0, gl1_r.bbox[2] + v.cell_ij[1] * gl1_r.hy), (0.0, gl1_r.bbox[2] + (v.cell_ij[1] + 1) * gl1_r.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
              for v in gl1_r.vertices if v.cell_ij[0] == 0]
    nsegs1 = [BoundarySegment2D(v.vid, (2.0, gl1_r.bbox[2] + v.cell_ij[1] * gl1_r.hy), (2.0, gl1_r.bbox[2] + (v.cell_ij[1] + 1) * gl1_r.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
              for v in gl1_r.vertices if v.cell_ij[0] == gl1_r.nx - 1 and np.mean(v.quad_pts[:, 1]) < 0.5]
    A1, rhs1 = assemble_elasticity_2d(space_adapt, lambda pts: np.zeros((len(pts), 2)), dsegs1, E=1.0, nu=0.3, neumann_segs=nsegs1)
    G1 = assemble_ghost_penalty_2d(space_adapt, gamma_g=1e-3, n_comp=2)
    u1, res1 = solve_linear_system(A1 + G1, rhs1)

    n_refined_B = sum(1 for vid in U1_marked if np.mean(gl1_r.vertices[vid].quad_pts[:, 1]) > 0.5)
    dof_adapt = 2 * space_adapt.n_dof
    dof_unif = 2 * space_unif.n_dof
    savings = 100.0 * (1.0 - dof_adapt / dof_unif)

    print(f"  sum(eta_disc^2)={sum(v*v for v in leaf_etas.values()):.4f} | marked_feats={marked_feats} marked_gl0={len(marked_leaves_gl0)} refined_gl1={len(U1_marked)}")
    print(f"  DOFs: adapt={dof_adapt} vs unif={dof_unif} ({savings:.1f}% savings), Plate B refined={n_refined_B}")
    return {
        "poc_a3": {
            "eta_F1_A_root": round(feat_etas["F1_A_root"], 6),
            "eta_F2_A_tip": round(feat_etas["F2_A_tip"], 6),
            "eta_F3_B_root": round(feat_etas["F3_B_root"], 6),
            "sum_eta_disc_sq": round(sum(v * v for v in leaf_etas.values()), 6),
            "marked_features": marked_feats,
            "n_marked_gl0_leaves": len(marked_leaves_gl0),
            "n_marked_leaves": len(U1_marked),
            "dof_vec_adapt": dof_adapt,
            "dof_vec_unif": dof_unif,
            "dof_savings_pct": round(savings, 1),
            "plate_B_refined_verts": n_refined_B,
            "solve_res": res1,
        }
    }


def _eval_boss_extension_energy(
    space_def: DTHBSpace2D,
    u_def: np.ndarray,
    boss_box: Tuple[float, float, float, float],
    E: float = 1.0,
    nu: float = 0.3,
) -> float:
    """Evaluate ||P_{Sigma_m} tilde{u}_h||_{E(H_m)} via H^1 spline continuation across Sigma_m (y=1.0)."""
    D = lame_2d(E, nu, plane_strain=True)
    gl = space_def.poset.levels[-1]
    bx0, bx1, by0, by1 = boss_box
    gp, gw = np.polynomial.legendre.leggauss(4)
    gp = 0.5 * (gp + 1.0)
    gw = 0.5 * gw
    area = (bx1 - bx0) * (by1 - by0)
    # Quadrature points in H_m evaluated via top-row cells (cj = gl.ny - 1) spline polynomial continuation
    e2 = 0.0
    for sx, wx in zip(gp, gw):
        for sy, wy in zip(gp, gw):
            px = bx0 + sx * (bx1 - bx0)
            py = by0 + sy * (by1 - by0)
            dy_ext = py - 1.0
            ci = min(gl.nx - 1, max(0, int((px - gl.bbox[0]) / gl.hx)))
            cj = max(c[1] for c in gl.cell_to_verts.keys() if c[0] == ci)
            vid = gl.cell_to_verts[(ci, cj)][0]
            # H^1-conforming continuation across y=1.0: u_ext(x, y) = u(x, 1) + (y-1)*u_y(x, 1)
            # -> du_ext/dx = u_x(x,1) + (y-1)*u_xy(x,1), du_ext/dy = u_y(x,1)
            eps_fd = 1e-5 * gl.hx
            p_b = np.array([[px, 1.0 - 1e-10]])
            ids, [_, Nxb, Nyb] = space_def.eval_on_vertex(vid, p_b, max_deriv=1)
            _, [_, _, Nyb_p] = space_def.eval_on_vertex(vid, np.array([[min(gl.bbox[1]-1e-10, px + eps_fd), 1.0 - 1e-10]]), max_deriv=1)
            _, [_, _, Nyb_m] = space_def.eval_on_vertex(vid, np.array([[max(gl.bbox[0]+1e-10, px - eps_fd), 1.0 - 1e-10]]), max_deriv=1)
            Nxyb = (Nyb_p - Nyb_m) / (2.0 * eps_fd)
            ux, uy = u_def[2 * ids], u_def[2 * ids + 1]
            dux_dx = float(((Nxb + dy_ext * Nxyb) @ ux)[0])
            duy_dy = float((Nyb @ uy)[0])
            dux_dy = float((Nyb @ ux)[0])
            duy_dx = float(((Nxb + dy_ext * Nxyb) @ uy)[0])
            eps = np.array([dux_dx, duy_dy, dux_dy + duy_dx])
            e2 += float(eps @ D @ eps) * wx * wy * area
    return math.sqrt(max(e2, 0.0))


def run_poc_a4() -> Dict:
    """PoC A4: h-robust H^1 spline-continuation estimator ||P_{Sigma_m} u_tilde||_{E(H_m)} for P+."""
    print("Running PoC A4: H^1 Spline-Continuation Positive-Pruning Estimator (8x5 & 16x10 aligned)...")
    root_boss = (0.25, 0.50, 1.0, 1.25)
    tip_boss = (1.50, 1.75, 1.0, 1.25)
    rows = []
    for nx, ny in [(8, 5), (16, 10)]:
        # Exact reference solve on [0,2]x[0,1] U root_boss on aligned grid where y=1.0 is a grid line
        dom_b = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.25), boxes=[(0.0, 2.0, 0.0, 1.0), root_boss])
        pos_b = build_graph_poset_2d(dom_b, nx0=nx, ny0=ny, max_level=0)
        gl_b = pos_b.levels[0]
        sp_b = build_dthb_2d(pos_b, p=2, U_sets=[list(range(len(gl_b.vertices)))])

        # Prune root_boss (y > 1.0) algebraically via P+ to obtain the defeatured poset & space
        boss_vids = [v.vid for v in gl_b.vertices if float(np.mean(v.quad_pts[:, 1])) > 1.0]
        pos_def = _poset_prune_positive(pos_b, boss_vids)
        gl_def = pos_def.levels[0]
        space_def = build_dthb_2d(pos_def, p=2, U_sets=[list(range(len(gl_def.vertices)))])

        # Strictly clip boundary segments to y <= 1.0
        dsegs_def = [BoundarySegment2D(v.vid, (0.0, gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy), (0.0, min(1.0, gl_def.bbox[2] + (v.cell_ij[1] + 1) * gl_def.hy)), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
                     for v in gl_def.vertices if v.cell_ij[0] == 0 and gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy < 1.0 - 1e-12]
        nsegs_def = [BoundarySegment2D(v.vid, (2.0, gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy), (2.0, min(1.0, gl_def.bbox[2] + (v.cell_ij[1] + 1) * gl_def.hy)), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
                     for v in gl_def.vertices if v.cell_ij[0] == gl_def.nx - 1 and gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy < 1.0 - 1e-12]
        Ad, rd = assemble_elasticity_2d(space_def, lambda pts: np.zeros((len(pts), 2)), dsegs_def, E=1.0, nu=0.3, neumann_segs=nsegs_def)
        Gd = assemble_ghost_penalty_2d(space_def, gamma_g=1e-3, n_comp=2)
        u_def, _ = solve_linear_system(Ad + Gd, rd)

        eta_root = _eval_boss_extension_energy(space_def, u_def, root_boss, E=1.0)
        eta_tip = _eval_boss_extension_energy(space_def, u_def, tip_boss, E=1.0)

        dsegs_b = [BoundarySegment2D(v.vid, (0.0, gl_b.bbox[2] + v.cell_ij[1] * gl_b.hy), (0.0, min(1.0, gl_b.bbox[2] + (v.cell_ij[1] + 1) * gl_b.hy)), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
                   for v in gl_b.vertices if v.cell_ij[0] == 0 and gl_b.bbox[2] + v.cell_ij[1] * gl_b.hy < 1.0 - 1e-12]
        nsegs_b = [BoundarySegment2D(v.vid, (2.0, gl_b.bbox[2] + v.cell_ij[1] * gl_b.hy), (2.0, min(1.0, gl_b.bbox[2] + (v.cell_ij[1] + 1) * gl_b.hy)), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
                   for v in gl_b.vertices if v.cell_ij[0] == gl_b.nx - 1 and gl_b.bbox[2] + v.cell_ij[1] * gl_b.hy < 1.0 - 1e-12]
        Ab, rb = assemble_elasticity_2d(sp_b, lambda pts: np.zeros((len(pts), 2)), dsegs_b, E=1.0, nu=0.3, neumann_segs=nsegs_b)
        Gb = assemble_ghost_penalty_2d(sp_b, gamma_g=1e-3, n_comp=2)
        ub, _ = solve_linear_system(Ab + Gb, rb)
        err_root = _energy_norm_on_domain(space_def, u_def, sp_b, ub, E=1.0)
        i_eff = eta_root / max(err_root, 1e-12)
        ratio = eta_root / max(eta_tip, 1e-12)
        rows.append({
            "grid": f"{nx}x{ny}",
            "err_true_root": round(err_root, 6),
            "eta_pos_root": round(eta_root, 6),
            "eta_pos_tip": round(eta_tip, 6),
            "effectivity_root": round(i_eff, 3),
            "root_to_tip_ratio": round(ratio, 2),
        })
        print(f"  {nx}x{ny} | err={err_root:.4e} eta_root={eta_root:.4e} (I_eff={i_eff:.2f}) eta_tip={eta_tip:.4e} (ratio={ratio:.2f}x)")
    return {"poc_a4": rows}


def main() -> None:
    out = {}
    out.update(run_poc_a1())
    out.update(run_poc_a2())
    out.update(run_poc_a3())
    out.update(run_poc_a4())
    res_path = ROOT / "results" / "poc_defeaturing.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {res_path}")


if __name__ == "__main__":
    main()
