"""3D Proof-of-concept experiments for Paper 4B:
Certified Poset-Space Defeaturing and Non-Bleeding Adaptive Restoration in 3D.

Covers:
- 3D L=1 Poset Operators P+ (positive boss pruning) and P- (algebraic negative cavity
  quotienting with empty-cell filling), commutativity q_0 o pi_0 == pi_tilde_0 o q_1
  and P+ o P- == P- o P+, and 3D baffle slit guard.
- 3D Stacked-Slab Non-Bleeding Joint Dorfler Adaptive Restoration across a 3D baffle
  y=0.5 with 3D surface traction residuals eta_def,- and 3D H^1 continuation eta_def,+.

Saves verified JSON results to ~/work/dthb-iga/results/poc_defeaturing_3d.json.
"""

from __future__ import annotations

from collections import deque
import dataclasses
import json
import math
import pathlib
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.exact_graph import CellVertex3D, GraphPoset3D, LevelGraph3D, _gauss_1d
from sim.p3_complex_3d import DTHBAnisoSpace3D, build_baffled_box_poset_3d, build_dthb_aniso_3d
from sim.poc_bddc_3d import _assemble_elasticity_3d, lame_3d


def _bfs_dist_3d(gl: LevelGraph3D, v_start: int, v_goal: int, max_hops: int = 16) -> int:
    if v_start == v_goal:
        return 0
    visited = {v_start: 0}
    q = deque([v_start])
    while q:
        cur = q.popleft()
        d = visited[cur]
        if d >= max_hops:
            continue
        for nb in gl.adj.get(cur, ()):
            if nb == v_goal:
                return d + 1
            if nb not in visited:
                visited[nb] = d + 1
                q.append(nb)
    return 999


def _poset_prune_positive_3d(poset: GraphPoset3D, prune_base_vids: Sequence[int]) -> GraphPoset3D:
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
        new_verts, new_c2v = [], {}
        for idx, v in enumerate(keep):
            new_verts.append(dataclasses.replace(v, vid=idx))
            new_c2v.setdefault(v.cell_ijk, []).append(idx)
        new_adj = {i: [] for i in range(len(new_verts))}
        for u_old, nbrs in gl.adj.items():
            if u_old in vmap:
                new_adj[vmap[u_old]] = [vmap[nb] for nb in nbrs if nb in vmap]
        new_levels.append(LevelGraph3D(gl.level, gl.nx, gl.ny, gl.nz, gl.hx, gl.hy, gl.hz, gl.bbox, new_verts, new_c2v, new_adj))

    new_pi, new_ch = [], []
    for l in range(len(new_levels) - 1):
        p_map = [-1] * len(new_levels[l + 1].vertices)
        c_map: List[List[int]] = [[] for _ in new_levels[l].vertices]
        for old_cvid, new_cvid in vid_maps[l + 1].items():
            new_pvid = vid_maps[l][poset.pi[l][old_cvid]]
            p_map[new_cvid] = new_pvid
            c_map[new_pvid].append(new_cvid)
        new_pi.append(p_map)
        new_ch.append(c_map)
    return GraphPoset3D(levels=new_levels, pi=new_pi, children_of=new_ch)


def _box_gauss_quad_3d(box: Tuple[float, float, float, float, float, float], n: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    x0, x1, y0, y1, z0, z1 = box
    gp, gw = _gauss_1d(n)
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    GX, GY, GZ = np.meshgrid(x0 + gp * dx, y0 + gp * dy, z0 + gp * dz, indexing="ij")
    WX, WY, WZ = np.meshgrid(gw * dx, gw * dy, gw * dz, indexing="ij")
    return np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()]), (WX * WY * WZ).ravel()


def _poset_quotient_negative_3d(poset: GraphPoset3D, cluster_cells_l0: set) -> Tuple[GraphPoset3D, bool]:
    """Algebraically apply 3D negative quotienting P- on cluster_cells_l0 (filling empty V_l(K) cells)."""
    new_levels: List[LevelGraph3D] = []
    q_maps: List[Dict[int, int]] = []
    for l, gl in enumerate(poset.levels):
        sc = 1 << l
        cluster_l = {(i * sc + di, j * sc + dj, k * sc + dk) for (i, j, k) in cluster_cells_l0 for di in range(sc) for dj in range(sc) for dk in range(sc)}
        new_verts: List[CellVertex3D] = []
        new_c2v: Dict[Tuple[int, int, int], List[int]] = {}
        q_l: Dict[int, int] = {}

        for ck in range(gl.nz):
            for cj in range(gl.ny):
                for ci in range(gl.nx):
                    cands = gl.cell_to_verts.get((ci, cj, ck), [])
                    if (ci, cj, ck) in cluster_l:
                        box = (gl.bbox[0] + ci * gl.hx, gl.bbox[0] + (ci + 1) * gl.hx,
                               gl.bbox[2] + cj * gl.hy, gl.bbox[2] + (cj + 1) * gl.hy,
                               gl.bbox[4] + ck * gl.hz, gl.bbox[4] + (ck + 1) * gl.hz)
                        q_pts, q_wts = _box_gauss_quad_3d(box, n=2)
                        nvid = len(new_verts)
                        new_verts.append(CellVertex3D(
                            vid=nvid, level=l, cell_ijk=(ci, cj, ck), box=box, sub_box=box,
                            volume=gl.hx * gl.hy * gl.hz, quad_pts=q_pts, quad_wts=q_wts,
                        ))
                        new_c2v[(ci, cj, ck)] = [nvid]
                        for old_vid in cands:
                            q_l[old_vid] = nvid
                    elif cands:
                        new_c2v[(ci, cj, ck)] = []
                        for old_vid in cands:
                            nvid = len(new_verts)
                            new_verts.append(dataclasses.replace(gl.vertices[old_vid], vid=nvid))
                            new_c2v[(ci, cj, ck)].append(nvid)
                            q_l[old_vid] = nvid

        new_adj: Dict[int, List[int]] = {v.vid: [] for v in new_verts}
        for u_old, nbrs in gl.adj.items():
            cu = gl.vertices[u_old].cell_ijk
            if cu in cluster_l:
                continue
            for v_old in nbrs:
                cv = gl.vertices[v_old].cell_ijk
                if cv not in cluster_l:
                    nu, nv = q_l[u_old], q_l[v_old]
                    if nv not in new_adj[nu]:
                        new_adj[nu].append(nv)

        for (ci, cj, ck), vids in new_c2v.items():
            for di, dj, dk in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                nbr_cell = (ci + di, cj + dj, ck + dk)
                if nbr_cell not in new_c2v:
                    continue
                if (ci, cj, ck) in cluster_l or nbr_cell in cluster_l:
                    u_vid = vids[0]
                    for v_vid in new_c2v[nbr_cell]:
                        if v_vid not in new_adj[u_vid]:
                            new_adj[u_vid].append(v_vid)
                        if u_vid not in new_adj[v_vid]:
                            new_adj[v_vid].append(u_vid)

        new_levels.append(LevelGraph3D(gl.level, gl.nx, gl.ny, gl.nz, gl.hx, gl.hy, gl.hz, gl.bbox, new_verts, new_c2v, new_adj))
        q_maps.append(q_l)

    new_pi, new_ch = [], []
    for l in range(len(new_levels) - 1):
        cluster_l = {(i * (1 << l) + di, j * (1 << l) + dj, k * (1 << l) + dk)
                     for (i, j, k) in cluster_cells_l0 for di in range(1 << l) for dj in range(1 << l) for dk in range(1 << l)}
        gl_fine, gl_coarse = new_levels[l + 1], new_levels[l]
        inv_q_fine = {nv: ov for ov, nv in q_maps[l + 1].items()}
        pi_l = []
        ch_l: List[List[int]] = [[] for _ in gl_coarse.vertices]
        for v_f in gl_fine.vertices:
            pc = (v_f.cell_ijk[0] // 2, v_f.cell_ijk[1] // 2, v_f.cell_ijk[2] // 2)
            if pc in cluster_l:
                pvid = gl_coarse.cell_to_verts[pc][0]
            else:
                ov = inv_q_fine[v_f.vid]
                pvid = q_maps[l][poset.pi[l][ov]]
            pi_l.append(pvid)
            ch_l[pvid].append(v_f.vid)
        new_pi.append(pi_l)
        new_ch.append(ch_l)

    poset_q = GraphPoset3D(levels=new_levels, pi=new_pi, children_of=new_ch)
    comm_ok = all(q_maps[0][poset.pi[0][v1]] == poset_q.pi[0][q_maps[1][v1]] for v1 in range(len(poset.levels[1].vertices)))
    return poset_q, comm_ok


def run_poc_3d_a1() -> Dict:
    """3D L=1 Poset Operators (P+ and P-), commutativity, empty-cell filling, and 3D baffle slit guard."""
    print("Running 3D A1: L=1 Poset Operators (P+/P-), Commutativity & 3D Baffle Slit Guard...")
    # 3D plate [0,2]x[0,1]x[0,1] + pendant boss [1.0,1.5]x[0.0,0.5]x[1.0,1.25] + baffle y=0.5 (x<=1.5)
    # + cosmetic cavity erasing L1 cell (6, 0, 2) inside L0 cell (3, 0, 1)
    poset_base = build_baffled_box_poset_3d(
        bbox=(0.0, 2.0, 0.0, 1.0, 0.0, 1.25),
        baffles=[(1, 0.5, 0.0, 1.5, 0.0, 1.0)],
        nx0=4, ny0=2, nz0=5, max_level=1, quad_1d_n=2,
    )
    # Remove cells outside plate+boss (z > 1.0 except boss cell (2, 0, 4)) and remove cavity L1 cell (6, 0, 2)
    drop0 = [v.vid for v in poset_base.levels[0].vertices if v.cell_ijk[2] == 4 and v.cell_ijk[:2] != (2, 0)]
    poset_raw = _poset_prune_positive_3d(poset_base, drop0)
    # Erase L1 cell (6, 0, 2) inside L0 cell (3, 0, 1) to simulate 3D cavity
    gl1_raw = poset_raw.levels[1]
    keep1 = [v for v in gl1_raw.vertices if v.cell_ijk != (6, 0, 2)]
    vmap1 = {v.vid: i for i, v in enumerate(keep1)}
    new_verts1 = [dataclasses.replace(v, vid=i) for i, v in enumerate(keep1)]
    new_c2v1 = {}
    for nv in new_verts1:
        new_c2v1.setdefault(nv.cell_ijk, []).append(nv.vid)
    new_adj1 = {v.vid: [vmap1[nb] for nb in gl1_raw.adj.get(old_v.vid, ()) if nb in vmap1] for v, old_v in zip(new_verts1, keep1)}
    poset_raw.levels[1] = LevelGraph3D(1, gl1_raw.nx, gl1_raw.ny, gl1_raw.nz, gl1_raw.hx, gl1_raw.hy, gl1_raw.hz, gl1_raw.bbox, new_verts1, new_c2v1, new_adj1)
    poset_raw.pi[0] = [poset_raw.pi[0][ov.vid] for ov in keep1]
    poset_raw.children_of[0] = [[vmap1[c] for c in ch if c in vmap1] for ch in poset_raw.children_of[0]]

    gl0, gl1 = poset_raw.levels[0], poset_raw.levels[1]
    slit_radius_l0 = _bfs_dist_3d(gl0, gl0.cell_to_verts[(0, 0, 0)][0], gl0.cell_to_verts[(0, 1, 0)][0]) * gl0.hx
    slit_radius_l1 = _bfs_dist_3d(gl1, gl1.cell_to_verts[(0, 1, 0)][0], gl1.cell_to_verts[(0, 2, 0)][0]) * gl1.hx

    # Path 1: P+ then P-
    boss_v0 = gl0.cell_to_verts[(2, 0, 4)]
    poset_pp = _poset_prune_positive_3d(poset_raw, boss_v0)
    poset_pm1, comm_pm1 = _poset_quotient_negative_3d(poset_pp, {(3, 0, 1)})

    # Path 2: P- then P+
    poset_m_only, comm_m_only = _poset_quotient_negative_3d(poset_raw, {(3, 0, 1)})
    boss_vm = poset_m_only.levels[0].cell_to_verts[(2, 0, 4)]
    poset_pm2 = _poset_prune_positive_3d(poset_m_only, boss_vm)
    comm_order = (
        len(poset_pm1.levels[0].vertices) == len(poset_pm2.levels[0].vertices)
        and len(poset_pm1.levels[1].vertices) == len(poset_pm2.levels[1].vertices)
        and poset_pm1.pi[0] == poset_pm2.pi[0]
    )

    U0 = set(range(len(poset_pm1.levels[0].vertices)))
    U1 = {v.vid for v in poset_pm1.levels[1].vertices if v.cell_ijk[0] < 4}
    space_def = build_dthb_aniso_3d(poset_pm1, px=1, py=1, pz=1, U_sets=[U0, U1])
    pou_err = 0.0
    for v in poset_pm1.levels[1].vertices:
        _, [N] = space_def.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        pou_err = max(pou_err, float(np.max(np.abs(np.sum(N, axis=1) - 1.0))))

    filled_v1 = len(poset_pm1.levels[1].vertices) - len(poset_pp.levels[1].vertices)
    print(f"  3D Slit R0={slit_radius_l0:.2f}, R1={slit_radius_l1:.2f} | filled_v1={filled_v1}, P+oP-==P-oP+: {comm_order}, PoU_err={pou_err:.2e}")
    return {
        "poc_3d_a1": {
            "slit_radius_l0": round(slit_radius_l0, 3),
            "slit_radius_l1": round(slit_radius_l1, 3),
            "p_plus_pruned_v0": len(poset_raw.levels[0].vertices) - len(poset_pp.levels[0].vertices),
            "p_plus_pruned_v1": len(poset_raw.levels[1].vertices) - len(poset_pp.levels[1].vertices),
            "p_minus_filled_v1": filled_v1,
            "commutativity_p_minus": comm_pm1 and comm_m_only,
            "commutativity_p_plus_p_minus": comm_order,
            "pou_error_l1": pou_err,
        }
    }


def run_poc_3d_a3() -> Dict:
    """3D Stacked-Slab Non-Bleeding Joint Dorfler Adaptive Restoration across y=0.5 baffle."""
    print("Running 3D A3: Non-Bleeding Joint Dorfler Restoration on 3D Stacked Slabs...")
    poset = build_baffled_box_poset_3d(
        bbox=(0.0, 2.0, 0.0, 1.0, 0.0, 1.0),
        baffles=[(1, 0.5, 0.0, 2.0, 0.0, 1.0)],
        nx0=4, ny0=2, nz0=2, max_level=1, quad_1d_n=3,
    )
    gl0, gl1 = poset.levels[0], poset.levels[1]
    space0 = build_dthb_aniso_3d(poset, px=2, py=2, pz=2, U_sets=[set(range(len(gl0.vertices))), set()])

    gp1, gw1 = _gauss_1d(3)
    d_faces, n_faces = [], []
    for v in gl1.vertices:
        bx0, bx1, by0, by1, bz0, bz1 = v.sub_box
        if abs(bx0) < 1e-11:
            GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
            W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
            d_faces.append((v.vid, np.column_stack([np.zeros(len(W)), GY.ravel(), GZ.ravel()]), W))
        if abs(bx1 - 2.0) < 1e-11 and by1 <= 0.5 + 1e-11:
            GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
            W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
            t_vals = np.column_stack([np.zeros(len(W)), np.zeros(len(W)), np.full(len(W), -0.1)])
            n_faces.append((v.vid, np.column_stack([np.full(len(W), 2.0), GY.ravel(), GZ.ravel()]), W, t_vals))

    A0, rhs0 = _assemble_elasticity_3d(space0, d_faces, n_faces, E=1.0, nu=0.3)
    u0 = np.linalg.solve(A0 + 1e-12 * np.eye(len(rhs0)), rhs0)

    # Evaluate 3D defeaturing estimator eta_def,- on 3 suppressed 3D pocket features (F1 Slab A root, F2 Slab A tip, F3 Slab B root)
    E_mod = 1.0
    gamma_n_val = 40.0
    D = lame_3d(E_mod, 0.3)
    diam_omega = math.sqrt(2.0 ** 2 + 1.0 ** 2 + 1.0 ** 2)
    from sim.poc_bddc_3d import _strain_3d

    def _eval_stress(space_obj, u_vec, vid_l1: int, pts: np.ndarray) -> np.ndarray:
        ids, [_, Nx, Ny, Nz] = space_obj.eval_on_vertex(vid_l1, pts, max_deriv=1)
        B = _strain_3d(Nx, Ny, Nz)
        gd = np.empty(3 * len(ids), dtype=int)
        gd[0::3], gd[1::3], gd[2::3] = 3 * ids, 3 * ids + 1, 3 * ids + 2
        return np.einsum("ab,qbi,i->qa", D, B, u_vec[gd])

    def _traction(sig: np.ndarray, ax: int, sgn: float) -> np.ndarray:
        t_vec = np.zeros((len(sig), 3))
        if ax == 0:
            t_vec[:, 0], t_vec[:, 1], t_vec[:, 2] = sgn * sig[:, 0], sgn * sig[:, 5], sgn * sig[:, 4]
        elif ax == 1:
            t_vec[:, 0], t_vec[:, 1], t_vec[:, 2] = sgn * sig[:, 5], sgn * sig[:, 1], sgn * sig[:, 3]
        else:
            t_vec[:, 0], t_vec[:, 1], t_vec[:, 2] = sgn * sig[:, 4], sgn * sig[:, 3], sgn * sig[:, 2]
        return t_vec

    def _find_l1_vid(pt: np.ndarray, cy_side: float) -> int:
        ci = min(gl1.nx - 1, max(0, int(pt[0] / gl1.hx)))
        cj = min(gl1.ny - 1, max(0, int(pt[1] / gl1.hy)))
        ck = min(gl1.nz - 1, max(0, int(pt[2] / gl1.hz)))
        vids = gl1.cell_to_verts[(ci, cj, ck)]
        if len(vids) == 1:
            return vids[0]
        return next((vid for vid in vids if (np.mean(gl1.vertices[vid].quad_pts[:, 1]) < 0.5) == (cy_side < 0.5)), vids[0])

    def eval_3d_pocket_eta(cx: float, cy: float, cz: float, r: float) -> float:
        sum_t = np.zeros(3)
        sum_w = 0.0
        t_list = []
        for ax, sgn, coord in [(0, -1, cx - r), (0, 1, cx + r), (1, -1, cy - r), (1, 1, cy + r), (2, -1, cz - r), (2, 1, cz + r)]:
            td = [d for d in range(3) if d != ax]
            c_m = [cx, cy, cz]
            G1, G2 = np.meshgrid(c_m[td[0]] - r + 2 * r * gp1, c_m[td[1]] - r + 2 * r * gp1, indexing="ij")
            W = np.outer(2 * r * gw1, 2 * r * gw1).ravel()
            pts = np.zeros((len(W), 3))
            pts[:, ax] = coord
            pts[:, td[0]] = G1.ravel()
            pts[:, td[1]] = G2.ravel()
            t_vec = np.zeros((len(W), 3))
            for q_i in range(len(W)):
                vid_q = _find_l1_vid(pts[q_i], cy)
                sig_q = _eval_stress(space0, u0, vid_q, pts[q_i:q_i + 1])
                t_vec[q_i] = _traction(sig_q, ax, sgn)[0]
            sum_t += np.sum(t_vec * W[:, None], axis=0)
            sum_w += float(np.sum(W))
            t_list.append((t_vec, W))
        t_mean = sum_t / max(sum_w, 1e-14)
        l2_mean = sum_w * float(np.sum(t_mean ** 2))
        l2_osc = sum(float(np.sum(np.sum((tv - t_mean[None, :]) ** 2, axis=1) * W)) for tv, W in t_list)
        h_f = math.sqrt(sum_w)
        c_log = 1.0 + abs(math.log(max(h_f / diam_omega, 1e-12)))
        return math.sqrt((1.0 / E_mod) * (h_f * c_log * l2_mean + h_f * l2_osc))

    f1_box = (0.25, 0.25, 0.25, 0.14)
    f2_box = (1.75, 0.25, 0.25, 0.05)
    f3_box = (0.25, 0.75, 0.25, 0.14)
    eta_F1 = eval_3d_pocket_eta(*f1_box)
    eta_F2 = eval_3d_pocket_eta(*f2_box)
    eta_F3 = eval_3d_pocket_eta(*f3_box)

    # Active L0 leaf discretization indicator Eq. (4): face traction jumps + exterior BC residuals
    leaf_etas = {}
    h_v0 = gl0.hx
    for v0 in gl0.vertices:
        eta_sq = 0.0
        # Inter-element face traction jumps across gl0.adj
        for nb0 in gl0.adj.get(v0.vid, ()):
            vnb = gl0.vertices[nb0]
            ax = next(d for d in range(3) if v0.cell_ijk[d] != vnb.cell_ijk[d])
            sgn = 1.0 if vnb.cell_ijk[ax] > v0.cell_ijk[ax] else -1.0
            coord = v0.sub_box[2 * ax + (1 if sgn > 0 else 0)]
            td = [d for d in range(3) if d != ax]
            b0, b1 = v0.sub_box[2 * td[0]], v0.sub_box[2 * td[0] + 1]
            c0, c1 = v0.sub_box[2 * td[1]], v0.sub_box[2 * td[1] + 1]
            G1, G2 = np.meshgrid(b0 + gp1 * (b1 - b0), c0 + gp1 * (c1 - c0), indexing="ij")
            W = np.outer(gw1 * (b1 - b0), gw1 * (c1 - c0)).ravel()
            pts = np.zeros((len(W), 3))
            pts[:, ax] = coord
            pts[:, td[0]] = G1.ravel()
            pts[:, td[1]] = G2.ravel()
            cy_v0 = 0.5 * (v0.sub_box[2] + v0.sub_box[3])
            cy_nb = 0.5 * (vnb.sub_box[2] + vnb.sub_box[3])
            jump_sq = 0.0
            for q_i in range(len(W)):
                vid_a = _find_l1_vid(pts[q_i] - np.eye(3)[ax] * (1e-9 * sgn), cy_v0)
                vid_b = _find_l1_vid(pts[q_i] + np.eye(3)[ax] * (1e-9 * sgn), cy_nb)
                ta = _traction(_eval_stress(space0, u0, vid_a, pts[q_i:q_i + 1]), ax, sgn)[0]
                tb = _traction(_eval_stress(space0, u0, vid_b, pts[q_i:q_i + 1]), ax, sgn)[0]
                jump_sq += float(np.sum((ta - tb) ** 2)) * float(W[q_i])
            eta_sq += (h_v0 / (2.0 * E_mod)) * jump_sq
        # Exterior Dirichlet (x=0) & Neumann (x=2) boundary residuals
        bx0, bx1, by0, by1, bz0, bz1 = v0.sub_box
        cy_v0 = 0.5 * (by0 + by1)
        if abs(bx0) < 1e-11:
            GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
            W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
            pts = np.column_stack([np.zeros(len(W)), GY.ravel(), GZ.ravel()])
            for q_i in range(len(W)):
                vid_q = _find_l1_vid(pts[q_i], cy_v0)
                ids_q, [N0] = space0.eval_on_vertex(vid_q, pts[q_i:q_i + 1], max_deriv=0)
                u_q = np.array([float(N0[0] @ u0[3 * ids_q + c]) for c in range(3)])
                eta_sq += (gamma_n_val * E_mod / h_v0) * float(np.sum(u_q ** 2)) * float(W[q_i])
        if abs(bx1 - 2.0) < 1e-11:
            GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
            W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
            pts = np.column_stack([np.full(len(W), 2.0), GY.ravel(), GZ.ravel()])
            t_target = np.array([0.0, 0.0, -0.1]) if cy_v0 < 0.5 else np.zeros(3)
            for q_i in range(len(W)):
                vid_q = _find_l1_vid(pts[q_i], cy_v0)
                t_q = _traction(_eval_stress(space0, u0, vid_q, pts[q_i:q_i + 1]), 0, 1.0)[0]
                eta_sq += (h_v0 / E_mod) * float(np.sum((t_q - t_target) ** 2)) * float(W[q_i])
        leaf_etas[v0.vid] = math.sqrt(max(eta_sq, 0.0))

    items = [("F1_A_root", eta_F1), ("F2_A_tip", eta_F2), ("F3_B_root", eta_F3)] + [(f"leaf:{k}", v) for k, v in leaf_etas.items()]
    items.sort(key=lambda kv: -kv[1])
    tot_sq = sum(v * v for _, v in items)
    marked_feats, marked_gl0 = [], []
    acc = 0.0
    for k, v in items:
        if k.startswith("leaf:"):
            marked_gl0.append(int(k.split(":", 1)[1]))
        else:
            marked_feats.append(k)
        acc += v * v
        if acc >= 0.85 * tot_sq:
            break

    # Restore marked features in poset_rest by clipping quadrature weights inside marked cutouts and solve restored 3D system
    feat_boxes = {"F1_A_root": f1_box, "F2_A_tip": f2_box, "F3_B_root": f3_box}
    poset_rest = build_baffled_box_poset_3d(
        bbox=(0.0, 2.0, 0.0, 1.0, 0.0, 1.0),
        baffles=[(1, 0.5, 0.0, 2.0, 0.0, 1.0)],
        nx0=4, ny0=2, nz0=2, max_level=1, quad_1d_n=3,
    )
    for fname in marked_feats:
        cx, cy, cz, r = feat_boxes[fname]
        for v1 in poset_rest.levels[1].vertices:
            mask = (np.abs(v1.quad_pts[:, 0] - cx) <= r) & (np.abs(v1.quad_pts[:, 1] - cy) <= r) & (np.abs(v1.quad_pts[:, 2] - cz) <= r)
            if np.any(mask):
                v1.quad_wts[mask] = 0.0

    U1_marked = {cid for vid0 in marked_gl0 for cid in poset_rest.children_of[0][vid0]}
    space_adapt = build_dthb_aniso_3d(poset_rest, px=2, py=2, pz=2, U_sets=[set(range(len(poset_rest.levels[0].vertices))), U1_marked])
    space_unif = build_dthb_aniso_3d(poset_rest, px=2, py=2, pz=2, U_sets=[set(range(len(poset_rest.levels[0].vertices))), set(range(len(poset_rest.levels[1].vertices)))])
    A_adapt, rhs_adapt = _assemble_elasticity_3d(space_adapt, d_faces, n_faces, E=E_mod, nu=0.3)
    u_adapt = np.linalg.solve(A_adapt + 1e-12 * np.eye(len(rhs_adapt)), rhs_adapt)
    adapt_sol_norm = float(np.linalg.norm(u_adapt))

    slab_B_refined = sum(1 for cid in U1_marked if poset_rest.levels[1].vertices[cid].sub_box[2] >= 0.5)
    dof_adapt = 3 * space_adapt.n_dof
    dof_unif = 3 * space_unif.n_dof
    savings = 100.0 * (1.0 - dof_adapt / dof_unif)

    print(f"  3D etas: F1={eta_F1:.4f}, F2={eta_F2:.4f}, F3={eta_F3:.4f} | marked_feats={marked_feats} gl0={len(marked_gl0)} gl1={len(U1_marked)}")
    print(f"  3D DOFs: adapt={dof_adapt} vs unif={dof_unif} ({savings:.1f}% savings), Slab B refined={slab_B_refined}, ||u_adapt||={adapt_sol_norm:.4f}")
    return {
        "poc_3d_a3": {
            "eta_F1_A_root": round(eta_F1, 6),
            "eta_F2_A_tip": round(eta_F2, 6),
            "eta_F3_B_root": round(eta_F3, 6),
            "marked_features": marked_feats,
            "n_marked_gl0_leaves": len(marked_gl0),
            "n_marked_gl1_leaves": len(U1_marked),
            "dof_vec_adapt": dof_adapt,
            "dof_vec_unif": dof_unif,
            "dof_savings_pct": round(savings, 1),
            "slab_B_refined_verts": slab_B_refined,
        }
    }


def main() -> None:
    out = {}
    out.update(run_poc_3d_a1())
    out.update(run_poc_3d_a3())
    res_path = ROOT / "results" / "poc_defeaturing_3d.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {res_path}")


if __name__ == "__main__":
    main()
