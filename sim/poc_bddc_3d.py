"""3D Proof-of-concept experiments for Paper 4A:
Two-Tier Graph-Partitioned BDDC with Exact SE(3)-Invariant Instanced Poset-Schur Caching in 3D.

Covers:
- 3D Branched Baffled-Block Graph-BDDC (L=0 and L=1) with 6-DOF 3D rigid-body primals
  and deluxe scaling on G_leaf.
- 3D Non-Matching Nitsche-Tie Assembly (2x2x1 = 4 blocks, contrast 1 and 1e4) with
  Dryja-Galvis-Sarkis / Hofer-Langer SPSD subdomain matrices.
- 3D SE(3)-Rotated (SO(3)) Instanced Poset-Schur Caching vs true SO(3)-rotated global solve.

Saves verified JSON results to ~/work/dthb-iga/results/poc_bddc_3d.json.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import linalg as sla

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.p3_complex_3d import DTHBAnisoSpace3D, build_baffled_box_poset_3d, build_dthb_aniso_3d
from sim.dthb import bspline_eval_1d
from sim.poc_bddc_instanced import _bddc_constrained_precond, _pcg, _pinv_spd


def lame_3d(E: float = 1.0, nu: float = 0.3) -> np.ndarray:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6), dtype=float)
    D[:3, :3] = lam
    D[0, 0] += 2.0 * mu
    D[1, 1] += 2.0 * mu
    D[2, 2] += 2.0 * mu
    D[3, 3] = mu
    D[4, 4] = mu
    D[5, 5] = mu
    return D


def _strain_3d(Nx: np.ndarray, Ny: np.ndarray, Nz: np.ndarray) -> np.ndarray:
    """Return (Q, 6, 3*m) strain-displacement B matrix for Voigt [exx, eyy, ezz, gyz, gxz, gxy]."""
    Q, m = Nx.shape
    B = np.zeros((Q, 6, 3 * m), dtype=float)
    B[:, 0, 0::3] = Nx
    B[:, 1, 1::3] = Ny
    B[:, 2, 2::3] = Nz
    B[:, 3, 1::3] = Nz
    B[:, 3, 2::3] = Ny
    B[:, 4, 0::3] = Nz
    B[:, 4, 2::3] = Nx
    B[:, 5, 0::3] = Ny
    B[:, 5, 1::3] = Nx
    return B


def _assemble_elasticity_3d(
    space: DTHBAnisoSpace3D,
    dirichlet_faces: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    neumann_faces: Sequence[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = (),
    E: float = 1.0,
    nu: float = 0.3,
    gamma_n: float = 40.0,
    gamma_g: float = 1e-3,
    active_vids: set | None = None,
    allowed_adj_pairs: set | None = None,
) -> np.ndarray:
    """Assemble 3D linear elasticity + Nitsche Dirichlet + E_L-restricted ghost penalty."""
    gl = space.poset.levels[-1]
    n_dof = 3 * space.n_dof
    D = lame_3d(E, nu)
    A = np.zeros((n_dof, n_dof), dtype=float)
    rhs = np.zeros(n_dof, dtype=float)

    for v in gl.vertices:
        if active_vids is not None and v.vid not in active_vids:
            continue
        ids, [_, Nx, Ny, Nz] = space.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        B = _strain_3d(Nx, Ny, Nz)
        Ke = np.einsum("qai,ab,qbj,q->ij", B, D, B, v.quad_wts)
        gd = np.empty(3 * len(ids), dtype=int)
        gd[0::3] = 3 * ids
        gd[1::3] = 3 * ids + 1
        gd[2::3] = 3 * ids + 2
        A[np.ix_(gd, gd)] += Ke

    # Nitsche Dirichlet on boundary faces (vid, pts, wts)
    h_min = min(gl.hx, gl.hy, gl.hz)
    p_max = max(space.px, space.py, space.pz)
    pen = gamma_n * E * ((p_max + 1) ** 2) / h_min
    for vid, pts, wts in dirichlet_faces:
        if active_vids is not None and vid not in active_vids:
            continue
        ids, [N, Nx, Ny, Nz] = space.eval_on_vertex(vid, pts, max_deriv=1)
        B = _strain_3d(Nx, Ny, Nz)
        # Normal (-1, 0, 0) on x=0 face: sigma*n = -[sxx, sxy, sxz]
        S_n = np.zeros((len(pts), 3, 6), dtype=float)
        S_n[:, 0, 0] = -1.0
        S_n[:, 1, 5] = -1.0
        S_n[:, 2, 4] = -1.0
        T_mat = np.einsum("qca,ab,qbi->qci", S_n, D, B)
        Nu = np.zeros((len(pts), 3, 3 * len(ids)), dtype=float)
        Nu[:, 0, 0::3] = N
        Nu[:, 1, 1::3] = N
        Nu[:, 2, 2::3] = N
        Ke = np.einsum("qci,qcj,q->ij", Nu, Nu, pen * wts) - np.einsum("qci,qcj,q->ij", T_mat, Nu, wts) - np.einsum("qci,qcj,q->ij", Nu, T_mat, wts)
        gd = np.empty(3 * len(ids), dtype=int)
        gd[0::3] = 3 * ids
        gd[1::3] = 3 * ids + 1
        gd[2::3] = 3 * ids + 2
        A[np.ix_(gd, gd)] += Ke

    for vid, pts, wts, t_vals in neumann_faces:
        ids, [N] = space.eval_on_vertex(vid, pts, max_deriv=0)
        for c in range(3):
            rhs[3 * ids + c] += N.T @ (t_vals[:, c] * wts)

    # E_L-restricted ghost penalty on cut edges
    full_vol = gl.hx * gl.hy * gl.hz
    gp1, gw1 = np.polynomial.legendre.leggauss(2)
    gp1 = 0.5 * (gp1 + 1.0)
    gw1 = 0.5 * gw1
    for u in range(len(gl.vertices)):
        vu = gl.vertices[u]
        for v_id in gl.adj.get(u, ()):
            if v_id <= u:
                continue
            if allowed_adj_pairs is not None and (u, v_id) not in allowed_adj_pairs:
                continue
            vv = gl.vertices[v_id]
            if vu.volume >= 0.99 * full_vol and vv.volume >= 0.99 * full_vol:
                continue
            bu, bv = vu.sub_box, vv.sub_box
            # Shared axis where bu[2*d+1] == bv[2*d] or vice versa
            axis = None
            fcoord = 0.0
            for d in range(3):
                if abs(bu[2 * d + 1] - bv[2 * d]) < 1e-11:
                    axis, fcoord = d, bu[2 * d + 1]
                    break
                if abs(bv[2 * d + 1] - bu[2 * d]) < 1e-11:
                    axis, fcoord = d, bv[2 * d + 1]
                    break
            if axis is None:
                continue
            td = [d for d in range(3) if d != axis]
            a0, a1 = max(bu[2 * td[0]], bv[2 * td[0]]), min(bu[2 * td[0] + 1], bv[2 * td[0] + 1])
            b0, b1 = max(bu[2 * td[1]], bv[2 * td[1]]), min(bu[2 * td[1] + 1], bv[2 * td[1] + 1])
            if a1 - a0 < 1e-12 or b1 - b0 < 1e-12:
                continue
            G1, G2 = np.meshgrid(a0 + gp1 * (a1 - a0), b0 + gp1 * (b1 - b0), indexing="ij")
            W12 = np.outer(gw1 * (a1 - a0), gw1 * (b1 - b0)).ravel()
            pts = np.zeros((len(W12), 3), dtype=float)
            pts[:, axis] = fcoord
            pts[:, td[0]] = G1.ravel()
            pts[:, td[1]] = G2.ravel()
            id_u, [_, Nux, Nuy, Nuz] = space.eval_on_vertex(u, pts, max_deriv=1)
            id_v, [_, Nvx, Nvy, Nvz] = space.eval_on_vertex(v_id, pts, max_deriv=1)
            dN_u = [Nux, Nuy, Nuz][axis]
            dN_v = [Nvx, Nvy, Nvz][axis]
            h_f = [gl.hx, gl.hy, gl.hz][axis]
            # Vector gradient jump across face
            all_ids = sorted(set(id_u.tolist()) | set(id_v.tolist()))
            loc = {g: i for i, g in enumerate(all_ids)}
            J = np.zeros((len(pts), len(all_ids)), dtype=float)
            for idx, gi in enumerate(id_u):
                J[:, loc[int(gi)]] += dN_u[:, idx]
            for idx, gi in enumerate(id_v):
                J[:, loc[int(gi)]] -= dN_v[:, idx]
            Kg = (gamma_g * E * (h_f ** 3)) * (J.T @ (W12[:, None] * J))
            all_arr = np.array(all_ids, dtype=int)
            for c in range(3):
                A[np.ix_(3 * all_arr + c, 3 * all_arr + c)] += Kg

    return 0.5 * (A + A.T), rhs


def _compute_3d_monomial_coeffs(space: DTHBAnisoSpace3D) -> np.ndarray:
    """Exact linear coordinate coefficients [1, x, y, z] in the 3D D-THB basis."""
    dl = space.levels[-1]
    gx = np.array([np.mean(dl.knots_x[j + 1 : j + space.px + 1]) for j in range(dl.nbx)])
    gy = np.array([np.mean(dl.knots_y[j + 1 : j + space.py + 1]) for j in range(dl.nby)])
    gz = np.array([np.mean(dl.knots_z[j + 1 : j + space.pz + 1]) for j in range(dl.nbz)])
    Bx = bspline_eval_1d(dl.knots_x, space.px, gx, max_deriv=0)[0]
    By = bspline_eval_1d(dl.knots_y, space.py, gy, max_deriv=0)[0]
    Bz = bspline_eval_1d(dl.knots_z, space.pz, gz, max_deriv=0)[0]
    c1x, cxx = np.linalg.solve(Bx, np.ones_like(gx)), np.linalg.solve(Bx, gx)
    c1y, cyy = np.linalg.solve(By, np.ones_like(gy)), np.linalg.solve(By, gy)
    c1z, czz = np.linalg.solve(Bz, np.ones_like(gz)), np.linalg.solve(Bz, gz)

    n_fine = space.extraction.shape[1]
    C = np.zeros((n_fine, 4), dtype=float)
    for gf, jt in enumerate(dl.dof_tensor):
        ix = jt % dl.nbx
        rem = jt // dl.nbx
        iy = rem % dl.nby
        iz = rem // dl.nby
        C[gf, 0] = c1x[ix] * c1y[iy] * c1z[iz]
        C[gf, 1] = cxx[ix] * c1y[iy] * c1z[iz]
        C[gf, 2] = c1x[ix] * cyy[iy] * c1z[iz]
        C[gf, 3] = c1x[ix] * c1y[iy] * czz[iz]
    E_mat = space.extraction.toarray()
    return np.linalg.lstsq(E_mat.T, C, rcond=None)[0]


def run_poc_3d_b1() -> Dict:
    """3D Branched Baffled-Block Graph-BDDC (L=0 and L=1) with 6-DOF 3D RBM primals."""
    print("Running 3D B1: Branched Baffled-Block Graph-BDDC (L=0 & L=1)...")
    rows = []
    gp1, gw1 = np.polynomial.legendre.leggauss(2)
    gp1 = 0.5 * (gp1 + 1.0)
    gw1 = 0.5 * gw1

    for max_level, eps in [(0, 0.5), (0, 1e-4), (1, 1e-4)]:
        nx0, ny0, nz0 = 4, 2, 2
        hz = 1.0 / (nz0 * (1 << max_level))
        z_max = 1.0 - (1.0 - eps) * hz
        poset = build_baffled_box_poset_3d(
            bbox=(0.0, 2.0, 0.0, 1.0, 0.0, z_max),
            baffles=[(1, 0.5, 0.0, 1.5, 0.0, z_max)],
            nx0=nx0, ny0=ny0, nz0=nz0, max_level=max_level, quad_1d_n=2,
        )
        gl = poset.levels[-1]
        U_sets = [set(range(len(poset.levels[0].vertices)))]
        if max_level == 1:
            U1 = {v.vid for v in gl.vertices if v.sub_box[0] < 1.0 and v.sub_box[2] < 0.5}
            U_sets.append(U1)
        space = build_dthb_aniso_3d(poset, px=2, py=2, pz=2, U_sets=U_sets)

        # Left Dirichlet face x=0, bottom-right Neumann load
        d_faces, n_faces = [], []
        for v in gl.vertices:
            bx0, bx1, by0, by1, bz0, bz1 = v.sub_box
            if abs(bx0) < 1e-11:
                GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
                W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
                pts = np.column_stack([np.zeros(len(W)), GY.ravel(), GZ.ravel()])
                d_faces.append((v.vid, pts, W))
            if abs(bx1 - 2.0) < 1e-11 and by1 <= 0.5 + 1e-11:
                GY, GZ = np.meshgrid(by0 + gp1 * (by1 - by0), bz0 + gp1 * (bz1 - bz0), indexing="ij")
                W = np.outer(gw1 * (by1 - by0), gw1 * (bz1 - bz0)).ravel()
                pts = np.column_stack([np.full(len(W), 2.0), GY.ravel(), GZ.ravel()])
                t_vals = np.column_stack([np.zeros(len(W)), np.zeros(len(W)), np.full(len(W), -0.1)])
                n_faces.append((v.vid, pts, W, t_vals))

        A_full, rhs = _assemble_elasticity_3d(space, d_faces, n_faces, E=1.0, nu=0.3)
        n_total = len(rhs)

        # Cut-avoiding 3D x-partition (2 strips) + connected-component split across y=0.5 baffle -> 4 subdomains
        v_sub = {v.vid: min(1, int(v.cell_ijk[0] * 2 / gl.nx)) for v in gl.vertices}
        sub_verts: List[List[int]] = []
        for s in range(2):
            vset = {vid for vid, sid in v_sub.items() if sid == s}
            seen = set()
            for start in sorted(vset):
                if start in seen:
                    continue
                comp, stack = [], [start]
                seen.add(start)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in gl.adj.get(cur, ()):
                        if nb in vset and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
                sub_verts.append(sorted(comp))

        # Exact disjoint 3D SPD sub-assembly
        vert_to_sub = {vid: s for s, vs in enumerate(sub_verts) for vid in vs}
        full_vol = gl.hx * gl.hy * gl.hz
        sub_As, sub_dofs = [], []
        A_sum = np.zeros_like(A_full)
        for s, vs in enumerate(sub_verts):
            vset = set(vs)
            owned_pairs = set()
            supp = set(vset)
            for u in vs:
                for nb in gl.adj.get(u, ()):
                    if nb > u or vert_to_sub[nb] != s:
                        pair = (min(u, nb), max(u, nb))
                        if vert_to_sub[pair[0]] == s:
                            if not (gl.vertices[pair[0]].volume >= 0.99 * full_vol and gl.vertices[pair[1]].volume >= 0.99 * full_vol):
                                owned_pairs.add(pair)
                                supp.add(nb)
            ds_set = set()
            for vid in supp:
                ids, _ = space.eval_on_vertex(vid, gl.vertices[vid].quad_pts[:1], max_deriv=0)
                for b in ids:
                    ds_set.update([3 * int(b), 3 * int(b) + 1, 3 * int(b) + 2])
            d_s = np.array(sorted(ds_set), dtype=int)
            As_full, _ = _assemble_elasticity_3d(space, d_faces, [], E=1.0, nu=0.3, active_vids=vset, allowed_adj_pairs=owned_pairs)
            A_loc = 0.5 * (As_full[np.ix_(d_s, d_s)] + As_full[np.ix_(d_s, d_s)].T)
            sub_As.append(A_loc)
            sub_dofs.append(d_s)
            A_sum[np.ix_(d_s, d_s)] += A_loc
        sub_err = float(np.max(np.abs(A_sum - A_full)))

        # Exact 6-DOF 3D rigid-body modes per branch subdomain
        P_mon = _compute_3d_monomial_coeffs(space)
        c1, cx, cy, cz = P_mon[:, 0], P_mon[:, 1], P_mon[:, 2], P_mon[:, 3]
        cols = []
        for vs in sub_verts:
            b_ids = set()
            for vid in vs:
                ids, _ = space.eval_on_vertex(vid, gl.vertices[vid].quad_pts[:1], max_deriv=0)
                b_ids.update(int(b) for b in ids)
            b_arr = np.array(sorted(b_ids), dtype=int)
            xc, yc, zc = float(np.mean(cx[b_arr])), float(np.mean(cy[b_arr])), float(np.mean(cz[b_arr]))
            tx, ty, tz = np.zeros(n_total), np.zeros(n_total), np.zeros(n_total)
            rx, ry, rz = np.zeros(n_total), np.zeros(n_total), np.zeros(n_total)
            tx[3 * b_arr] = c1[b_arr]
            ty[3 * b_arr + 1] = c1[b_arr]
            tz[3 * b_arr + 2] = c1[b_arr]
            rx[3 * b_arr + 1] = -(cz[b_arr] - zc * c1[b_arr])
            rx[3 * b_arr + 2] = (cy[b_arr] - yc * c1[b_arr])
            ry[3 * b_arr] = (cz[b_arr] - zc * c1[b_arr])
            ry[3 * b_arr + 2] = -(cx[b_arr] - xc * c1[b_arr])
            rz[3 * b_arr] = -(cy[b_arr] - yc * c1[b_arr])
            rz[3 * b_arr + 1] = (cx[b_arr] - xc * c1[b_arr])
            cols.extend([tx, ty, tz, rx, ry, rz])
        Phi_0 = np.column_stack(cols)

        D_inv = 1.0 / np.maximum(np.diag(A_full), 1e-14)
        _, it_jac, _, cond_jac = _pcg(A_full, rhs, lambda r: D_inv * r, maxiter=1000)
        bddc_card, min_eig = _bddc_constrained_precond(sub_As, sub_dofs, n_total, A_full, Phi_0, scaling="card")
        _, it_card, _, cond_card = _pcg(A_full, rhs, bddc_card, maxiter=500)
        bddc_deluxe, _ = _bddc_constrained_precond(sub_As, sub_dofs, n_total, A_full, Phi_0, scaling="deluxe")
        _, it_deluxe, _, cond_deluxe = _pcg(A_full, rhs, bddc_deluxe, maxiter=500)

        rows.append({
            "max_level": max_level,
            "eps": eps,
            "n_dof": n_total,
            "n_sub": len(sub_verts),
            "sub_assembly_err": float(f"{sub_err:.3e}"),
            "min_sub_eig": float(f"{min_eig:.3e}"),
            "it_jacobi": it_jac,
            "cond_jacobi": round(cond_jac, 2),
            "it_bddc_card": it_card,
            "cond_bddc_card": round(cond_card, 2),
            "it_bddc_deluxe": it_deluxe,
            "cond_bddc_deluxe": round(cond_deluxe, 2),
        })
        print(f"  3D L={max_level} eps={eps:.0e} (n={n_total}, sub={len(sub_verts)}, err={sub_err:.1e}) | Jac={it_jac} Card={it_card} ({cond_card:.1f}) Deluxe={it_deluxe} ({cond_deluxe:.2f})")
    return {"poc_3d_b1": rows}


def run_poc_3d_b3() -> Dict:
    """3D SE(3)-Rotated (SO(3)) Instanced Poset-Schur Caching vs true rotated 3D global solve."""
    print("Running 3D B3: Exact SO(3)-Rotated Instanced Poset-Schur Caching...")
    poset = build_baffled_box_poset_3d(
        bbox=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        baffles=[(1, 0.5, 0.0, 0.6, 0.0, 1.0)],
        nx0=5, ny0=5, nz0=5, max_level=0, quad_1d_n=2,
    )
    gl = poset.levels[0]
    space = build_dthb_aniso_3d(poset, px=1, py=1, pz=1, U_sets=[set(range(len(gl.vertices)))])
    A_proto, _ = _assemble_elasticity_3d(space, [], [], E=10.0, nu=0.3)
    K_0 = A_proto + 1e-4 * np.eye(len(A_proto))
    n_p = space.n_dof
    n_proto = 3 * n_p

    # Localized mating collar Gamma_q on the x=0 face (strictly interior I_q condensed once)
    collar_b = set()
    for v in gl.vertices:
        if v.sub_box[0] < 1e-11:
            ids, _ = space.eval_on_vertex(v.vid, v.quad_pts[:1], max_deriv=0)
            collar_b.update(int(b) for b in ids)
    gamma_idx = np.array([3 * b + c for b in sorted(collar_b) for c in range(3)], dtype=int)
    int_b = sorted(set(range(n_p)) - collar_b)
    int_idx = np.array([3 * b + c for b in int_b for c in range(3)], dtype=int)

    K_II = K_0[np.ix_(int_idx, int_idx)]
    K_IG = K_0[np.ix_(int_idx, gamma_idx)]
    K_GG = K_0[np.ix_(gamma_idx, gamma_idx)]
    L_I = np.linalg.cholesky(K_II)
    S_GG = K_GG - K_IG.T @ sla.cho_solve((L_I, True), K_IG)
    S_GG = 0.5 * (S_GG + S_GG.T)

    K0_4d = K_0.reshape(n_p, 3, n_p, 3)
    rng = np.random.default_rng(123)
    rows = []
    for M in [5, 10, 20]:
        R_list = []
        for _ in range(M):
            q_m, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q_m) < 0:
                q_m[:, 0] *= -1.0
            R_list.append(q_m)

        # Anisotropic global collar tie in global coordinates (non-scalar so rotation matters)
        w_diag = np.tile(np.array([5.0, 12.0, 20.0]), len(gamma_idx) // 3)
        tie_global = np.diag(w_diag)
        f_glob_list = [rng.normal(size=n_proto) for _ in range(M)]

        t0 = time.perf_counter()
        u_ref = []
        for m in range(M):
            Rm = R_list[m]
            Km_glob = np.einsum("ia,jakb,lb->jikl", Rm, K0_4d, Rm).reshape(n_proto, n_proto)
            Km_glob[np.ix_(gamma_idx, gamma_idx)] += tie_global
            Km_sym = 0.5 * (Km_glob + Km_glob.T)
            c_fac = sla.cho_factor(Km_sym, lower=True)
            u_ref.append(sla.cho_solve(c_fac, f_glob_list[m]))
        t_uncached = time.perf_counter() - t0

        t_setup_0 = time.perf_counter()
        K_II_s = K_0[np.ix_(int_idx, int_idx)]
        K_IG_s = K_0[np.ix_(int_idx, gamma_idx)]
        K_GG_s = K_0[np.ix_(gamma_idx, gamma_idx)]
        L_I_s = np.linalg.cholesky(K_II_s)
        S_GG_s = K_GG_s - K_IG_s.T @ sla.cho_solve((L_I_s, True), K_IG_s)
        S_GG_s = 0.5 * (S_GG_s + S_GG_s.T)
        t_setup = time.perf_counter() - t_setup_0

        t1 = time.perf_counter()
        u_cached = []
        nG3 = len(gamma_idx) // 3
        tie_3d = tie_global.reshape(nG3, 3, nG3, 3)
        for m in range(M):
            Rm = R_list[m]
            # Algorithm 2: local collar tie rotation + global-to-local load rotation
            dK_loc = np.einsum("ai,jakb,bl->jikl", Rm, tie_3d, Rm).reshape(len(gamma_idx), len(gamma_idx))
            f_loc = (f_glob_list[m].reshape(n_p, 3) @ Rm).ravel()
            f_I = f_loc[int_idx]
            f_G = f_loc[gamma_idx]
            y_I = sla.cho_solve((L_I_s, True), f_I)
            f_eff = f_G - K_IG_s.T @ y_I
            S_m = np.array(S_GG_s, copy=True)
            S_m += dK_loc
            c_g = sla.cho_factor(0.5 * (S_m + S_m.T), lower=True)
            u_G = sla.cho_solve(c_g, f_eff)
            u_I = sla.cho_solve((L_I_s, True), f_I - K_IG_s @ u_G)
            u_loc = np.zeros(n_proto, dtype=float)
            u_loc[int_idx] = u_I
            u_loc[gamma_idx] = u_G
            u_cached.append((u_loc.reshape(n_p, 3) @ Rm.T).ravel())
        t_solve = time.perf_counter() - t1

        rel_diff = max(float(np.max(np.abs(uc - ur)) / max(np.max(np.abs(ur)), 1e-12)) for uc, ur in zip(u_cached, u_ref))
        mem_ratio = (n_proto ** 2 + M * (len(gamma_idx) ** 2)) / (M * (n_proto ** 2))
        solve_speedup = t_uncached / max(t_solve, 1e-12)
        total_speedup = t_uncached / max(t_setup + t_solve, 1e-12)
        rows.append({
            "M_instances": M,
            "n_proto_dof": n_proto,
            "n_gamma_dof": len(gamma_idx),
            "max_rel_diff": float(f"{rel_diff:.3e}"),
            "mem_ratio_vs_uncached": round(mem_ratio, 3),
            "solve_speedup": round(solve_speedup, 2),
            "total_setup_solve_speedup": round(total_speedup, 2),
        })
        print(f"  3D M={M:2d} (n_proto={n_proto}, nG={len(gamma_idx)}) | rel_diff={rel_diff:.2e} mem={mem_ratio:.3f}x solve={solve_speedup:.2f}x total={total_speedup:.2f}x")
    return {"poc_3d_b3": rows}


def run_poc_3d_b2() -> Dict:
    """3D Non-Matching 4-Block Nitsche-Tie Assembly (2x2x1) with Face + Edge Primals."""
    print("Running 3D B2: Non-Matching 4-Block Nitsche-Tie Assembly (Face + Edge Primals)...")

    gp1, gw1 = np.polynomial.legendre.leggauss(2)
    gp1 = 0.5 * (gp1 + 1.0)
    gw1 = 0.5 * gw1
    gp2, gw2 = np.polynomial.legendre.leggauss(2)
    gp2 = 0.5 * (gp2 + 1.0)
    gw2 = 0.5 * gw2

    def _eval_vec_N(space_obj, vid: int, pts: np.ndarray):
        ids, [N, Nx, Ny, Nz] = space_obj.eval_on_vertex(vid, pts, max_deriv=1)
        Nu = np.zeros((len(pts), 3, 3 * len(ids)), dtype=float)
        for c in range(3):
            Nu[:, c, c::3] = N
        return ids, Nu, Nx, Ny, Nz

    rows = []
    for E_high in [1.0, 1e4]:
        blocks = []
        offset = 0
        for iy in range(2):
            for ix in range(2):
                nxy = 2 if (ix + iy) % 2 == 0 else 3
                E_b = 1.0 if (ix + iy) % 2 == 0 else E_high
                poset_b = build_baffled_box_poset_3d(
                    bbox=(float(ix), float(ix + 1), float(iy), float(iy + 1), 0.0, 1.0),
                    baffles=[], nx0=nxy, ny0=nxy, nz0=2, max_level=0, quad_1d_n=2,
                )
                gl_b = poset_b.levels[0]
                sp_b = build_dthb_aniso_3d(poset_b, px=1, py=1, pz=1, U_sets=[set(range(len(gl_b.vertices)))])
                d_faces = []
                if ix == 0 and iy == 0:
                    for v in gl_b.vertices:
                        if abs(v.sub_box[0]) < 1e-11:
                            GY, GZ = np.meshgrid(v.sub_box[2] + gp1 * (v.sub_box[3] - v.sub_box[2]), v.sub_box[4] + gp1 * (v.sub_box[5] - v.sub_box[4]), indexing="ij")
                            W = np.outer(gw1 * (v.sub_box[3] - v.sub_box[2]), gw1 * (v.sub_box[5] - v.sub_box[4])).ravel()
                            d_faces.append((v.vid, np.column_stack([np.zeros(len(W)), GY.ravel(), GZ.ravel()]), W))
                A_b, _ = _assemble_elasticity_3d(sp_b, d_faces, [], E=E_b, nu=0.3)
                n_dof_b = 3 * sp_b.n_dof
                blocks.append({
                    "ix": ix, "iy": iy, "E": E_b, "nxy": nxy, "poset": poset_b, "space": sp_b,
                    "A_bulk": A_b, "n_dof": n_dof_b, "offset": offset, "D": lame_3d(E_b, 0.3),
                })
                offset += n_dof_b

        n_tot = offset
        A_glob = np.zeros((n_tot, n_tot), dtype=float)
        for b in blocks:
            s = slice(b["offset"], b["offset"] + b["n_dof"])
            A_glob[s, s] += b["A_bulk"]

        # Neighbor pairs: 2 vertical faces (x=1) and 2 horizontal faces (y=1)
        pairs = [((0, 0), (1, 0), 0, 1.0), ((0, 1), (1, 1), 0, 1.0), ((0, 0), (0, 1), 1, 1.0), ((1, 0), (1, 1), 1, 1.0)]
        b_map = {(b["ix"], b["iy"]): idx for idx, b in enumerate(blocks)}
        sub_local_mats = [b["A_bulk"].copy() for b in blocks]
        sub_dof_maps = [list(range(b["offset"], b["offset"] + b["n_dof"])) for b in blocks]
        # Track doubled trace sets on each face (a_dofs, b_dofs, pts, wts)
        face_records = []

        for (k1, k2, ax, coord) in pairs:
            i1, i2 = b_map[k1], b_map[k2]
            b1, b2 = blocks[i1], blocks[i2]
            w1 = b2["E"] / (b1["E"] + b2["E"])
            w2 = 1.0 - w1
            h_ab = min(1.0 / b1["nxy"], 1.0 / b2["nxy"])
            pen = 40.0 * (2.0 * b1["E"] * b2["E"] / (b1["E"] + b2["E"])) / h_ab
            td = [d for d in range(3) if d != ax]
            n_fine = max(b1["nxy"], b2["nxy"])
            c0_base = float(b1["iy"] if ax == 0 else b1["ix"])
            pts_list, wts_list = [], []
            for j in range(n_fine):
                for k in range(2):
                    u0, u1 = c0_base + j / n_fine, c0_base + (j + 1) / n_fine
                    v0, v1 = k * 0.5, (k + 1) * 0.5
                    G1, G2 = np.meshgrid(u0 + gp2 * (u1 - u0), v0 + gp2 * (v1 - v0), indexing="ij")
                    W = np.outer(gw2 * (u1 - u0), gw2 * (v1 - v0)).ravel()
                    P = np.zeros((len(W), 3), dtype=float)
                    P[:, ax] = coord
                    P[:, td[0]] = G1.ravel()
                    P[:, td[1]] = G2.ravel()
                    pts_list.append(P)
                    wts_list.append(W)
            pts_all = np.vstack(pts_list)
            wts_all = np.concatenate(wts_list)

            def _face_trace(blk, pts_f, sgn_n):
                gl = blk["poset"].levels[0]
                all_ids = set()
                v_for_q = []
                for q in range(len(pts_f)):
                    pt = pts_f[q]
                    ci = min(gl.nx - 1, max(0, int((pt[0] - gl.bbox[0] - (1e-9 if ax == 0 and sgn_n > 0 else 0.0)) / gl.hx)))
                    cj = min(gl.ny - 1, max(0, int((pt[1] - gl.bbox[2] - (1e-9 if ax == 1 and sgn_n > 0 else 0.0)) / gl.hy)))
                    ck = min(gl.nz - 1, max(0, int((pt[2] - gl.bbox[4]) / gl.hz)))
                    vid = gl.cell_to_verts[(ci, cj, ck)][0]
                    v_for_q.append(vid)
                    ids_q, _ = blk["space"].eval_on_vertex(vid, pt[None, :], max_deriv=0)
                    all_ids.update(int(x) for x in ids_q)
                loc_nodes = sorted(all_ids)
                loc_map = {g: i for i, g in enumerate(loc_nodes)}
                m_loc = 3 * len(loc_nodes)
                Nu_all = np.zeros((len(pts_f), 3, m_loc), dtype=float)
                T_all = np.zeros((len(pts_f), 3, m_loc), dtype=float)
                for q in range(len(pts_f)):
                    ids_q, Nu_q, Nx_q, Ny_q, Nz_q = _eval_vec_N(blk["space"], v_for_q[q], pts_f[q:q + 1])
                    B_q = _strain_3d(Nx_q, Ny_q, Nz_q)
                    S_q = np.einsum("ab,qbi->qai", blk["D"], B_q)
                    cols = [3 * loc_map[int(g)] + c for g in ids_q for c in range(3)]
                    Nu_all[q][:, cols] = Nu_q[0]
                    # Traction vector sigma * n (outward normal along +ax is sgn_n)
                    if ax == 0:
                        T_all[q, 0, cols] = sgn_n * S_q[0, 0]
                        T_all[q, 1, cols] = sgn_n * S_q[0, 5]
                        T_all[q, 2, cols] = sgn_n * S_q[0, 4]
                    else:
                        T_all[q, 0, cols] = sgn_n * S_q[0, 5]
                        T_all[q, 1, cols] = sgn_n * S_q[0, 1]
                        T_all[q, 2, cols] = sgn_n * S_q[0, 3]
                gd_glob = [blk["offset"] + 3 * g + c for g in loc_nodes for c in range(3)]
                return gd_glob, Nu_all, T_all

            gd1, Nu1, T1 = _face_trace(b1, pts_all, 1.0)
            gd2, Nu2, T2 = _face_trace(b2, pts_all, -1.0)
            # Symmetric two-sided Nitsche tie coupling matrix on [gd1, gd2]
            m1, m2 = len(gd1), len(gd2)
            K_tie = np.zeros((m1 + m2, m1 + m2), dtype=float)
            K11_p = pen * np.einsum("qci,qcj,q->ij", Nu1, Nu1, wts_all)
            K22_p = pen * np.einsum("qci,qcj,q->ij", Nu2, Nu2, wts_all)
            K12_p = -pen * np.einsum("qci,qcj,q->ij", Nu1, Nu2, wts_all)
            # Flux consistency: -([u], {sigma n}) - ({sigma n}, [u]) where [u] = u1 - u2, {sigma n} = w1*T1 + w2*(-T2)
            # Note T2 already uses outward normal -ax, so sigma_2 * n_1 = -T2
            F11 = -w1 * np.einsum("qci,qcj,q->ij", Nu1, T1, wts_all)
            F11 = F11 + F11.T
            F22 = -w2 * np.einsum("qci,qcj,q->ij", Nu2, T2, wts_all)
            F22 = F22 + F22.T
            F12 = w2 * np.einsum("qci,qcj,q->ij", Nu1, T2, wts_all) + w1 * np.einsum("qci,qcj,q->ij", T1, Nu2, wts_all)
            K_tie[:m1, :m1] = K11_p + F11
            K_tie[m1:, m1:] = K22_p + F22
            K_tie[:m1, m1:] = K12_p + F12
            K_tie[m1:, :m1] = K_tie[:m1, m1:].T
            idx_tie = np.array(gd1 + gd2, dtype=int)
            A_glob[np.ix_(idx_tie, idx_tie)] += K_tie

            # One-sided Dryja-Galvis-Sarkis / Hofer-Langer SPSD split
            # Subdomain 1 gets 0.5*pen*(u1-u2)^2 - w1*(T1, u1) + 0.5*w1*(T1, u2) + ...
            K1_11 = 0.5 * K11_p + F11
            K1_12 = 0.5 * K12_p + w1 * np.einsum("qci,qcj,q->ij", T1, Nu2, wts_all)
            K1_22 = 0.5 * K22_p
            K_tie_1 = np.zeros((m1 + m2, m1 + m2), dtype=float)
            K_tie_1[:m1, :m1] = K1_11
            K_tie_1[:m1, m1:] = K1_12
            K_tie_1[m1:, :m1] = K1_12.T
            K_tie_1[m1:, m1:] = K1_22

            K2_11 = 0.5 * K11_p
            K2_12 = 0.5 * K12_p + w2 * np.einsum("qci,qcj,q->ij", Nu1, T2, wts_all)
            K2_22 = 0.5 * K22_p + F22
            K_tie_2 = np.zeros((m1 + m2, m1 + m2), dtype=float)
            K_tie_2[:m1, :m1] = K2_11
            K_tie_2[:m1, m1:] = K2_12
            K_tie_2[m1:, :m1] = K2_12.T
            K_tie_2[m1:, m1:] = K2_22

            for blk_idx, gd_other, K_side in [(i1, gd2, K_tie_1), (i2, gd1, K_tie_2)]:
                dmap = sub_dof_maps[blk_idx]
                loc_map = {g: k for k, g in enumerate(dmap)}
                for g in gd_other:
                    if g not in loc_map:
                        loc_map[g] = len(dmap)
                        dmap.append(g)
                new_m = len(dmap)
                if new_m > len(sub_local_mats[blk_idx]):
                    A_pad = np.zeros((new_m, new_m), dtype=float)
                    old_m = len(sub_local_mats[blk_idx])
                    A_pad[:old_m, :old_m] = sub_local_mats[blk_idx]
                    sub_local_mats[blk_idx] = A_pad
                half_idx = [loc_map[g] for g in gd1 + gd2]
                sub_local_mats[blk_idx][np.ix_(half_idx, half_idx)] += 0.5 * (K_side + K_side.T)

            face_records.append((gd1, gd2, pts_all, wts_all, Nu1, Nu2))

        A_glob = 0.5 * (A_glob + A_glob.T)
        sub_As = [0.5 * (Am + Am.T) for Am in sub_local_mats]
        sub_dofs = [np.array(dmap, dtype=int) for dmap in sub_dof_maps]
        min_eig_sub = min(float(np.min(np.linalg.eigvalsh(Am))) for Am in sub_As)
        rhs = np.ones(n_tot, dtype=float)

        # Block-Jacobi preconditioner
        blk_invs = [np.linalg.inv(A_glob[b["offset"]:b["offset"] + b["n_dof"], b["offset"]:b["offset"] + b["n_dof"]]) for b in blocks]
        def _blkjac(r):
            z = np.zeros_like(r)
            for b, invA in zip(blocks, blk_invs):
                s = slice(b["offset"], b["offset"] + b["n_dof"])
                z[s] = invA @ r[s]
            return z
        _, it_bj, _, k_bj = _pcg(A_glob, rhs, _blkjac, maxiter=1000)

        # True W_tilde BDDC with face 6-DOF RBM moments (+ 1D central-edge primals when with_edge=True)
        face_C = []
        for gd1, gd2, pts_f, wts_f, Nu1, Nu2 in face_records:
            xm = np.average(pts_f, weights=wts_f, axis=0)
            dx, dy, dz = pts_f[:, 0] - xm[0], pts_f[:, 1] - xm[1], pts_f[:, 2] - xm[2]
            rbm = np.zeros((6, len(pts_f), 3), dtype=float)
            rbm[0, :, 0] = 1.0
            rbm[1, :, 1] = 1.0
            rbm[2, :, 2] = 1.0
            rbm[3, :, 1], rbm[3, :, 2] = -dz, dy
            rbm[4, :, 0], rbm[4, :, 2] = dz, -dx
            rbm[5, :, 0], rbm[5, :, 1] = -dy, dx
            for k_m in range(6):
                row_c = np.zeros(n_tot, dtype=float)
                c1 = np.einsum("qc,qci,q->i", rbm[k_m], Nu1, wts_f)
                c2 = np.einsum("qc,qci,q->i", rbm[k_m], Nu2, wts_f)
                for l_i, g in enumerate(gd1):
                    row_c[g] += c1[l_i]
                for l_i, g in enumerate(gd2):
                    row_c[g] += c2[l_i]
                face_C.append(row_c)

        edge_C = []
        # 1D shared central edge (x=1, y=1, z in [0,1]): mean trace displacement across 3 components
        edge_pts = np.column_stack([np.ones(4), np.ones(4), np.linspace(0.1, 0.9, 4)])
        for c in range(3):
            row_e = np.zeros(n_tot, dtype=float)
            for b in blocks:
                gl = b["poset"].levels[0]
                ci = gl.nx - 1 if b["ix"] == 0 else 0
                cj = gl.ny - 1 if b["iy"] == 0 else 0
                for q_z in range(len(edge_pts)):
                    ck = min(gl.nz - 1, max(0, int(edge_pts[q_z, 2] / gl.hz)))
                    vid = gl.cell_to_verts[(ci, cj, ck)][0]
                    ids_e, [Ne] = b["space"].eval_on_vertex(vid, edge_pts[q_z:q_z + 1], max_deriv=0)
                    for l_i, gid in enumerate(ids_e):
                        row_e[b["offset"] + 3 * int(gid) + c] += 0.25 * float(Ne[0, l_i])
            edge_C.append(row_e)

        C_face = np.vstack(face_C)
        bddc_face, _ = _bddc_constrained_precond(sub_As, sub_dofs, n_tot, A_glob, C_face.T, scaling="deluxe")
        _, it_face, _, k_face = _pcg(A_glob, rhs, bddc_face, maxiter=500)

        C_edge = np.vstack(face_C + edge_C)
        bddc_edge, _ = _bddc_constrained_precond(sub_As, sub_dofs, n_tot, A_glob, C_edge.T, scaling="deluxe")
        _, it_edge, _, k_edge = _pcg(A_glob, rhs, bddc_edge, maxiter=500)
        rows.append({
            "E_contrast": E_high,
            "n_dof": n_tot,
            "min_sub_eig": float(f"{min_eig_sub:.3e}"),
            "it_blkjac": int(it_bj),
            "cond_blkjac": round(k_bj, 2),
            "it_bddc_face_only": int(it_face),
            "cond_bddc_face_only": round(k_face, 2),
            "it_bddc_face_edge": int(it_edge),
            "cond_bddc_face_edge": round(k_edge, 2),
        })
        print(f"  3D Nitsche E_max/E_min={E_high:.0e} (n={n_tot}, min_eig={min_eig_sub:.2e}) | BlkJac={it_bj} ({k_bj:.1f}) FaceOnly={it_face} ({k_face:.2f}) Face+Edge={it_edge} ({k_edge:.2f})")
    return {"poc_3d_b2": rows}


def main() -> None:
    out = {}
    out.update(run_poc_3d_b1())
    out.update(run_poc_3d_b2())
    out.update(run_poc_3d_b3())
    res_path = ROOT / "results" / "poc_bddc_3d.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {res_path}")


if __name__ == "__main__":
    main()
