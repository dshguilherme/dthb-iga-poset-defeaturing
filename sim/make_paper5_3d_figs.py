"""Generate publication-grade 3D figures for Paper 4B (paper5_defeaturing)."""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIG_DIR = ROOT / "paper5_defeaturing" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_3D = json.loads((ROOT / "results" / "poc_defeaturing_3d.json").read_text(encoding="utf-8"))


def _draw_box(ax, x0, x1, y0, y1, z0, z1, facecolor, edgecolor="#1e293b", alpha=0.32, lw=0.6, ls="-"):
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    faces = [
        [verts[0], verts[1], verts[2], verts[3]],
        [verts[4], verts[5], verts[6], verts[7]],
        [verts[0], verts[1], verts[5], verts[4]],
        [verts[2], verts[3], verts[7], verts[6]],
        [verts[1], verts[2], verts[6], verts[5]],
        [verts[4], verts[7], verts[3], verts[0]],
    ]
    poly = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, linestyles=ls, alpha=alpha)
    ax.add_collection3d(poly)


def make_fig5_3d_poset_ops() -> None:
    fig = plt.figure(figsize=(8.6, 3.3))
    ax0 = fig.add_subplot(121, projection="3d")
    ax1 = fig.add_subplot(122, projection="3d")

    for ax, healed in [(ax0, False), (ax1, True)]:
        # Base 3D plate [0,2]x[0,1]x[0,1]
        _draw_box(ax, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, facecolor="#dbeafe", edgecolor="#64748b", alpha=0.18, lw=0.7)
        # Planar structural slit y=0.5, x in [0,1.5], z in [0,1]
        slit = Poly3DCollection([[[0.0, 0.5, 0.0], [1.5, 0.5, 0.0], [1.5, 0.5, 1.0], [0.0, 0.5, 1.0]]],
                                facecolors="#ef4444", edgecolors="#991b1b", linewidths=1.3, alpha=0.58)
        ax.add_collection3d(slit)

        if not healed:
            # 3D protruding boss [1.0,1.5]x[0,0.5]x[1.0,1.25]
            _draw_box(ax, 1.0, 1.5, 0.0, 0.5, 1.0, 1.25, facecolor="#fed7aa", edgecolor="#c2410c", alpha=0.72, lw=1.0)
            # Cosmetic L=1 cavity [1.5,1.75]x[0,0.25]x[0.25,0.375]
            _draw_box(ax, 1.5, 1.75, 0.0, 0.25, 0.25, 0.375, facecolor="#f3e8ff", edgecolor="#7e22ce", alpha=0.75, lw=1.0, ls="--")
            ax.text2D(0.50, 0.89, "Amber: 3D boss  |  Purple: $L=1$ cavity\nRed: slit $y=0.5$ (CAD untouched)",
                      ha="center", transform=ax.transAxes, fontsize=6.7, color="#1e293b", fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))
            ax.set_title("(a) Raw 3D poset ($4{\\times}2{\\times}5$, $L=1$)")
        else:
            # Filled L=1 octant
            _draw_box(ax, 1.5, 1.75, 0.0, 0.25, 0.25, 0.375, facecolor="#86efac", edgecolor="#15803d", alpha=0.78, lw=1.0)
            ax.text2D(0.50, 0.89, "$\\mathcal{P}^+$ prunes boss ($1+8$ verts)  |  $\\mathcal{P}^-$ fills cavity\nSlit kept ($R_0=3.50, R_1=3.25$), PoU $2.22\\times 10^{-16}$",
                      ha="center", transform=ax.transAxes, fontsize=6.5, color="#14532d", fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#86efac", alpha=0.92))
            ax.set_title("(b) After $\\mathcal{P}^-\\circ\\mathcal{P}^+$ (algebraic edit)")

        ax.set_xlim(0, 2.0)
        ax.set_ylim(0, 1.0)
        ax.set_zlim(0, 1.35)
        ax.set_box_aspect((2.0, 1.0, 1.35))
        ax.view_init(elev=22, azim=-52)
        ax.set_xlabel("$x$", labelpad=1)
        ax.set_ylabel("$y$", labelpad=1)
        ax.set_zlabel("$z$", labelpad=1)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_3d_poset_ops.pdf")
    plt.close(fig)


def make_fig6_3d_stacked_slabs() -> None:
    # Solve the exact 3D stacked-slab problem (or build field magnitude from poc_defeaturing_3d)
    from sim.poc_defeaturing_3d import build_baffled_box_poset_3d, build_dthb_aniso_3d, _assemble_elasticity_3d, _gauss_1d

    poset_rest = build_baffled_box_poset_3d(
        bbox=(0.0, 2.0, 0.0, 1.0, 0.0, 1.0),
        baffles=[(1, 0.5, 0.0, 2.0, 0.0, 1.0)],
        nx0=4, ny0=2, nz0=2, max_level=1, quad_1d_n=3,
    )
    cx1, cy1, cz1, r1 = 0.25, 0.25, 0.25, 0.14
    for v1 in poset_rest.levels[1].vertices:
        mask = (np.abs(v1.quad_pts[:, 0] - cx1) <= r1) & (np.abs(v1.quad_pts[:, 1] - cy1) <= r1) & (np.abs(v1.quad_pts[:, 2] - cz1) <= r1)
        if np.any(mask):
            v1.quad_wts[mask] = 0.0
    gl0, gl1 = poset_rest.levels[0], poset_rest.levels[1]
    space_adapt = build_dthb_aniso_3d(poset_rest, px=2, py=2, pz=2, U_sets=[set(range(len(gl0.vertices))), set()])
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
    A_adapt, rhs_adapt = _assemble_elasticity_3d(space_adapt, d_faces, n_faces, E=1.0, nu=0.3)
    u_adapt = np.linalg.solve(A_adapt + 1e-12 * np.eye(len(rhs_adapt)), rhs_adapt)

    def _eval_mag(pts_arr, y_side):
        mags = np.zeros(len(pts_arr))
        for q_i, pt in enumerate(pts_arr):
            ci = min(gl1.nx - 1, max(0, int(pt[0] / gl1.hx)))
            cj = min(gl1.ny - 1, max(0, int(pt[1] / gl1.hy)))
            ck = min(gl1.nz - 1, max(0, int(pt[2] / gl1.hz)))
            vids = gl1.cell_to_verts[(ci, cj, ck)]
            vid = vids[0] if len(vids) == 1 else next((v for v in vids if (np.mean(gl1.vertices[v].quad_pts[:, 1]) < 0.5) == (y_side < 0.5)), vids[0])
            ids_q, [N0] = space_adapt.eval_on_vertex(vid, pt[None, :], max_deriv=0)
            u_q = np.array([float(N0[0] @ u_adapt[3 * ids_q + c]) for c in range(3)])
            mags[q_i] = float(np.linalg.norm(u_q))
        return mags

    fig = plt.figure(figsize=(8.6, 3.3))
    ax0 = fig.add_subplot(121, projection="3d")
    ax1 = fig.add_subplot(122, projection="3d")

    # Panel (a): Setup
    _draw_box(ax0, 0.0, 2.0, 0.0, 0.5, 0.0, 1.0, facecolor="#dbeafe", edgecolor="#1d4ed8", alpha=0.22, lw=0.7)
    _draw_box(ax0, 0.0, 2.0, 0.5, 1.0, 0.0, 1.0, facecolor="#f1f5f9", edgecolor="#64748b", alpha=0.16, lw=0.7)
    slit = Poly3DCollection([[[0.0, 0.5, 0.0], [2.0, 0.5, 0.0], [2.0, 0.5, 1.0], [0.0, 0.5, 1.0]]],
                            facecolors="#ef4444", edgecolors="#991b1b", linewidths=1.3, alpha=0.58)
    ax0.add_collection3d(slit)
    _draw_box(ax0, 0.25 - 0.14, 0.25 + 0.14, 0.25 - 0.14, 0.25 + 0.14, 0.25 - 0.14, 0.25 + 0.14,
              facecolor="#fca5a5", edgecolor="#dc2626", alpha=0.82, lw=1.0)
    _draw_box(ax0, 1.75 - 0.05, 1.75 + 0.05, 0.25 - 0.05, 0.25 + 0.05, 0.25 - 0.05, 0.25 + 0.05,
              facecolor="#cbd5e1", edgecolor="#334155", alpha=0.80, lw=0.9, ls="--")
    _draw_box(ax0, 0.25 - 0.14, 0.25 + 0.14, 0.75 - 0.14, 0.75 + 0.14, 0.25 - 0.14, 0.25 + 0.14,
              facecolor="#cbd5e1", edgecolor="#334155", alpha=0.72, lw=0.9, ls="--")
    for zz in [0.3, 0.7]:
        ax0.quiver(2.05, 0.25, zz, 0.0, 0.0, -0.25, color="#dc2626", lw=1.5, arrow_length_ratio=0.3)
    ax0.text2D(0.50, 0.89, "Slab A ($y<0.5$, loaded) vs Slab B ($y>0.5$, free)\n$F_1$ ($\\eta=0.180$) restored  |  $F_2$ ($0.011$), $F_3$ ($0.0$) kept off",
               ha="center", transform=ax0.transAxes, fontsize=6.5, color="#1e293b", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))
    ax0.set_xlim(0, 2.15)
    ax0.set_ylim(0, 1.0)
    ax0.set_zlim(0, 1.2)
    ax0.set_box_aspect((2.15, 1.0, 1.2))
    ax0.view_init(elev=22, azim=-52)
    ax0.set_xlabel("$x$", labelpad=1)
    ax0.set_ylabel("$y$", labelpad=1)
    ax0.set_zlabel("$z$", labelpad=1)
    ax0.set_title("(a) 3D stacked slabs & suppressed pockets")

    # Panel (b): Restored 3D |u_h| field on Slab A (y=0, z=1) and Slab B (y=1, z=1)
    nx_p, ny_p, nz_p = 12, 4, 6
    xs = np.linspace(0.02, 1.98, nx_p + 1)
    zs = np.linspace(0.02, 0.98, nz_p + 1)
    ys_a = np.linspace(0.02, 0.48, ny_p + 1)
    ys_b = np.linspace(0.52, 0.98, ny_p + 1)

    vmax = 0.0
    patches_data = []
    # Top z=1 face of Slab A and Slab B, plus front y=0 face of Slab A
    for y_arr, y_side in [(ys_a, 0.25), (ys_b, 0.75)]:
        for i in range(nx_p):
            for j in range(ny_p):
                quad = np.array([[xs[i], y_arr[j], 0.99], [xs[i + 1], y_arr[j], 0.99],
                                 [xs[i + 1], y_arr[j + 1], 0.99], [xs[i], y_arr[j + 1], 0.99]])
                val = float(np.mean(_eval_mag(quad, y_side)))
                vmax = max(vmax, val)
                patches_data.append((quad, val))
    for i in range(nx_p):
        for k in range(nz_p):
            quad = np.array([[xs[i], 0.01, zs[k]], [xs[i + 1], 0.01, zs[k]],
                             [xs[i + 1], 0.01, zs[k + 1]], [xs[i], 0.01, zs[k + 1]]])
            val = float(np.mean(_eval_mag(quad, 0.25)))
            vmax = max(vmax, val)
            patches_data.append((quad, val))

    cmap = plt.get_cmap("plasma")
    verts_list = [q for q, _ in patches_data]
    cols_list = [cmap(v / max(vmax, 1e-12)) for _, v in patches_data]
    ax1.add_collection3d(Poly3DCollection(verts_list, facecolors=cols_list, edgecolors="#334155", linewidths=0.25, alpha=0.92))
    # Red slit divider
    ax1.plot([0.0, 2.0], [0.5, 0.5], [1.0, 1.0], color="#dc2626", lw=2.2)

    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, fraction=0.032, pad=0.11, shrink=0.75)
    cbar.set_label("$|\\mathbf{u}_h|$")

    ax1.text2D(0.50, 0.89, "Slab A loaded  |  Slab B $= 0$ (zero cross-slit leak)\n432 vs 1,440 DOFs (70.0% saved)",
               ha="center", transform=ax1.transAxes, fontsize=6.5, color="#1e293b", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(0, 1.0)
    ax1.set_zlim(0, 1.2)
    ax1.set_box_aspect((2.0, 1.0, 1.2))
    ax1.view_init(elev=22, azim=-52)
    ax1.set_xlabel("$x$", labelpad=1)
    ax1.set_ylabel("$y$", labelpad=1)
    ax1.set_zlabel("$z$", labelpad=1)
    ax1.set_title("(b) Restored 3D displacement $|\\mathbf{u}_h|$ ($p=2$)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_3d_stacked_slabs.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig5_3d_poset_ops()
    print("Generated fig_3d_poset_ops.pdf")
    make_fig6_3d_stacked_slabs()
    print("Generated fig_3d_stacked_slabs.pdf")
