"""Generate publication-grade figures for Paper 4B (paper5_defeaturing/figs/).

Reads archived JSON results from results/poc_defeaturing.json and runs fast
representative solves (2D D-THB) to plot actual setups, poset graphs,
displacement fields, adaptive meshes, and effectivity curves.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import NullFormatter
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.dthb import build_dthb_2d
from sim.exact_graph import Domain2D, build_graph_poset_2d
from sim.stabilization import (
    BoundarySegment2D,
    assemble_elasticity_2d,
    assemble_ghost_penalty_2d,
    solve_linear_system,
)
from sim.poc_defeaturing import (
    _eval_defeaturing_eta_neg,
    _eval_disc_leaf_indicators,
    _poset_prune_positive,
    _poset_quotient_negative,
)

FIG_DIR = ROOT / "paper5_defeaturing" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def _eval_field_on_grid(space, u: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """Evaluate |u| on a sampling grid (masking outside domain)."""
    gl = space.poset.levels[-1]
    X, Y = np.meshgrid(xs, ys)
    U_mag = np.full_like(X, np.nan, dtype=float)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ci = min(gl.nx - 1, max(0, int((x - gl.bbox[0]) / gl.hx)))
            cj = min(gl.ny - 1, max(0, int((y - gl.bbox[2]) / gl.hy)))
            for vid in gl.cell_to_verts.get((ci, cj), []):
                v = gl.vertices[vid]
                inside = False
                for poly in v.polys:
                    n = len(poly)
                    j = n - 1
                    c = False
                    for i in range(n):
                        xi, yi = poly[i]
                        xj, yj = poly[j]
                        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi):
                            c = not c
                        j = i
                    if c:
                        inside = True
                        break
                if inside:
                    ids, [N] = space.eval_on_vertex(vid, np.array([[x, y]]), max_deriv=0)
                    ux = float((N @ u[2 * ids])[0])
                    uy = float((N @ u[2 * ids + 1])[0])
                    U_mag[iy, ix] = np.hypot(ux, uy)
                    break
    return X, Y, U_mag


def make_fig1_poset_operators() -> None:
    """Fig 1: Multilevel L=1 Poset Operators P+ and P- on untouched CAD."""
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
    gl0 = poset_raw.levels[0]
    boss_vids_0 = gl0.cell_to_verts.get((6, 4), [])
    poset_pp = _poset_prune_positive(poset_raw, boss_vids_0)
    poset_pm, _ = _poset_quotient_negative(poset_pp, {(6, 1)})

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.45), sharey=True)
    panels = [
        (axes[0], poset_raw, "(a) Raw poset $(G_\\ell, \\pi_\\ell)$"),
        (axes[1], poset_pp, "(b) After $\\mathcal{P}^+$ (boss pruned)"),
        (axes[2], poset_pm, "(c) After $\\mathcal{P}^- \\circ \\mathcal{P}^+$ (hole healed)"),
    ]
    for ax, pos, title in panels:
        gl = pos.levels[1]
        for v in gl.vertices:
            bx0, bx1, by0, by1 = v.box
            fc = "#eff6ff"
            if v.cell_ij[0] in (12, 13) and v.cell_ij[1] in (2, 3) and pos is poset_pm:
                fc = "#dcfce7"
            elif v.cell_ij[1] >= 8:
                fc = "#ffedd5"
            ax.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor=fc, edgecolor="#94a3b8", linewidth=0.35))
        for e in gl.edges:
            va, vb = gl.vertices[e.u], gl.vertices[e.v]
            pa = np.mean(va.quad_pts, axis=0)
            pb = np.mean(vb.quad_pts, axis=0)
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#1d4ed8", linewidth=0.45, alpha=0.55)
        ax.plot([0.0, 1.2], [0.5, 0.5], color="#dc2626", linewidth=2.0)
        if pos is not poset_pm:
            ax.add_patch(patches.Rectangle((cx_h - r_h, cy_h - r_h), 2 * r_h, 2 * r_h,
                                           facecolor="white", edgecolor="#7c3aed", ls="--", lw=1.2))
        else:
            ax.add_patch(patches.Rectangle((cx_h - r_h, cy_h - r_h), 2 * r_h, 2 * r_h,
                                           fill=False, edgecolor="#15803d", ls="--", lw=1.2))
        if pos is poset_raw:
            ax.annotate("Boss", xy=(1.625, 1.12), xytext=(1.05, 1.10),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="#b45309"),
                        fontsize=7.2, color="#b45309", fontweight="bold")
            ax.annotate("Hole", xy=(cx_h, cy_h), xytext=(1.05, 0.08),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="#7c3aed"),
                        fontsize=7.2, color="#7c3aed", fontweight="bold")
        elif pos is poset_pp:
            ax.text(1.58, 1.12, "$\\mathcal{P}^+$ pruned", ha="center", va="center", fontsize=7.2, color="#b45309")
        else:
            ax.annotate("1 empty $L=1$ cell\nfilled ($R_1>2.0$ kept)", xy=(1.58, 0.35), xytext=(0.78, 1.07),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="#15803d"),
                        fontsize=6.8, color="#15803d", fontweight="bold")

        ax.set_xlim(-0.04, 2.04)
        ax.set_ylim(-0.04, 1.29)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=8.4)
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_poset_operators.pdf")
    plt.close(fig)


def make_fig2_defeat_effectivity() -> None:
    """Fig 2: Setup + displacement field for root vs tip cutout and effectivity curve."""
    data = json.loads((ROOT / "results" / "poc_defeaturing.json").read_text())["poc_a2"]

    cx, cy, r = 0.25, 0.82, 0.12
    dom = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)])
    dom.custom_contains = lambda x, y: (0.0 < x < 2.0 and 0.0 < y < 1.0) and not (abs(x - cx) <= r and abs(y - cy) <= r)
    pos = build_graph_poset_2d(dom, nx0=16, ny0=8, max_level=0)
    gl = pos.levels[0]
    sp = build_dthb_2d(pos, p=2, U_sets=[list(range(len(gl.vertices)))])
    dsegs = [BoundarySegment2D(v.vid, (0.0, gl.bbox[2] + v.cell_ij[1] * gl.hy), (0.0, gl.bbox[2] + (v.cell_ij[1] + 1) * gl.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
             for v in gl.vertices if v.cell_ij[0] == 0]
    nsegs = [BoundarySegment2D(v.vid, (2.0, gl.bbox[2] + v.cell_ij[1] * gl.hy), (2.0, gl.bbox[2] + (v.cell_ij[1] + 1) * gl.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
             for v in gl.vertices if v.cell_ij[0] == gl.nx - 1]
    A, rhs = assemble_elasticity_2d(sp, lambda pts: np.zeros((len(pts), 2)), dsegs, E=10.0, nu=0.3, neumann_segs=nsegs)
    G = assemble_ghost_penalty_2d(sp, gamma_g=1e-3, n_comp=2, E_scale=10.0)
    u, _ = solve_linear_system(A + G, rhs)

    xs = np.linspace(0.01, 1.99, 120)
    ys = np.linspace(0.01, 0.99, 60)
    X, Y, U_mag = _eval_field_on_grid(sp, u, xs, ys)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.2, 2.85), gridspec_kw={"width_ratios": [1.35, 1.0]})
    pcm = ax0.pcolormesh(X, Y, U_mag, shading="auto", cmap="viridis", rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax0, fraction=0.035, pad=0.03)
    cbar.set_label("$|\\mathbf{u}_{\\mathrm{ref}}|$")
    for gx in np.linspace(0, 2, 17):
        ax0.axvline(gx, color="white", linewidth=0.3, alpha=0.4)
    for gy in np.linspace(0, 1, 9):
        ax0.axhline(gy, color="white", linewidth=0.3, alpha=0.4)
    ax0.add_patch(patches.Rectangle((cx - r, cy - r), 2 * r, 2 * r, facecolor="white", edgecolor="#ef4444", lw=1.4))
    ax0.add_patch(patches.Rectangle((1.75 - r, 0.80 - r), 2 * r, 2 * r, fill=False, edgecolor="#1e293b", ls="--", lw=1.4))
    ax0.text(cx + 0.05, cy - r - 0.09, "Root cutout", color="#991b1b", ha="center", va="top", fontsize=7.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#ef4444", alpha=0.9))
    ax0.text(1.70, 0.80 - r - 0.09, "Tip cutout", color="#0f172a", ha="center", va="top", fontsize=7.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#1e293b", alpha=0.9))
    ax0.set_xlim(0, 2)
    ax0.set_ylim(0, 1)
    ax0.set_aspect("equal")
    ax0.set_xlabel("$x$")
    ax0.set_ylabel("$y$")
    ax0.set_title("(a) Cantilever $|\\mathbf{u}_{\\mathrm{ref}}|$ ($16{\\times}8$, $E=10$)")

    root_rows = [d for d in data if d["location"] == "root"]
    tip_rows = [d for d in data if d["location"] == "tip_corner"]
    r_vals = [d["r"] for d in root_rows]
    ax1.loglog(r_vals, [d["err_true"] for d in root_rows], "o-", color="#b91c1c", label="Root $\\|\\mathbf{u}_{\\mathrm{ref}}-\\tilde{\\mathbf{u}}_h\\|_E$")
    ax1.loglog(r_vals, [d["eta_def"] for d in root_rows], "s--", color="#ef4444", label="Root $\\eta_{\\mathrm{def},-}$")
    ax1.loglog(r_vals, [d["err_true"] for d in tip_rows], "o-", color="#1d4ed8", label="Tip $\\|\\mathbf{u}_{\\mathrm{ref}}-\\tilde{\\mathbf{u}}_h\\|_E$")
    ax1.loglog(r_vals, [d["eta_def"] for d in tip_rows], "s--", color="#60a5fa", label="Tip $\\eta_{\\mathrm{def},-}$")
    ax1.set_xticks(r_vals)
    ax1.set_xticklabels([f"${v:.2f}$" for v in r_vals])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Cutout half-width $r$")
    ax1.set_ylabel("Energy error / estimator")
    ax1.set_title("(b) Effectivity $\\mathcal{I}_{\\mathrm{eff}} \\in [1.71, 4.57]$")
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_defeat_effectivity.pdf")
    plt.close(fig)


def make_fig3_dorfler_nonbleeding() -> None:
    """Fig 3: Joint Dorfler adaptive restoration & non-bleeding mesh on stacked plates."""
    dom0 = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)], slits=[((0.0, 0.5), (2.0, 0.5))])
    poset0 = build_graph_poset_2d(dom0, nx0=8, ny0=4, max_level=1)
    gl0, gl1 = poset0.levels[0], poset0.levels[1]
    space0 = build_dthb_2d(poset0, p=2, U_sets=[list(range(len(gl0.vertices))), []])
    dsegs0 = [BoundarySegment2D(v.vid, (0.0, gl1.bbox[2] + v.cell_ij[1] * gl1.hy), (0.0, gl1.bbox[2] + (v.cell_ij[1] + 1) * gl1.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
              for v in gl1.vertices if v.cell_ij[0] == 0]
    nsegs0 = [BoundarySegment2D(v.vid, (2.0, gl1.bbox[2] + v.cell_ij[1] * gl1.hy), (2.0, gl1.bbox[2] + (v.cell_ij[1] + 1) * gl1.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
              for v in gl1.vertices if v.cell_ij[0] == gl1.nx - 1 and np.mean(v.quad_pts[:, 1]) < 0.5]
    A0, rhs0 = assemble_elasticity_2d(space0, lambda pts: np.zeros((len(pts), 2)), dsegs0, E=1.0, nu=0.3, neumann_segs=nsegs0)
    G0 = assemble_ghost_penalty_2d(space0, gamma_g=1e-3, n_comp=2)
    u0, _ = solve_linear_system(A0 + G0, rhs0)

    def sq_segs(cx, cy, r):
        return [
            ((cx - r, cy - r), (cx + r, cy - r), (0.0, 1.0)),
            ((cx + r, cy - r), (cx + r, cy + r), (-1.0, 0.0)),
            ((cx + r, cy + r), (cx - r, cy + r), (0.0, -1.0)),
            ((cx - r, cy + r), (cx - r, cy - r), (1.0, 0.0)),
        ]
    feats = [("F1_A_root", 0.25, 0.35, 0.06), ("F2_A_tip", 1.80, 0.15, 0.05), ("F3_B_root", 0.25, 0.75, 0.06)]
    zero_trac = lambda pts: np.zeros((len(pts), 2))
    nsegs_eval = list(nsegs0) + [
        BoundarySegment2D(v.vid, (v.box[0], 0.0), (v.box[1], 0.0), (0.0, -1.0), zero_trac) for v in gl1.vertices if v.cell_ij[1] == 0
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 0.5), (v.box[1], 0.5), (0.0, 1.0), zero_trac) for v in gl1.vertices if v.cell_ij[1] == 3
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 0.5), (v.box[1], 0.5), (0.0, -1.0), zero_trac) for v in gl1.vertices if v.cell_ij[1] == 4
    ] + [
        BoundarySegment2D(v.vid, (v.box[0], 1.0), (v.box[1], 1.0), (0.0, 1.0), zero_trac) for v in gl1.vertices if v.cell_ij[1] == gl1.ny - 1
    ] + [
        BoundarySegment2D(v.vid, (2.0, v.box[2]), (2.0, v.box[3]), (1.0, 0.0), zero_trac) for v in gl1.vertices if v.cell_ij[0] == gl1.nx - 1 and np.mean(v.quad_pts[:, 1]) > 0.5
    ]
    diam_omega = math.hypot(2.0, 1.0)
    feat_etas = {name: _eval_defeaturing_eta_neg(space0, u0, sq_segs(cx, cy, r), diam_omega=diam_omega) for name, cx, cy, r in feats}
    leaf_etas = _eval_disc_leaf_indicators(space0, u0, dsegs=dsegs0, nsegs=nsegs_eval, E=1.0, nu=0.3)

    joint_items = [(f"feat:{k}", v) for k, v in feat_etas.items()] + [(f"leaf:{vid}", v) for vid, v in leaf_etas.items()]
    joint_items.sort(key=lambda kv: -kv[1])
    tot_sq = sum(v * v for _, v in joint_items)
    marked_leaves_gl0 = []
    acc = 0.0
    for key, val in joint_items:
        if key.startswith("leaf:"):
            marked_leaves_gl0.append(int(key.split(":", 1)[1]))
        acc += val * val
        if acc >= 0.85 * tot_sq:
            break

    cx1, cy1, r1 = 0.25, 0.35, 0.06
    dom_restored = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.0), boxes=[(0.0, 2.0, 0.0, 1.0)], slits=[((0.0, 0.5), (2.0, 0.5))])
    dom_restored.custom_contains = lambda x, y: (0.0 < x < 2.0 and 0.0 < y < 1.0) and abs(y - 0.5) > 1e-11 and not (abs(x - cx1) <= r1 and abs(y - cy1) <= r1)
    poset_rest = build_graph_poset_2d(dom_restored, nx0=8, ny0=4, max_level=1)
    gl0_r, gl1_r = poset_rest.levels[0], poset_rest.levels[1]
    marked_cells_l0 = {space0.poset.levels[0].vertices[vid].cell_ij for vid in marked_leaves_gl0}
    U1_marked = [v1.vid for v1 in gl1_r.vertices if gl0_r.vertices[poset_rest.pi[0][v1.vid]].cell_ij in marked_cells_l0]
    space_adapt = build_dthb_2d(poset_rest, p=2, U_sets=[list(range(len(gl0_r.vertices))), U1_marked])

    dsegs1 = [BoundarySegment2D(v.vid, (0.0, gl1_r.bbox[2] + v.cell_ij[1] * gl1_r.hy), (0.0, gl1_r.bbox[2] + (v.cell_ij[1] + 1) * gl1_r.hy), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
              for v in gl1_r.vertices if v.cell_ij[0] == 0]
    nsegs1 = [BoundarySegment2D(v.vid, (2.0, gl1_r.bbox[2] + v.cell_ij[1] * gl1_r.hy), (2.0, gl1_r.bbox[2] + (v.cell_ij[1] + 1) * gl1_r.hy), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
              for v in gl1_r.vertices if v.cell_ij[0] == gl1_r.nx - 1 and np.mean(v.quad_pts[:, 1]) < 0.5]
    A1, rhs1 = assemble_elasticity_2d(space_adapt, lambda pts: np.zeros((len(pts), 2)), dsegs1, E=1.0, nu=0.3, neumann_segs=nsegs1)
    G1 = assemble_ghost_penalty_2d(space_adapt, gamma_g=1e-3, n_comp=2)
    u1, _ = solve_linear_system(A1 + G1, rhs1)

    xs = np.linspace(0.01, 1.99, 120)
    ys = np.linspace(0.01, 0.99, 60)
    X, Y, U_mag = _eval_field_on_grid(space_adapt, u1, xs, ys)

    fig = plt.figure(figsize=(8.6, 2.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.055, 1.0], wspace=0.22)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 3], sharey=ax0)

    # Panel (a): Setup
    ax0.add_patch(patches.Rectangle((0.0, 0.0), 2.0, 0.5, facecolor="#eff6ff", edgecolor="#64748b"))
    ax0.add_patch(patches.Rectangle((0.0, 0.5), 2.0, 0.5, facecolor="#f8fafc", edgecolor="#64748b"))
    ax0.plot([0.0, 2.0], [0.5, 0.5], color="#dc2626", lw=2.0)
    for name, cx, cy, r in feats:
        col = "#dc2626" if name == "F1_A_root" else "#475569"
        ax0.add_patch(patches.Rectangle((cx - r, cy - r), 2 * r, 2 * r, facecolor="white", edgecolor=col, ls="--", lw=1.3))
        if "F1" in name:
            ax0.text(cx + 0.11, cy, "$F_1$", va="center", fontsize=7.5, color=col, fontweight="bold")
        elif "F2" in name:
            ax0.text(cx - 0.10, cy, "$F_2$", va="center", ha="right", fontsize=7.5, color=col, fontweight="bold")
        else:
            ax0.text(cx + 0.11, cy, "$F_3$", va="center", fontsize=7.5, color=col, fontweight="bold")
    ax0.annotate("", xy=(2.0, 0.08), xytext=(2.0, 0.44), arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.8))
    ax0.text(1.93, 0.38, "$\\mathbf{t}_N$", ha="right", color="#1d4ed8", fontsize=7.5)
    ax0.text(1.05, 0.75, "Plate B (unloaded)", ha="center", va="center", fontsize=7.5, color="#475569")
    ax0.text(1.05, 0.25, "Plate A (loaded)", ha="center", va="center", fontsize=7.5, color="#1e3a8a")
    ax0.set_xlim(0.0, 2.05)
    ax0.set_ylim(0.0, 1.0)
    ax0.set_aspect("equal")
    ax0.set_title("(a) Setup ($F_1, F_2, F_3$)", fontsize=8.4)
    ax0.set_xlabel("$x$")
    ax0.set_ylabel("$y$")

    # Panel (b): Solution
    pcm = ax1.pcolormesh(X, Y, U_mag, shading="auto", cmap="plasma", rasterized=True)
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label("$|\\mathbf{u}_h|$", fontsize=8.0)
    ax1.plot([0.0, 2.0], [0.5, 0.5], color="white", lw=1.6)
    ax1.add_patch(patches.Rectangle((cx1 - r1, cy1 - r1), 2 * r1, 2 * r1, facecolor="white", edgecolor="#ef4444", lw=1.2))
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal")
    ax1.set_title("(b) Restored $|\\mathbf{u}_h|$", fontsize=8.4)
    ax1.set_xlabel("$x$")
    plt.setp(ax1.get_yticklabels(), visible=False)

    # Panel (c): Adaptive mesh + restored F1
    marked_set = set(U1_marked)
    for v0 in gl0_r.vertices:
        if v0.cell_ij not in marked_cells_l0:
            bx0, bx1, by0, by1 = v0.box
            ax2.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#f1f5f9", edgecolor="#64748b", lw=0.55))
    for v1 in gl1_r.vertices:
        if v1.vid in marked_set:
            bx0, bx1, by0, by1 = v1.box
            ax2.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#93c5fd", edgecolor="#1d4ed8", lw=0.7))
    ax2.add_patch(patches.Rectangle((cx1 - r1, cy1 - r1), 2 * r1, 2 * r1, facecolor="white", edgecolor="#dc2626", lw=1.3))
    ax2.plot([0.0, 2.0], [0.5, 0.5], color="#dc2626", lw=2.0)
    ax2.text(1.0, 0.75, "Plate B: 0 refined leaves", ha="center", va="center", fontsize=7.2, color="#334155",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.92))
    ax2.text(1.15, 0.25, "176 DOFs (59.3% saved)", ha="center", va="center", fontsize=7.2, color="#1e40af", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#93c5fd", alpha=0.92))
    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, 1)
    ax2.set_aspect("equal")
    ax2.set_title("(c) Non-bleeding D-THB mesh", fontsize=8.4)
    ax2.set_xlabel("$x$")
    plt.setp(ax2.get_yticklabels(), visible=False)

    fig.savefig(FIG_DIR / "fig_dorfler_nonbleeding.pdf")
    plt.close(fig)


def make_fig4_positive_pruning() -> None:
    """Fig 4: Positive-pruning P+ setup, H^1 continuation, and 8x5 vs 16x10 effectivity."""
    data = json.loads((ROOT / "results" / "poc_defeaturing.json").read_text())["poc_a4"]
    root_boss = (0.25, 0.50, 1.0, 1.25)

    dom_b = Domain2D.from_boxes(bbox=(0.0, 2.0, 0.0, 1.25), boxes=[(0.0, 2.0, 0.0, 1.0), root_boss])
    pos_b = build_graph_poset_2d(dom_b, nx0=16, ny0=10, max_level=0)
    gl_b = pos_b.levels[0]
    boss_vids = [v.vid for v in gl_b.vertices if float(np.mean(v.quad_pts[:, 1])) > 1.0]
    pos_def = _poset_prune_positive(pos_b, boss_vids)
    gl_def = pos_def.levels[0]
    space_def = build_dthb_2d(pos_def, p=2, U_sets=[list(range(len(gl_def.vertices)))])

    dsegs_def = [BoundarySegment2D(v.vid, (0.0, gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy), (0.0, min(1.0, gl_def.bbox[2] + (v.cell_ij[1] + 1) * gl_def.hy)), (-1.0, 0.0), lambda pts: np.zeros((len(pts), 2)))
                 for v in gl_def.vertices if v.cell_ij[0] == 0 and gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy < 1.0 - 1e-12]
    nsegs_def = [BoundarySegment2D(v.vid, (2.0, gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy), (2.0, min(1.0, gl_def.bbox[2] + (v.cell_ij[1] + 1) * gl_def.hy)), (1.0, 0.0), lambda pts: np.column_stack([np.zeros(len(pts)), np.full(len(pts), -0.1)]))
                 for v in gl_def.vertices if v.cell_ij[0] == gl_def.nx - 1 and gl_def.bbox[2] + v.cell_ij[1] * gl_def.hy < 1.0 - 1e-12]
    Ad, rd = assemble_elasticity_2d(space_def, lambda pts: np.zeros((len(pts), 2)), dsegs_def, E=1.0, nu=0.3, neumann_segs=nsegs_def)
    Gd = assemble_ghost_penalty_2d(space_def, gamma_g=1e-3, n_comp=2)
    u_def, _ = solve_linear_system(Ad + Gd, rd)

    xs = np.linspace(0.01, 1.99, 100)
    ys = np.linspace(0.01, 0.99, 50)
    X, Y, U_mag = _eval_field_on_grid(space_def, u_def, xs, ys)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.2, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})
    pcm = ax0.pcolormesh(X, Y, U_mag, shading="auto", cmap="cividis", rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax0, fraction=0.035, pad=0.03)
    cbar.set_label("$|\\tilde{\\mathbf{u}}_h|$")
    ax0.add_patch(patches.Rectangle((0.25, 1.0), 0.25, 0.25, facecolor="#fecaca", edgecolor="#dc2626", lw=1.3, ls="--"))
    ax0.add_patch(patches.Rectangle((1.50, 1.0), 0.25, 0.25, facecolor="#e0f2fe", edgecolor="#0284c7", lw=1.3, ls="--"))
    ax0.plot([0.25, 0.50], [1.0, 1.0], color="#dc2626", lw=2.0)
    ax0.plot([1.50, 1.75], [1.0, 1.0], color="#0284c7", lw=2.0)
    ax0.text(0.375, 1.125, "Root", ha="center", va="center", fontsize=7.2, color="#991b1b", fontweight="bold")
    ax0.text(1.625, 1.125, "Tip", ha="center", va="center", fontsize=7.2, color="#075985", fontweight="bold")
    ax0.set_xlim(0, 2)
    ax0.set_ylim(0, 1.28)
    ax0.set_aspect("equal")
    ax0.set_xlabel("$x$")
    ax0.set_ylabel("$y$")
    ax0.set_title("(a) Aligned $16{\\times}10$ plate ($y\\leq 1$) & pruned bosses")

    grids = [d["grid"].replace("x", "{\\times}") for d in data]
    x = np.arange(len(grids))
    w = 0.25
    ax1.bar(x - w, [d["err_true_root"] for d in data], width=w, color="#1e293b", label="$\\|\\mathbf{u}_{\\mathrm{ref}}-\\tilde{\\mathbf{u}}_h\\|_{E(\\widetilde{\\Omega})}$")
    ax1.bar(x, [d["eta_pos_root"] for d in data], width=w, color="#dc2626", label="$\\eta_{\\mathrm{def},+}$ (root)")
    ax1.bar(x + w, [d["eta_pos_tip"] for d in data], width=w, color="#0284c7", label="$\\eta_{\\mathrm{def},+}$ (tip)")
    for i, d in enumerate(data):
        ax1.text(x[i], d["eta_pos_root"] + 0.008, f"$\\mathcal{{I}}_{{\\mathrm{{eff}}}}={d['effectivity_root']:.2f}$\n({d['root_to_tip_ratio']:.2f}$\\times$)", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"${g}$" for g in grids])
    ax1.set_ylim(0, 0.54)
    ax1.set_ylabel("Energy error / estimator")
    ax1.set_title("(b) $h$-uniform $\\mathcal{P}^+$ continuation estimator")
    ax1.legend(loc="upper left", frameon=True, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_positive_pruning.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_poset_operators()
    print("Generated fig_poset_operators.pdf")
    make_fig2_defeat_effectivity()
    print("Generated fig_defeat_effectivity.pdf")
    make_fig3_dorfler_nonbleeding()
    print("Generated fig_dorfler_nonbleeding.pdf")
    make_fig4_positive_pruning()
    print("Generated fig_positive_pruning.pdf")
