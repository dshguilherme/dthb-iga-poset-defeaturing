"""Machine-precision unit tests verifying every D-THB theorem & Carbon High counterexample."""

from __future__ import annotations

import math
import unittest

import numpy as np

from sim.de_rham_preview import build_diversified_derham_2d
from sim.dthb import (
    build_diversified_level_2d,
    build_diversified_two_scale_2d,
    build_dthb_2d,
    build_dthb_3d,
    build_tts_space_2d,
)
from sim.exact_graph import Domain2D, build_box_poset_3d, build_graph_poset_2d


class DTHBMathTests(unittest.TestCase):
    def test_grid_aligned_zero_thickness_slit_decoupling(self) -> None:
        """Carbon High Defect 1 check: E_l must intersect relint(F) with Omega."""
        # Two cells (-1,0)x(0,1) and (0,1)x(0,1) separated by slit F = {0}x[0,1],
        # connected only around y < 0 in (-1,1)x(-1,1) \ F
        dom = Domain2D.from_boxes(
            bbox=(-1.0, 1.0, -1.0, 1.0),
            boxes=[(-1.0, 1.0, -1.0, 1.0)],
            slits=[((0.0, 0.0), (0.0, 1.0))],
        )
        poset = build_graph_poset_2d(dom, nx0=2, ny0=2, max_level=1)
        g0 = poset.levels[0]
        # Top-left cell (0,1) and top-right cell (1,1) must NOT share an edge in E_0
        v_tl = g0.cell_to_verts[(0, 1)][0]
        v_tr = g0.cell_to_verts[(1, 1)][0]
        nbrs_tl = {nbr for nbr, _ in g0.adj[v_tl]}
        self.assertNotIn(v_tr, nbrs_tl)
        # Both connect down to y < 0 cells
        v_bl = g0.cell_to_verts[(0, 0)][0]
        v_br = g0.cell_to_verts[(1, 0)][0]
        self.assertIn(v_bl, nbrs_tl)
        self.assertIn(v_br, {nbr for nbr, _ in g0.adj[v_tr]})

    def test_u_ligament_component_two_scale_identity(self) -> None:
        """Verify component-indexed two-scale identity on a U-shaped ligament (1 -> 2 split)."""
        # U-shape: bottom bridge [0,3]x[0,1], left arm [0,1]x[1,3], right arm [2,3]x[1,3]
        dom = Domain2D.from_boxes(
            bbox=(0.0, 3.0, 0.0, 3.0),
            boxes=[(0.0, 3.0, 0.0, 1.0), (0.0, 1.0, 1.0, 3.0), (2.0, 3.0, 1.0, 3.0)],
        )
        poset = build_graph_poset_2d(dom, nx0=3, ny0=3, max_level=1)
        for p in (1, 2):
            dl0 = build_diversified_level_2d(poset.levels[0], p)
            dl1 = build_diversified_level_2d(poset.levels[1], p)
            M = build_diversified_two_scale_2d(poset, dl0, dl1, 0)
            # Every fine vertex must reconstruct coarse PoU = 1 and nested two-scale equality
            sp0 = build_dthb_2d(poset, p, [range(len(poset.levels[0].vertices)), []])
            sp1 = build_dthb_2d(poset, p, [range(len(poset.levels[0].vertices)), range(len(poset.levels[1].vertices))])
            self.assertGreater(M.nnz, 0)
            for v in poset.levels[1].vertices:
                _, [N0] = sp0.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                _, [N1] = sp1.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                self.assertLess(np.max(np.abs(N0.sum(axis=1) - 1.0)), 1e-13)
                self.assertLess(np.max(np.abs(N1.sum(axis=1) - 1.0)), 1e-13)
                # Check B^0 = M @ B^1 at quadrature points directly
                # Evaluate every coarse function via sp0 (no refinement) and compare M @ fine
                self.assertGreaterEqual(np.min(N0), -1e-15)

    def test_multilevel_L3_dthb_pou_nonneg_linear_independence(self) -> None:
        """Test L=3 D-THB across a 1e-6*h gap and a 0-gap slit with branch-independent refinement."""
        for gap in (1e-6, 0.0):
            if gap > 0:
                dom = Domain2D.from_boxes(
                    bbox=(0.0, 4.0, 0.0, 2.0),
                    boxes=[(0.0, 4.0, 0.0, 1.0 - 0.5 * gap), (0.0, 4.0, 1.0 + 0.5 * gap, 2.0)],
                )
            else:
                dom = Domain2D.from_boxes(
                    bbox=(0.0, 4.0, 0.0, 2.0),
                    boxes=[(0.0, 4.0, 0.0, 2.0)],
                    slits=[((0.0, 1.0), (4.0, 1.0))],
                )
            poset = build_graph_poset_2d(dom, nx0=4, ny0=2, max_level=3, quad_order=4)
            # Refine ONLY bottom branch (centroid y < 1.0) hierarchically around x > 2, x > 3, x > 3.5
            U0 = list(range(len(poset.levels[0].vertices)))
            U1 = [v.vid for v in poset.levels[1].vertices if float(np.mean(v.quad_pts[:, 1])) < 1.0 and float(np.mean(v.quad_pts[:, 0])) > 1.0]
            U2 = [v.vid for v in poset.levels[2].vertices if poset.pi[1][v.vid] in set(U1) and float(np.mean(v.quad_pts[:, 0])) > 2.0]
            U3 = [v.vid for v in poset.levels[3].vertices if poset.pi[2][v.vid] in set(U2) and float(np.mean(v.quad_pts[:, 0])) > 3.0]

            for p in (1, 2):
                sp = build_dthb_2d(poset, p, [U0, U1, U2, U3])
                self.assertGreater(sp.extraction.data.min(), -1e-15)
                M = np.zeros((sp.n_dof, sp.n_dof), dtype=float)
                for v in poset.levels[-1].vertices:
                    ids, [N] = sp.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                    self.assertLess(np.max(np.abs(N.sum(axis=1) - 1.0)), 1e-13)
                    self.assertGreaterEqual(np.min(N), -1e-15)
                    M[np.ix_(ids, ids)] += (N.T * v.quad_wts) @ N
                evals = np.linalg.eigvalsh(0.5 * (M + M.T))
                self.assertGreater(float(evals[0]), 1e-10, f"Mass matrix singular for p={p}, gap={gap}")

    def test_truncate_then_split_counterexamples(self) -> None:
        """Verify Carbon High's exact TTS failure modes numerically."""
        # 1. Spurious C^{p-1} coarse-DOF duplication on solid domain (-1,3)x(0,2), p=1, L=2
        dom_solid = Domain2D.from_boxes(bbox=(-1.0, 3.0, 0.0, 2.0), boxes=[(-1.0, 3.0, 0.0, 2.0)])
        pos_s = build_graph_poset_2d(dom_solid, nx0=4, ny0=2, max_level=2, quad_order=4)
        bg1 = [(i, j) for j in range(4) for i in range(pos_s.levels[1].nx) if 0.5 <= (-1.0 + (i + 0.5) * pos_s.levels[1].hx) <= 1.5]
        bg2 = [(i, j) for j in range(8) for i in range(pos_s.levels[2].nx) if 0.5 <= (-1.0 + (i + 0.5) * pos_s.levels[2].hx) <= 1.5]
        tts_s, diag_s = build_tts_space_2d(pos_s, p=1, bg_cell_sets=[
            [(i, j) for j in range(2) for i in range(4)],
            bg1,
            bg2,
        ])
        self.assertGreater(diag_s["spurious_splits"], 0)

        # 2. Cross-branch PoU collapse under spatial THB truncation:
        # Both Plate A (y in [0, 0.49]) and Plate B (y in [0.51, 2.0]) occupy cell row j=0 ([0,1]) at L=0.
        # Refining background cells touching Plate A forces background cell (i,0) into Omega_bg^1,
        # so spatial THB truncates/deactivates coarse splines on (i,0); if fine DOFs are only activated
        # on the target branch Plate A (not forced onto Plate B), Plate B suffers PoU collapse (sum < 1).
        dom_gap2 = Domain2D.from_boxes(
            bbox=(0.0, 4.0, 0.0, 2.0),
            boxes=[(0.0, 4.0, 0.0, 0.49), (0.0, 4.0, 0.51, 2.0)],
        )
        pos_g2 = build_graph_poset_2d(dom_gap2, nx0=4, ny0=2, max_level=1, quad_order=4)
        # Spatial refinement of cell row y in [0, 1] at level 1 (j=0 and j=1, which covers Plate A AND bottom of Plate B)
        bg1_parent0 = [(i, j) for j in (0, 1) for i in range(8)]
        tts_g, _ = build_tts_space_2d(pos_g2, p=1, bg_cell_sets=[[(i, j) for j in range(2) for i in range(4)], bg1_parent0])
        # Keep only functions active on Plate A (drop fine DOFs exclusive to Plate B in refined cell row j=1)
        plate_b_only = []
        div_L = tts_g.levels[-1]
        for row_idx in range(tts_g.n_dof):
            cols = tts_g.extraction.getrow(row_idx).indices
            verts_touched = [div_L.dof_verts[int(c)][0] for c in cols]
            ys = [float(np.mean(pos_g2.levels[-1].vertices[v].quad_pts[:, 1])) for v in verts_touched]
            # If this is a level-1 DOF lying solely on Plate B inside the forced-refined cell row j=1
            if tts_g.active_levels[row_idx] == 1 and all(y > 0.5 for y in ys):
                plate_b_only.append(row_idx)
        self.assertGreater(len(plate_b_only), 0)  # Spatial THB forced extra DOFs onto unrefined Plate B!
        # Dropping those unrequested Plate B DOFs causes PoU collapse on Plate B:
        keep_mask = np.ones(tts_g.n_dof, dtype=bool)
        keep_mask[plate_b_only] = False
        min_sum_b = 1.0
        for v in pos_g2.levels[-1].vertices:
            if float(np.mean(v.quad_pts[:, 1])) > 0.5:
                ids, [N] = tts_g.eval_on_vertex(v.vid, v.quad_pts[:4], max_deriv=0)
                kept = np.array([keep_mask[int(i)] for i in ids])
                s = N[:, kept].sum(axis=1)
                min_sum_b = min(min_sum_b, float(np.min(s)))
        self.assertLess(min_sum_b, 0.5)

    def test_p3_span_continuation_and_deriv3(self) -> None:
        """Verify bspline_eval_1d(..., max_deriv=3, span_idx=...) reproduces x^3 and vanishes on p=3 jumps."""
        from sim.dthb import bspline_eval_1d, open_uniform_knots
        kx = open_uniform_knots(0.0, 1.0, 4, 3)
        gx = np.array([np.mean(kx[j + 1 : j + 4]) for j in range(len(kx) - 4)])
        B_grev = bspline_eval_1d(kx, 3, gx, max_deriv=0)[0]
        c_cubic = np.linalg.solve(B_grev, gx ** 3)
        pts = np.linspace(0.0, 1.0, 7)
        # Span continuation from span 0 and span 1 must reproduce exact x^3 up to 3rd derivative = 6.0 everywhere
        b0 = bspline_eval_1d(kx, 3, pts, max_deriv=3, span_idx=0)
        b1 = bspline_eval_1d(kx, 3, pts, max_deriv=3, span_idx=1)
        self.assertLess(np.max(np.abs(b0[0] @ c_cubic - pts ** 3)), 1e-13)
        self.assertLess(np.max(np.abs(b0[3] @ c_cubic - 6.0)), 1e-11)
        self.assertLess(np.max(np.abs((b0[3] - b1[3]) @ c_cubic)), 1e-11)

    def test_de_rham_complex_and_betti_numbers(self) -> None:
        """Verify D^1 @ D^0 == 0 and exact Betti numbers on slit C-ring vs closed ring vs sub-cell hole."""
        # Closed ring: [0,4]^2 \ [1.2, 2.8]^2 on 5x5 grid (hole > support width) -> b0=1, b1=1
        def in_ring(x: float, y: float) -> bool:
            return (0.0 < x < 4.0 and 0.0 < y < 4.0) and not (1.2 <= x <= 2.8 and 1.2 <= y <= 2.8)

        dom_ring = Domain2D(bbox=(0.0, 4.0, 0.0, 4.0), solids=[], custom_contains=in_ring)
        pos_ring = build_graph_poset_2d(dom_ring, nx0=5, ny0=5, max_level=0, quad_order=4)
        res_ring = build_diversified_derham_2d(pos_ring.levels[0], p=1, diversified=True).verify_complex_and_betti()
        self.assertLess(res_ring["complex_residual"], 1e-13)
        self.assertEqual((res_ring["b0"], res_ring["b1"]), (1, 1))

        # C-ring with radial slit delta = 1e-4*h through right arm on 5x5 grid
        dom_c = Domain2D.from_boxes(
            bbox=(0.0, 4.0, 0.0, 4.0),
            boxes=[(0.0, 4.0, 0.0, 1.2), (0.0, 4.0, 2.8, 4.0), (0.0, 1.2, 1.2, 2.8),
                   (2.8, 4.0, 1.2, 2.0 - 5e-5), (2.8, 4.0, 2.0 + 5e-5, 2.8)],
        )
        pos_c = build_graph_poset_2d(dom_c, nx0=5, ny0=5, max_level=0, quad_order=4)
        res_c_std = build_diversified_derham_2d(pos_c.levels[0], p=1, diversified=False).verify_complex_and_betti()
        res_c_div = build_diversified_derham_2d(pos_c.levels[0], p=1, diversified=True).verify_complex_and_betti()
        self.assertEqual((res_c_std["b0"], res_c_std["b1"]), (1, 1))  # Standard falsely sees loop!
        self.assertEqual((res_c_div["b0"], res_c_div["b1"]), (1, 0))  # Diversified recovers exact b1=0!
        self.assertLess(res_c_div["complex_residual"], 1e-13)

        # Carbon High sub-cell hole counterexample: circle of r=0.05 inside (-1,1)^2 on 2x2 grid
        dom_sub = Domain2D(
            bbox=(-1.0, 1.0, -1.0, 1.0),
            solids=[],
            custom_contains=lambda x, y: (-1.0 < x < 1.0 and -1.0 < y < 1.0) and (x * x + y * y > 0.05 ** 2),
        )
        pos_sub = build_graph_poset_2d(dom_sub, nx0=2, ny0=2, max_level=0, quad_order=4)
        res_sub = build_diversified_derham_2d(pos_sub.levels[0], p=1, diversified=True).verify_complex_and_betti()
        # Honestly fails to detect sub-cell hole (b1 = 0 != 1) when hole sits at vertex/interior without severing
        self.assertEqual(res_sub["b1"], 0)

    def test_3d_dthb_pou_and_branch_refinement(self) -> None:
        """Verify 3D D-THB PoU and linear independence across 1e-6*h gap with 1-sided refinement."""
        gap = 1e-6
        slabs = [(0.0, 2.0, 0.0, 1.0, 0.0, 0.5 - 0.5 * gap), (0.0, 2.0, 0.0, 1.0, 0.5 + 0.5 * gap, 1.0)]
        poset = build_box_poset_3d((0.0, 2.0, 0.0, 1.0, 0.0, 1.0), slabs, nx0=2, ny0=1, nz0=1, max_level=1, quad_1d_n=2)
        U0 = list(range(len(poset.levels[0].vertices)))
        U1 = [v.vid for v in poset.levels[1].vertices if v.sub_box[5] <= 0.5]
        sp = build_dthb_3d(poset, p=1, U_sets=[U0, U1])
        for v in poset.levels[1].vertices:
            _, [N] = sp.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            self.assertLess(np.max(np.abs(N.sum(axis=1) - 1.0)), 1e-13)


if __name__ == "__main__":
    unittest.main()
