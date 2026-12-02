"""Exact Cell-Component Graph Poset (G_l, pi_l) for 2D polygons/slits and 3D slabs.

Implements Definition 2.1 with the Carbon High repairs:
- Vertices V_l: open connected components of int(K_l) intersect Omega.
- Edges E_l: H^{d-1}(overline{v1} intersect overline{v2} intersect relint(F) intersect Omega) > 0.
- Subdivision projection pi_l: V_{l+1} -> V_l.
- Per-vertex quadrature strictly confined inside each vertex v (zero cross-component leakage).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TOL = 1e-12


def _gauss_1d(n: int) -> Tuple[np.ndarray, np.ndarray]:
    pts, wts = np.polynomial.legendre.leggauss(n)
    return 0.5 * (pts + 1.0), 0.5 * wts


def triangle_gauss_rule(order: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Return barycentric coordinates (M, 3) and weights summing to 1.0 on reference triangle."""
    # Duffy mapping from [0,1]^2 -> reference triangle {(u,v): u>=0, v>=0, u+v<=1}
    n = max(2, (order + 2) // 2 + 1)
    s, ws = _gauss_1d(n)
    t, wt = _gauss_1d(n)
    bary = []
    weights = []
    for i, si in enumerate(s):
        for j, tj in enumerate(t):
            u = si
            v = (1.0 - si) * tj
            w = 2.0 * (1.0 - si) * ws[i] * wt[j]
            bary.append((1.0 - u - v, u, v))
            weights.append(w)
    return np.asarray(bary, dtype=float), np.asarray(weights, dtype=float)


def _poly_area(pts: Sequence[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return 0.5 * a


def _poly_centroid(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    a = _poly_area(pts)
    if abs(a) < 1e-18:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    cx = cy = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        c = x1 * y2 - x2 * y1
        cx += (x1 + x2) * c
        cy += (y1 + y2) * c
    return cx / (6.0 * a), cy / (6.0 * a)


def clip_polygon_halfplane(
    poly: Sequence[Tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
) -> List[Tuple[float, float]]:
    """Keep points satisfying nx*x + ny*y >= c (Sutherland-Hodgman)."""
    if not poly:
        return []
    out: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        da = nx * ax + ny * ay - c
        db = nx * bx + ny * by - c
        in_a = da >= -1e-14
        in_b = db >= -1e-14
        if in_a and in_b:
            out.append((bx, by))
        elif in_a and not in_b:
            t = da / (da - db) if abs(da - db) > 1e-30 else 0.0
            out.append((ax + t * (bx - ax), ay + t * (by - ay)))
        elif not in_a and in_b:
            t = da / (da - db) if abs(da - db) > 1e-30 else 0.0
            out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            out.append((bx, by))
    # Deduplicate near-identical consecutive vertices
    cleaned: List[Tuple[float, float]] = []
    for p in out:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-13:
            cleaned.append(p)
    if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-13:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 and abs(_poly_area(cleaned)) > 1e-16 else []


def clip_polygon_box(
    poly: Sequence[Tuple[float, float]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> List[Tuple[float, float]]:
    p = clip_polygon_halfplane(poly, 1.0, 0.0, x0)
    p = clip_polygon_halfplane(p, -1.0, 0.0, -x1)
    p = clip_polygon_halfplane(p, 0.0, 1.0, y0)
    p = clip_polygon_halfplane(p, 0.0, -1.0, -y1)
    return p


def _split_convex_poly_by_slit(
    poly: Sequence[Tuple[float, float]],
    slit: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Tuple[List[List[Tuple[float, float]]], Optional[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    """Split a convex polygon by a slit segment.

    Returns (sub_polygons_for_topological_components, internal_slit_tip_segment_if_any).
    If the slit cuts completely across the interior of poly, returns 2 polygons (disconnected).
    If the slit terminates strictly inside poly (crack tip), returns [poly] and the clipped
    segment inside poly so quadrature triangulates around the tip cleanly.
    """
    (ax, ay), (bx, by) = slit
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 1e-14:
        return [list(poly)], None
    # Line normal: (-dy/L, dx/L)
    nx, ny = -dy / L, dx / L
    c = nx * ax + ny * ay
    # Tangent unit vector: (tx, ty) = (dx/L, dy/L)
    tx, ty = dx / L, dy / L
    s0 = tx * ax + ty * ay
    s1 = tx * bx + ty * by
    s_lo, s_hi = min(s0, s1), max(s0, s1)

    # Check where the line intersects the polygon along tangent s
    # Compute intersections of line nx*x + ny*y = c with polygon edges
    s_hits: List[float] = []
    pos_area = _poly_area(clip_polygon_halfplane(poly, nx, ny, c))
    neg_area = _poly_area(clip_polygon_halfplane(poly, -nx, -ny, -c))
    if pos_area <= 1e-15 or neg_area <= 1e-15:
        # Slit lies on boundary or outside interior of poly -> no split
        return [list(poly)], None

    n = len(poly)
    for i in range(n):
        px, py = poly[i]
        qx, qy = poly[(i + 1) % n]
        dp = nx * px + ny * py - c
        dq = nx * qx + ny * qy - c
        if abs(dp) <= 1e-13 and abs(dq) <= 1e-13:
            s_hits.append(tx * px + ty * py)
            s_hits.append(tx * qx + ty * qy)
        elif (dp >= -1e-13 and dq <= 1e-13) or (dp <= 1e-13 and dq >= -1e-13):
            if abs(dp - dq) > 1e-15:
                t = dp / (dp - dq)
                if -1e-12 <= t <= 1.0 + 1e-12:
                    t = min(1.0, max(0.0, t))
                    hx = px + t * (qx - px)
                    hy = py + t * (qy - py)
                    s_hits.append(tx * hx + ty * hy)
    if len(s_hits) < 2:
        return [list(poly)], None
    p_lo, p_hi = min(s_hits), max(s_hits)
    ov_lo = max(s_lo, p_lo)
    ov_hi = min(s_hi, p_hi)
    if ov_hi - ov_lo <= 1e-13:
        return [list(poly)], None

    # Does the slit cover the entire chord [p_lo, p_hi] across the convex polygon?
    if ov_lo <= p_lo + 1e-12 and ov_hi >= p_hi - 1e-12:
        p_pos = clip_polygon_halfplane(poly, nx, ny, c)
        p_neg = clip_polygon_halfplane(poly, -nx, -ny, -c)
        res = []
        if p_pos:
            res.append(p_pos)
        if p_neg:
            res.append(p_neg)
        return res, None

    # Otherwise, at least one endpoint lies strictly inside poly (slit tip) -> connected!
    # Pick the interior tip point for slit-aware triangulation
    p0_in = ov_lo * tx + c * nx, ov_lo * ty + c * ny
    p1_in = ov_hi * tx + c * nx, ov_hi * ty + c * ny
    return [list(poly)], (p0_in, p1_in)


def triangulate_polygon_with_optional_tip(
    poly: Sequence[Tuple[float, float]],
    tip_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
) -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Triangulate a convex polygon (or a slit-tip polygon around the interior tip)."""
    if tip_seg is None:
        cx, cy = _poly_centroid(poly)
        tris = []
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            if abs(_poly_area([(cx, cy), p1, p2])) > 1e-16:
                tris.append(((cx, cy), p1, p2))
        return tris

    # Pick an endpoint strictly inside poly (or midpoint if both inside)
    (ax, ay), (bx, by) = tip_seg
    cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
    # Check if one endpoint is strictly interior to poly (distance to edges > 1e-10)
    def min_edge_dist(px: float, py: float) -> float:
        dmin = 1e9
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            ex, ey = x2 - x1, y2 - y1
            el = math.hypot(ex, ey)
            if el < 1e-15:
                continue
            dmin = min(dmin, abs((px - x1) * ey - (py - y1) * ex) / el)
        return dmin

    da, db = min_edge_dist(ax, ay), min_edge_dist(bx, by)
    tip = (ax, ay) if da > db else (bx, by)
    if max(da, db) < 1e-11:
        tip = (cx, cy)
    # Split any polygon edge containing the entry point(s)
    pts = list(poly)
    for ep in [(ax, ay), (bx, by)]:
        if math.hypot(ep[0] - tip[0], ep[1] - tip[1]) < 1e-11:
            continue
        new_pts: List[Tuple[float, float]] = []
        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[(i + 1) % len(pts)]
            new_pts.append(p1)
            ex, ey = p2[0] - p1[0], p2[1] - p1[1]
            el2 = ex * ex + ey * ey
            if el2 > 1e-24:
                t = ((ep[0] - p1[0]) * ex + (ep[1] - p1[1]) * ey) / el2
                if 1e-10 < t < 1.0 - 1e-10:
                    proj = (p1[0] + t * ex, p1[1] + t * ey)
                    if math.hypot(ep[0] - proj[0], ep[1] - proj[1]) < 1e-10:
                        new_pts.append(ep)
        pts = new_pts
    tris = []
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        if abs(_poly_area([tip, p1, p2])) > 1e-16:
            tris.append((tip, p1, p2))
    return tris


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _subtract_intervals(
    intervals: List[Tuple[float, float]],
    cut_lo: float,
    cut_hi: float,
) -> List[Tuple[float, float]]:
    if cut_hi <= cut_lo + 1e-13:
        return intervals
    out: List[Tuple[float, float]] = []
    for lo, hi in intervals:
        if cut_hi <= lo + 1e-13 or cut_lo >= hi - 1e-13:
            out.append((lo, hi))
        else:
            if cut_lo > lo + 1e-13:
                out.append((lo, cut_lo))
            if cut_hi < hi - 1e-13:
                out.append((cut_hi, hi))
    return out


def _face_trace_intervals(
    polys: Sequence[Sequence[Tuple[float, float]]],
    axis: int,
    coord: float,
    slits: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> List[Tuple[float, float]]:
    """Find 1D intervals along grid line x_axis = coord covered by boundary edges of polys,
    excluding any segments lying along a zero-thickness slit (F intersect Omega).
    """
    raw: List[Tuple[float, float]] = []
    for poly in polys:
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            if abs(p1[axis] - coord) < 1e-11 and abs(p2[axis] - coord) < 1e-11:
                t1, t2 = p1[1 - axis], p2[1 - axis]
                lo, hi = min(t1, t2), max(t1, t2)
                if hi - lo > 1e-13:
                    raw.append((lo, hi))
    if not raw:
        return []
    # Merge touching intervals
    raw.sort()
    merged = [raw[0]]
    for lo, hi in raw[1:]:
        if lo <= merged[-1][1] + 1e-12:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    # Subtract any slit lying on x_axis = coord (exact Carbon High Repair 1: intersect Omega)
    for (ax, ay), (bx, by) in slits:
        p1, p2 = (ax, ay), (bx, by)
        if abs(p1[axis] - coord) < 1e-11 and abs(p2[axis] - coord) < 1e-11:
            t1, t2 = p1[1 - axis], p2[1 - axis]
            merged = _subtract_intervals(merged, min(t1, t2), max(t1, t2))
    return merged


@dataclass
class Domain2D:
    """Open 2D physical domain built from convex polygonal solids minus zero-thickness slits."""

    bbox: Tuple[float, float, float, float]  # (x0, x1, y0, y1)
    solids: List[List[Tuple[float, float]]]
    slits: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)
    # Optional custom containment predicate (e.g. curved annulus or sub-cell circle in E6)
    custom_contains: Optional[Callable[[float, float], bool]] = None

    @classmethod
    def from_boxes(
        cls,
        bbox: Tuple[float, float, float, float],
        boxes: Sequence[Tuple[float, float, float, float]],
        slits: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]] = (),
    ) -> "Domain2D":
        """Boxes use (x0, x1, y0, y1) matching bbox."""
        solids = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for (x0, x1, y0, y1) in boxes]
        return cls(bbox=bbox, solids=solids, slits=list(slits))

    def contains_open(self, x: float, y: float) -> bool:
        if self.custom_contains is not None:
            return self.custom_contains(x, y)
        # On slit -> False
        for (ax, ay), (bx, by) in self.slits:
            ex, ey = bx - ax, by - ay
            el2 = ex * ex + ey * ey
            if el2 > 1e-24:
                t = ((x - ax) * ex + (y - ay) * ey) / el2
                if -1e-11 <= t <= 1.0 + 1e-11:
                    proj_x, proj_y = ax + t * ex, ay + t * ey
                    if math.hypot(x - proj_x, y - proj_y) < 1e-11:
                        return False
        for poly in self.solids:
            if _point_in_open_convex_poly(x, y, poly):
                return True
        return False


def _point_in_open_convex_poly(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    sign = 0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) <= 1e-13 * max(1.0, math.hypot(x2 - x1, y2 - y1)):
            return False
        s = 1 if cross > 0 else -1
        if sign == 0:
            sign = s
        elif sign != s:
            return False
    return sign != 0


@dataclass
class CellVertex2D:
    vid: int
    level: int
    cell_ij: Tuple[int, int]
    box: Tuple[float, float, float, float]
    polys: List[List[Tuple[float, float]]]
    area: float
    quad_pts: np.ndarray  # (Q, 2)
    quad_wts: np.ndarray  # (Q,)
    is_uncut: bool
    tip_seg: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None


@dataclass
class FaceEdge2D:
    u: int
    v: int
    axis: int  # 0 = vertical face (x = const), 1 = horizontal face (y = const)
    coord: float
    intervals: List[Tuple[float, float]]
    length: float


@dataclass
class LevelGraph2D:
    level: int
    nx: int
    ny: int
    hx: float
    hy: float
    bbox: Tuple[float, float, float, float]
    vertices: List[CellVertex2D]
    cell_to_verts: dict  # (i, j) -> list[int]
    edges: List[FaceEdge2D]
    adj: dict  # vid -> list[(nbr_vid, FaceEdge2D)]

    def induced_components(self, cells: Iterable[Tuple[int, int]]) -> List[List[int]]:
        """Connected components of G_l induced by vertices belonging to `cells`."""
        allowed = set()
        for ij in cells:
            for vid in self.cell_to_verts.get(ij, ()):
                allowed.add(vid)
        seen = set()
        comps: List[List[int]] = []
        for start in sorted(allowed):
            if start in seen:
                continue
            comp = []
            q = deque([start])
            seen.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nbr, _ in self.adj[cur]:
                    if nbr in allowed and nbr not in seen:
                        seen.add(nbr)
                        q.append(nbr)
            comps.append(sorted(comp))
        return comps


def _clip_cell_exact(
    domain: Domain2D,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    quad_order: int = 6,
) -> List[Tuple[List[List[Tuple[float, float]]], float, np.ndarray, np.ndarray, Optional[Tuple]]]:
    """Return exact open connected pieces inside cell [x0,x1]x[y0,y1]."""
    bary, bw = triangle_gauss_rule(quad_order)

    if domain.custom_contains is not None:
        # Sub-grid connectivity + adaptive quadrature for curved test domains (E6)
        sub = 16
        dx, dy = (x1 - x0) / sub, (y1 - y0) / sub
        mask = np.zeros((sub, sub), dtype=bool)
        for j in range(sub):
            yc = y0 + (j + 0.5) * dy
            for i in range(sub):
                xc = x0 + (i + 0.5) * dx
                mask[i, j] = domain.contains_open(xc, yc)
        lab = np.full((sub, sub), -1, dtype=int)
        pieces = []
        cid = 0
        for i in range(sub):
            for j in range(sub):
                if not mask[i, j] or lab[i, j] >= 0:
                    continue
                q = deque([(i, j)])
                lab[i, j] = cid
                cells_c = []
                while q:
                    ci, cj = q.popleft()
                    cells_c.append((ci, cj))
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < sub and 0 <= nj < sub and mask[ni, nj] and lab[ni, nj] < 0:
                            lab[ni, nj] = cid
                            q.append((ni, nj))
                # 2x2 Gauss per active subcell
                g1p, g1w = _gauss_1d(2)
                qpts, qwts = [], []
                for ci, cj in cells_c:
                    sx0, sy0 = x0 + ci * dx, y0 + cj * dy
                    for a in range(2):
                        for b in range(2):
                            qpts.append((sx0 + g1p[a] * dx, sy0 + g1p[b] * dy))
                            qwts.append(g1w[a] * g1w[b] * dx * dy)
                area = len(cells_c) * dx * dy
                polys = [
                    [(x0 + ci * dx, y0 + cj * dy), (x0 + (ci + 1) * dx, y0 + cj * dy),
                     (x0 + (ci + 1) * dx, y0 + (cj + 1) * dy), (x0 + ci * dx, y0 + (cj + 1) * dy)]
                    for ci, cj in cells_c
                ]
                pieces.append((polys, area, np.asarray(qpts), np.asarray(qwts), None))
                cid += 1
        return pieces

    pieces_polys: List[Tuple[List[Tuple[float, float]], Optional[Tuple]]] = []
    for solid in domain.solids:
        clipped = clip_polygon_box(solid, x0, x1, y0, y1)
        if not clipped:
            continue
        cur_list: List[Tuple[List[Tuple[float, float]], Optional[Tuple]]] = [(clipped, None)]
        for slit in domain.slits:
            nxt_list: List[Tuple[List[Tuple[float, float]], Optional[Tuple]]] = []
            for poly, tip in cur_list:
                subs, new_tip = _split_convex_poly_by_slit(poly, slit)
                for s in subs:
                    nxt_list.append((s, new_tip if new_tip is not None else tip))
            cur_list = nxt_list
        pieces_polys.extend(cur_list)

    if not pieces_polys:
        return []

    # Merge any two pieces that share positive interior overlap or positive-measure shared chord
    # (for multiple abutting convex solids inside one cell)
    n_p = len(pieces_polys)
    parent = list(range(n_p))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Check if two pieces share a boundary edge NOT on any slit
    for a in range(n_p):
        pa, _ = pieces_polys[a]
        for b in range(a + 1, n_p):
            pb, _ = pieces_polys[b]
            if _polys_share_open_edge(pa, pb, domain.slits):
                union(a, b)

    groups: dict = {}
    for idx, (poly, tip) in enumerate(pieces_polys):
        r = find(idx)
        groups.setdefault(r, []).append((poly, tip))

    out = []
    for grp in groups.values():
        plist = [p for p, _ in grp]
        qpts_all = []
        qwts_all = []
        area_tot = 0.0
        tip0 = grp[0][1]
        for poly, tip in grp:
            a = abs(_poly_area(poly))
            area_tot += a
            for p0, p1, p2 in triangulate_polygon_with_optional_tip(poly, tip):
                ta = abs(_poly_area([p0, p1, p2]))
                pts = bary[:, 0:1] * np.asarray(p0) + bary[:, 1:2] * np.asarray(p1) + bary[:, 2:3] * np.asarray(p2)
                qpts_all.append(pts)
                qwts_all.append(bw * ta)
        if area_tot > 1e-15:
            out.append((plist, area_tot, np.vstack(qpts_all), np.concatenate(qwts_all), tip0))
    return out


def _polys_share_open_edge(
    pa: Sequence[Tuple[float, float]],
    pb: Sequence[Tuple[float, float]],
    slits: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> bool:
    for i in range(len(pa)):
        a1, a2 = pa[i], pa[(i + 1) % len(pa)]
        ax, ay = a2[0] - a1[0], a2[1] - a1[1]
        la = math.hypot(ax, ay)
        if la < 1e-13:
            continue
        tx, ty = ax / la, ay / la
        nx, ny = -ty, tx
        c = nx * a1[0] + ny * a1[1]
        sa1, sa2 = tx * a1[0] + ty * a1[1], tx * a2[0] + ty * a2[1]
        alo, ahi = min(sa1, sa2), max(sa1, sa2)
        for j in range(len(pb)):
            b1, b2 = pb[j], pb[(j + 1) % len(pb)]
            if abs(nx * b1[0] + ny * b1[1] - c) < 1e-11 and abs(nx * b2[0] + ny * b2[1] - c) < 1e-11:
                sb1, sb2 = tx * b1[0] + ty * b1[1], tx * b2[0] + ty * b2[1]
                ov_lo = max(alo, min(sb1, sb2))
                ov_hi = min(ahi, max(sb1, sb2))
                if ov_hi - ov_lo > 1e-12:
                    # Subtract any collinear slit
                    rem = [(ov_lo, ov_hi)]
                    for (sx1, sy1), (sx2, sy2) in slits:
                        if abs(nx * sx1 + ny * sy1 - c) < 1e-11 and abs(nx * sx2 + ny * sy2 - c) < 1e-11:
                            ss1, ss2 = tx * sx1 + ty * sy1, tx * sx2 + ty * sy2
                            rem = _subtract_intervals(rem, min(ss1, ss2), max(ss1, ss2))
                    if sum(hi - lo for lo, hi in rem) > 1e-12:
                        return True
    return False


def build_exact_graph_2d(
    domain: Domain2D,
    nx0: int,
    ny0: int,
    level: int,
    quad_order: int = 6,
) -> LevelGraph2D:
    """Build exact Level-l Cell-Component Graph G_l on dyadic grid 2^l * (nx0, ny0)."""
    scale = 1 << level
    nx, ny = nx0 * scale, ny0 * scale
    x0, x1, y0, y1 = domain.bbox
    hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
    cell_area = hx * hy

    vertices: List[CellVertex2D] = []
    cell_to_verts: dict = {}
    for j in range(ny):
        cy0, cy1 = y0 + j * hy, y0 + (j + 1) * hy
        for i in range(nx):
            cx0, cx1 = x0 + i * hx, x0 + (i + 1) * hx
            pieces = _clip_cell_exact(domain, cx0, cx1, cy0, cy1, quad_order=quad_order)
            vids = []
            for polys, area, qpts, qwts, tip in pieces:
                vid = len(vertices)
                is_uncut = abs(area - cell_area) <= 1e-11 * cell_area and tip is None
                vertices.append(
                    CellVertex2D(
                        vid=vid,
                        level=level,
                        cell_ij=(i, j),
                        box=(cx0, cx1, cy0, cy1),
                        polys=polys,
                        area=area,
                        quad_pts=qpts,
                        quad_wts=qwts,
                        is_uncut=is_uncut,
                        tip_seg=tip,
                    )
                )
                vids.append(vid)
            if vids:
                cell_to_verts[(i, j)] = vids

    edges: List[FaceEdge2D] = []
    adj: dict = {v.vid: [] for v in vertices}

    def add_face_edges(v1_list: List[int], v2_list: List[int], axis: int, coord: float) -> None:
        if not v1_list or not v2_list:
            return
        if domain.custom_contains is not None:
            # Sample along face strictly inside Omega
            t_lo = (y0 if axis == 0 else x0)
            t_hi = (y1 if axis == 0 else x1)
            # Determine cell span from first vertex box
            b = vertices[v1_list[0]].box
            t_lo, t_hi = (b[2], b[3]) if axis == 0 else (b[0], b[1])
            for v1 in v1_list:
                iv1 = _face_trace_intervals(vertices[v1].polys, axis, coord, domain.slits)
                for v2 in v2_list:
                    iv2 = _face_trace_intervals(vertices[v2].polys, axis, coord, domain.slits)
                    ovs = []
                    for a0, a1 in iv1:
                        for b0, b1 in iv2:
                            lo, hi = max(a0, b0), min(a1, b1)
                            if hi - lo > 1e-12:
                                ovs.append((lo, hi))
                    if ovs:
                        # Filter out points not in open Omega (in case of slit)
                        kept = []
                        for lo, hi in ovs:
                            mid = 0.5 * (lo + hi)
                            px, py = (coord, mid) if axis == 0 else (mid, coord)
                            if domain.contains_open(px, py):
                                kept.append((lo, hi))
                        length = sum(hi - lo for lo, hi in kept)
                        if length > 1e-12:
                            e = FaceEdge2D(u=v1, v=v2, axis=axis, coord=coord, intervals=kept, length=length)
                            edges.append(e)
                            adj[v1].append((v2, e))
                            adj[v2].append((v1, e))
            return

        for v1 in v1_list:
            iv1 = _face_trace_intervals(vertices[v1].polys, axis, coord, domain.slits)
            if not iv1:
                continue
            for v2 in v2_list:
                iv2 = _face_trace_intervals(vertices[v2].polys, axis, coord, domain.slits)
                if not iv2:
                    continue
                ovs: List[Tuple[float, float]] = []
                for a0, a1 in iv1:
                    for b0, b1 in iv2:
                        lo, hi = max(a0, b0), min(a1, b1)
                        if hi - lo > 1e-12:
                            ovs.append((lo, hi))
                length = sum(hi - lo for lo, hi in ovs)
                if length > 1e-12:
                    e = FaceEdge2D(u=v1, v=v2, axis=axis, coord=coord, intervals=ovs, length=length)
                    edges.append(e)
                    adj[v1].append((v2, e))
                    adj[v2].append((v1, e))

    for j in range(ny):
        for i in range(nx):
            v1s = cell_to_verts.get((i, j), [])
            if not v1s:
                continue
            if i + 1 < nx:
                add_face_edges(v1s, cell_to_verts.get((i + 1, j), []), axis=0, coord=x0 + (i + 1) * hx)
            if j + 1 < ny:
                add_face_edges(v1s, cell_to_verts.get((i, j + 1), []), axis=1, coord=y0 + (j + 1) * hy)

    return LevelGraph2D(
        level=level,
        nx=nx,
        ny=ny,
        hx=hx,
        hy=hy,
        bbox=domain.bbox,
        vertices=vertices,
        cell_to_verts=cell_to_verts,
        edges=edges,
        adj=adj,
    )


def build_voxel_graph_2d(
    domain: Domain2D,
    nx0: int,
    ny0: int,
    level: int = 0,
    voxels: int = 8,
    quad_order: int = 4,
) -> LevelGraph2D:
    """Baseline sub-cell voxel-split graph (e.g. 8x8, mirroring component_split.rs) for E1 ablation."""
    scale = 1 << level
    nx, ny = nx0 * scale, ny0 * scale
    x0, x1, y0, y1 = domain.bbox
    hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
    dx, dy = hx / voxels, hy / voxels

    vertices: List[CellVertex2D] = []
    cell_to_verts: dict = {}
    labels_per_cell: dict = {}
    g1p, g1w = _gauss_1d(max(2, quad_order // 2))

    for j in range(ny):
        cy0, cy1 = y0 + j * hy, y0 + (j + 1) * hy
        for i in range(nx):
            cx0, cx1 = x0 + i * hx, x0 + (i + 1) * hx
            # Corner OR centre rule mirroring component_split.rs:104-125
            corner = np.zeros((voxels + 1, voxels + 1), dtype=bool)
            for b in range(voxels + 1):
                for a in range(voxels + 1):
                    corner[a, b] = domain.contains_open(cx0 + a * dx, cy0 + b * dy)
            inside = np.zeros((voxels, voxels), dtype=bool)
            for b in range(voxels):
                for a in range(voxels):
                    inside[a, b] = (
                        corner[a, b]
                        or corner[a + 1, b]
                        or corner[a, b + 1]
                        or corner[a + 1, b + 1]
                        or domain.contains_open(cx0 + (a + 0.5) * dx, cy0 + (b + 0.5) * dy)
                    )
            lab = np.full((voxels, voxels), -1, dtype=int)
            vids = []
            for b in range(voxels):
                for a in range(voxels):
                    if not inside[a, b] or lab[a, b] >= 0:
                        continue
                    vid = len(vertices)
                    q = deque([(a, b)])
                    lab[a, b] = vid
                    vcells = []
                    while q:
                        ca, cb = q.popleft()
                        vcells.append((ca, cb))
                        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            na, nb = ca + da, cb + db
                            if 0 <= na < voxels and 0 <= nb < voxels and inside[na, nb] and lab[na, nb] < 0:
                                lab[na, nb] = vid
                                q.append((na, nb))
                    # Voxel-level Gauss quadrature
                    qpts, qwts = [], []
                    for ca, cb in vcells:
                        sx0, sy0 = cx0 + ca * dx, cy0 + cb * dy
                        for p0 in range(len(g1p)):
                            for p1 in range(len(g1p)):
                                qpts.append((sx0 + g1p[p0] * dx, sy0 + g1p[p1] * dy))
                                qwts.append(g1w[p0] * g1w[p1] * dx * dy)
                    area = len(vcells) * dx * dy
                    vertices.append(
                        CellVertex2D(
                            vid=vid,
                            level=level,
                            cell_ij=(i, j),
                            box=(cx0, cx1, cy0, cy1),
                            polys=[],
                            area=area,
                            quad_pts=np.asarray(qpts),
                            quad_wts=np.asarray(qwts),
                            is_uncut=(len(vcells) == voxels * voxels),
                        )
                    )
                    vids.append(vid)
            if vids:
                cell_to_verts[(i, j)] = vids
                labels_per_cell[(i, j)] = lab

    edges: List[FaceEdge2D] = []
    adj: dict = {v.vid: [] for v in vertices}
    for j in range(ny):
        for i in range(nx):
            if (i, j) not in labels_per_cell:
                continue
            l1 = labels_per_cell[(i, j)]
            if i + 1 < nx and (i + 1, j) in labels_per_cell:
                l2 = labels_per_cell[(i + 1, j)]
                pairs: dict = {}
                for b in range(voxels):
                    u, v = int(l1[voxels - 1, b]), int(l2[0, b])
                    if u >= 0 and v >= 0:
                        pairs.setdefault((u, v), []).append((y0 + j * hy + b * dy, y0 + j * hy + (b + 1) * dy))
                for (u, v), ivs in pairs.items():
                    e = FaceEdge2D(u=u, v=v, axis=0, coord=x0 + (i + 1) * hx, intervals=ivs, length=len(ivs) * dy)
                    edges.append(e)
                    adj[u].append((v, e))
                    adj[v].append((u, e))
            if j + 1 < ny and (i, j + 1) in labels_per_cell:
                l2 = labels_per_cell[(i, j + 1)]
                pairs = {}
                for a in range(voxels):
                    u, v = int(l1[a, voxels - 1]), int(l2[a, 0])
                    if u >= 0 and v >= 0:
                        pairs.setdefault((u, v), []).append((x0 + i * hx + a * dx, x0 + i * hx + (a + 1) * dx))
                for (u, v), ivs in pairs.items():
                    e = FaceEdge2D(u=u, v=v, axis=1, coord=y0 + (j + 1) * hy, intervals=ivs, length=len(ivs) * dx)
                    edges.append(e)
                    adj[u].append((v, e))
                    adj[v].append((u, e))

    return LevelGraph2D(
        level=level,
        nx=nx,
        ny=ny,
        hx=hx,
        hy=hy,
        bbox=domain.bbox,
        vertices=vertices,
        cell_to_verts=cell_to_verts,
        edges=edges,
        adj=adj,
    )


@dataclass
class GraphPoset2D:
    levels: List[LevelGraph2D]
    pi: List[List[int]]  # pi[l][child_vid] = parent_vid in levels[l] (l = 0..L-1)
    children_of: List[List[List[int]]]  # children_of[l][parent_vid] = list of child_vid in levels[l+1]


def build_graph_poset_2d(
    domain: Domain2D,
    nx0: int,
    ny0: int,
    max_level: int,
    quad_order: int = 6,
) -> GraphPoset2D:
    levels = [build_exact_graph_2d(domain, nx0, ny0, l, quad_order=quad_order) for l in range(max_level + 1)]
    pi: List[List[int]] = []
    children_of: List[List[List[int]]] = []
    for l in range(max_level):
        gl = levels[l]
        gl1 = levels[l + 1]
        p_map = [-1] * len(gl1.vertices)
        c_map: List[List[int]] = [[] for _ in gl.vertices]
        for cv in gl1.vertices:
            ci, cj = cv.cell_ij
            pi_ij = (ci // 2, cj // 2)
            cand = gl.cell_to_verts.get(pi_ij, [])
            if len(cand) == 1:
                p_vid = cand[0]
            else:
                # Find parent polygon containing child's quadrature centroid
                qx = float(np.mean(cv.quad_pts[:, 0]))
                qy = float(np.mean(cv.quad_pts[:, 1]))
                p_vid = cand[0]
                best_dist = 1e18
                for pv in cand:
                    for poly in gl.vertices[pv].polys:
                        if _point_in_open_convex_poly(qx, qy, poly):
                            p_vid = pv
                            best_dist = -1.0
                            break
                        cx, cy = _poly_centroid(poly)
                        d = math.hypot(qx - cx, qy - cy)
                        if d < best_dist:
                            best_dist = d
                            p_vid = pv
                    if best_dist < 0:
                        break
            p_map[cv.vid] = p_vid
            c_map[p_vid].append(cv.vid)
        pi.append(p_map)
        children_of.append(c_map)
    return GraphPoset2D(levels=levels, pi=pi, children_of=children_of)


# ---------- 3D Stacked-Slab Exact Graph Poset (for Experiment E7) ----------

@dataclass
class CellVertex3D:
    vid: int
    level: int
    cell_ijk: Tuple[int, int, int]
    box: Tuple[float, float, float, float, float, float]
    sub_box: Tuple[float, float, float, float, float, float]  # exact clipped sub-box
    volume: float
    quad_pts: np.ndarray
    quad_wts: np.ndarray


@dataclass
class LevelGraph3D:
    level: int
    nx: int
    ny: int
    nz: int
    hx: float
    hy: float
    hz: float
    bbox: Tuple[float, float, float, float, float, float]
    vertices: List[CellVertex3D]
    cell_to_verts: dict
    adj: dict

    def induced_components(self, cells: Iterable[Tuple[int, int, int]]) -> List[List[int]]:
        allowed = {vid for ijk in cells for vid in self.cell_to_verts.get(ijk, ())}
        seen = set()
        comps: List[List[int]] = []
        for start in sorted(allowed):
            if start in seen:
                continue
            comp = []
            q = deque([start])
            seen.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nbr in self.adj[cur]:
                    if nbr in allowed and nbr not in seen:
                        seen.add(nbr)
                        q.append(nbr)
            comps.append(sorted(comp))
        return comps


@dataclass
class GraphPoset3D:
    levels: List[LevelGraph3D]
    pi: List[List[int]]
    children_of: List[List[List[int]]]


def build_box_poset_3d(
    bbox: Tuple[float, float, float, float, float, float],
    slabs: Sequence[Tuple[float, float, float, float, float, float]],
    nx0: int,
    ny0: int,
    nz0: int,
    max_level: int,
    quad_1d_n: int = 3,
) -> GraphPoset3D:
    """Exact 3D Cell-Component Graph Poset for disjoint axis-aligned slabs (handles delta_gap = 0)."""
    g1p, g1w = _gauss_1d(quad_1d_n)
    levels: List[LevelGraph3D] = []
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
                    vids = []
                    for sx0, sx1, sy0, sy1, sz0, sz1 in slabs:
                        ix0, ix1 = max(cx0, sx0), min(cx1, sx1)
                        iy0, iy1 = max(cy0, sy0), min(cy1, sy1)
                        iz0, iz1 = max(cz0, sz0), min(cz1, sz1)
                        if ix1 - ix0 > 1e-12 and iy1 - iy0 > 1e-12 and iz1 - iz0 > 1e-12:
                            dx, dy, dz = ix1 - ix0, iy1 - iy0, iz1 - iz0
                            px = ix0 + g1p * dx
                            py = iy0 + g1p * dy
                            pz = iz0 + g1p * dz
                            GX, GY, GZ = np.meshgrid(px, py, pz, indexing="ij")
                            WX, WY, WZ = np.meshgrid(g1w * dx, g1w * dy, g1w * dz, indexing="ij")
                            vid = len(verts)
                            verts.append(
                                CellVertex3D(
                                    vid=vid,
                                    level=l,
                                    cell_ijk=(i, j, k),
                                    box=(cx0, cx1, cy0, cy1, cz0, cz1),
                                    sub_box=(ix0, ix1, iy0, iy1, iz0, iz1),
                                    volume=dx * dy * dz,
                                    quad_pts=np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()]),
                                    quad_wts=(WX * WY * WZ).ravel(),
                                )
                            )
                            vids.append(vid)
                    if vids:
                        c2v[(i, j, k)] = vids
        adj = {v.vid: [] for v in verts}
        for (i, j, k), v1s in c2v.items():
            for d, dijk in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
                nb_ijk = (i + dijk[0], j + dijk[1], k + dijk[2])
                for u in v1s:
                    bu = verts[u].sub_box
                    for v in c2v.get(nb_ijk, ()):
                        bv = verts[v].sub_box
                        # Must actually touch the shared face x_d = face_coord on BOTH sides!
                        face_coord = [x0 + (i + 1) * hx, y0 + (j + 1) * hy, z0 + (k + 1) * hz][d]
                        if abs(bu[2 * d + 1] - face_coord) > 1e-12 or abs(bv[2 * d] - face_coord) > 1e-12:
                            continue
                        # Positive 2D face overlap in the two transverse directions
                        dims = [0, 1, 2]
                        dims.remove(d)
                        ov = 1.0
                        for td in dims:
                            ov *= max(0.0, min(bu[2 * td + 1], bv[2 * td + 1]) - max(bu[2 * td], bv[2 * td]))
                        if ov > 1e-13:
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
                if pb[0] - 1e-12 <= cx <= pb[1] + 1e-12 and pb[2] - 1e-12 <= cy <= pb[3] + 1e-12 and pb[4] - 1e-12 <= cz <= pb[5] + 1e-12:
                    p_vid = pv
                    break
            p_map[cv.vid] = p_vid
            c_map[p_vid].append(cv.vid)
        pi.append(p_map)
        children_of.append(c_map)
    return GraphPoset3D(levels=levels, pi=pi, children_of=children_of)
