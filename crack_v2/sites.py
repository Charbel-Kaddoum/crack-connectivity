"""Marked sites built from REFERENCE masks only (never from predictions).

continuity site : two anchors on the same annotated crack, joined by about
                  `length` skeleton steps. A prediction is "continuous" if an
                  8-connected predicted path joins both anchor disks in the crop.
separation site : anchors on two different annotated cracks that come within
                  `max_gap` pixels of each other. A prediction that joins them in
                  the crop is a "false_bridge". These need a human check, because
                  two annotated pieces can also be one crack with an annotation gap.
"""
from collections import deque

import numpy as np
from scipy import ndimage

from common import EIGHT, skeleton

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _bfs(skel, start):
    """Geodesic BFS over an 8-connected skeleton. Returns (dist dict, parent dict)."""
    h, w = skel.shape
    dist, parent = {start: 0}, {start: None}
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in OFFSETS:
            n = (y + dy, x + dx)
            if 0 <= n[0] < h and 0 <= n[1] < w and skel[n] and n not in dist:
                dist[n] = dist[(y, x)] + 1
                parent[n] = (y, x)
                q.append(n)
    return dist, parent


def longest_path(skel):
    """Approximate longest geodesic path (double BFS) on one connected skeleton."""
    pts = np.argwhere(skel)
    if len(pts) == 0:
        return []
    d0, _ = _bfs(skel, tuple(pts[0]))
    a = max(d0, key=d0.get)
    d1, parent = _bfs(skel, a)
    b = max(d1, key=d1.get)
    path, n = [], b
    while n is not None:
        path.append(n)
        n = parent[n]
    return path[::-1]


def _crop(points, shape, margin):
    ys, xs = [p[0] for p in points], [p[1] for p in points]
    return dict(y0=max(0, min(ys) - margin), y1=min(shape[0], max(ys) + margin + 1),
                x0=max(0, min(xs) - margin), x1=min(shape[1], max(xs) + margin + 1))


def continuity_sites(ref, length=80, per_image=2, margin=15, radius=3):
    labels, n = ndimage.label(ref, EIGHT)
    if n == 0:
        return []
    sizes = ndimage.sum(ref, labels, range(1, n + 1))
    sites = []
    for lab in np.argsort(sizes)[::-1] + 1:
        if len(sites) >= per_image:
            break
        comp = labels == lab
        path = longest_path(skeleton(comp) & comp)
        if len(path) < length + 1:
            continue
        mid = len(path) // 2
        seg = path[max(0, mid - length // 2): max(0, mid - length // 2) + length + 1]
        (ay, ax), (by, bx) = seg[0], seg[-1]
        box = _crop(seg, ref.shape, margin)
        sl = np.s_[box["y0"]:box["y1"], box["x0"]:box["x1"]]
        cl, _ = ndimage.label(ref[sl], EIGHT)
        if cl[ay - box["y0"], ax - box["x0"]] != cl[by - box["y0"], bx - box["x0"]]:
            continue
        sites.append(dict(kind="continuity", ax=int(ax), ay=int(ay), bx=int(bx), by=int(by),
                          radius=radius, gap=0.0, **{k: int(v) for k, v in box.items()}))
    return sites


def _endpoints(sk):
    n = ndimage.convolve(sk.astype(np.uint8), EIGHT.astype(np.uint8), mode="constant") - sk
    return sk & (n == 1)


def _is_tip(point, endpoints, reach=4):
    y, x = point
    win = endpoints[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1]
    return bool(win.any())


TYPE_ORDER = {"side-side": 0, "tip-side": 1, "tip-tip": 2}


def separation_candidates(ref, min_gap=2.0, max_gap=25.0, min_pixels=30, min_skel=12,
                          per_image=3, margin=20, radius=3):
    """Pairs of different annotated cracks that come close.

    'type' says where each anchor sits on its own crack: a tip (skeleton end) or a
    side. tip-tip pairs are usually ONE crack with a break in the annotation;
    side-side pairs (parallel cracks) are the clearest real separations. Candidates
    are ordered side-side, tip-side, tip-tip, then by gap.
    """
    labels, n = ndimage.label(ref, EIGHT)
    comps = []
    for lab in range(1, n + 1):
        comp = labels == lab
        sk = skeleton(comp) & comp
        if comp.sum() >= min_pixels and sk.sum() >= min_skel:
            comps.append((lab, comp, sk))
    cands = []
    for i in range(len(comps)):
        la, ca, sa = comps[i]
        dist_a = ndimage.distance_transform_edt(~ca)
        for j in range(i + 1, len(comps)):
            lb, cb, sb = comps[j]
            gap = float(dist_a[cb].min())
            if not (min_gap <= gap <= max_gap):
                continue
            # anchor on each skeleton, at the point closest to the other crack
            db = ndimage.distance_transform_edt(~cb)
            pa = np.argwhere(sa)[np.argmin(db[sa])]
            pb = np.argwhere(sb)[np.argmin(dist_a[sb])]
            # anchor disks must not touch the other crack
            if db[tuple(pa)] <= radius or dist_a[tuple(pb)] <= radius:
                continue
            box = _crop([tuple(pa), tuple(pb)], ref.shape, margin)
            tips = _is_tip(tuple(pa), _endpoints(sa)) + _is_tip(tuple(pb), _endpoints(sb))
            kind = ("side-side", "tip-side", "tip-tip")[tips]
            cands.append(dict(kind="separation", type=kind, ax=int(pa[1]), ay=int(pa[0]), bx=int(pb[1]),
                              by=int(pb[0]), radius=radius, gap=round(gap, 2),
                              **{k: int(v) for k, v in box.items()}))
    cands.sort(key=lambda s: (TYPE_ORDER[s["type"]], s["gap"]))
    return cands[:per_image]
