"""Learned endpoint linker (the instructor's 'local classifier that decides whether two endpoints
should be connected'). Candidates: each skeleton endpoint of a predicted piece vs the nearest skeleton
point (and endpoints) of every other piece within R px. Features: distance, direction agreement,
network probability along the straight link, image darkness along the link, piece sizes.
Label (training only): both ends lie on the same tolerant reference crack group."""
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
EIGHT = np.ones((3, 3), bool)
R_MAX = 25
FEATS = ['dist', 'cos_e', 'cos_q', 'q_is_tip', 'p_min', 'p_mean', 'p_q25', 'dark_min', 'dark_mean',
         'len_e', 'len_q', 'p_end', 'width_e']

def _line(a, b):
    n = int(np.ceil(np.hypot(*(b - a)))) + 1
    ys = np.linspace(a[0], b[0], n).round().astype(int); xs = np.linspace(a[1], b[1], n).round().astype(int)
    return ys, xs

def candidates(prob, mask, grey):
    lab, n = ndimage.label(mask, EIGHT)
    sk = skeletonize(mask)
    nb = ndimage.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - sk
    tips = np.argwhere(sk & (nb == 1))
    skl = lab * sk
    sk_pts = {i: np.argwhere(skl == i) for i in range(1, n + 1)}
    sk_len = {i: len(v) for i, v in sk_pts.items()}
    tip_set = {tuple(t) for t in tips}
    bg = cv2.medianBlur(grey, 31).astype(np.float32)
    dark = bg - grey.astype(np.float32)
    ref_dark = max(float(np.median(dark[mask])) if mask.any() else 1.0, 1.0)
    dt = ndimage.distance_transform_edt(mask)
    def direction(p, comp):
        pts = sk_pts[comp]; d = np.hypot(*(pts - p).T); near = pts[(d <= 8) & (d > 0)]
        if len(near) == 0: return np.zeros(2)
        v = p - near.mean(0); nv = np.hypot(*v); return v / nv if nv > 0 else np.zeros(2)
    rows, pairs = [], []
    for e in tips:
        ce = lab[e[0], e[1]]
        if ce == 0: continue
        de = direction(e, ce)
        y0, y1, x0, x1 = max(0, e[0] - R_MAX), e[0] + R_MAX + 1, max(0, e[1] - R_MAX), e[1] + R_MAX + 1
        others = set(np.unique(lab[y0:y1, x0:x1])) - {0, ce}
        for cq in others:
            pts = sk_pts.get(cq)
            if pts is None or len(pts) == 0: continue
            d = np.hypot(*(pts - e).T)
            cand = [pts[d.argmin()]]
            cand += [p for p, dd in zip(pts, d) if dd <= R_MAX and tuple(p) in tip_set and not np.array_equal(p, cand[0])]
            for q in cand:
                dist = float(np.hypot(*(q - e)))
                if dist > R_MAX or dist < 1.5: continue
                v = (q - e) / dist
                q_tip = tuple(q) in tip_set
                dq = direction(q, cq) if q_tip else np.zeros(2)
                ys, xs = _line(e, q)
                pl = prob[ys, xs]; dl = dark[ys, xs] / ref_dark
                rows.append([dist, float(de @ v), float(dq @ -v), float(q_tip), pl.min(), pl.mean(), np.percentile(pl, 25),
                             dl.min(), dl.mean(), np.log1p(sk_len[ce]), np.log1p(sk_len[cq]), prob[e[0], e[1]], dt[e[0], e[1]]])
                pairs.append((e, q))
    return np.array(rows, np.float32).reshape(-1, len(FEATS)), pairs

def labels_for(pairs, grouped_ref, tol=3):
    """1 if both ends are within tol px of the same tolerant reference group."""
    g = grouped_ref
    out = []
    for e, q in pairs:
        ge = g[max(0, e[0]-tol):e[0]+tol+1, max(0, e[1]-tol):e[1]+tol+1]; gq = g[max(0, q[0]-tol):q[0]+tol+1, max(0, q[1]-tol):q[1]+tol+1]
        se = set(np.unique(ge)) - {0}; sq = set(np.unique(gq)) - {0}
        out.append(int(bool(se & sq)))
    return np.array(out)

def apply_links(mask, pairs, scores, tau, width=2):
    """Draw accepted links, best first, at most one link per endpoint."""
    out = mask.copy().astype(np.uint8); used = set()
    for i in np.argsort(-scores):
        if scores[i] < tau: break
        e, q = pairs[i]
        if tuple(e) in used: continue
        cv2.line(out, (int(e[1]), int(e[0])), (int(q[1]), int(q[0])), 1, width)
        used.add(tuple(e)); used.add(tuple(q))
    return out.astype(bool)
