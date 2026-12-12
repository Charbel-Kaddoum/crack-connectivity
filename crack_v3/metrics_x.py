"""Extra metrics: tip-aware merges (a merge only counts if the joined annotation pieces are NOT a
tip-to-tip break of one crack), and a GT-only 'same-crack' graph."""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
EIGHT = np.ones((3, 3), bool)

def gt_groups(ref, tol=2, tiptip_max=15.0, tip_reach=4):
    """Tolerant groups (as in common.component_metrics) and a union-find over groups that are
    tip-to-tip within tiptip_max px (likely one physical crack drawn in pieces)."""
    grouped, n = ndimage.label(ndimage.binary_dilation(ref, EIGHT, iterations=tol), EIGHT)
    g = grouped * ref
    parent = list(range(n + 1))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    if n >= 2:
        sk = skeletonize(ref)
        nb = ndimage.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - sk
        tips = np.argwhere(sk & (nb == 1))
        tip_g = g[tips[:, 0], tips[:, 1]] if len(tips) else np.array([])
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                if tip_g[i] == tip_g[j] or tip_g[i] == 0 or tip_g[j] == 0: continue
                d = np.hypot(*(tips[i] - tips[j]))
                if d <= tiptip_max:
                    a, b = find(tip_g[i]), find(tip_g[j])
                    if a != b: parent[a] = b
    cls = np.array([find(i) for i in range(n + 1)])
    return grouped, n, cls

def tip_aware_merges(pred, ref, cache=None):
    grouped, n, cls = cache if cache is not None else gt_groups(ref)
    pl, npd = ndimage.label(pred, EIGHT)
    both = (grouped > 0) & ref & (pl > 0)
    if not both.any(): return 0, 0
    pairs = np.unique(grouped[both].astype(np.int64) * (npd + 1) + pl[both])
    gr, pp = pairs // (npd + 1), pairs % (npd + 1)
    tol = sum(1 for p in np.unique(pp) if len(np.unique(gr[pp == p])) >= 2)
    tipaware = sum(1 for p in np.unique(pp) if len(np.unique(cls[gr[pp == p]])) >= 2)
    return tol, tipaware
