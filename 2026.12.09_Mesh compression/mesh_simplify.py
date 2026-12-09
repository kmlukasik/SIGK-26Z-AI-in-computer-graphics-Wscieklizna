"""Vertex-clustering mesh simplification (numpy / scipy only)

Idea: keep K selected vertices, merge every other vertex into the nearest kept vertex ALONG THE MESH GRAPH
(multi-source Dijkstra), rewrite the faces, drop degenerate and duplicate faces. The result is a valid, smaller mesh
whose size is controlled by K - unlike QEM it reaches the face budget exactly (up to the binary search resolution).

The only thing that has to be decided is WHICH vertices to keep. This file has classical selectors (random,
farthest point sampling, curvature-weighted farthest point sampling). In step 5 a neural network replaces them
(it predicts a per-vertex importance score and a position offset); the reconstruction code stays the same.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def unique_edges(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def edge_graph(V, F):
    """Symmetric sparse graph of mesh edges, weighted by edge length (never exactly 0)."""
    e = unique_edges(F)
    w = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-9)
    n = len(V)
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])      # area-weighted face normals
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def curvature_proxy(V, F):
    """Mean over neighbours of (1 - cos angle between vertex normals): ~0 on flat regions, large at edges/corners."""
    vn = vertex_normals(V, F)
    e = unique_edges(F)
    bad = 1.0 - np.sum(vn[e[:, 0]] * vn[e[:, 1]], axis=1)
    acc, cnt = np.zeros(len(V)), np.zeros(len(V))
    for k in range(2):
        np.add.at(acc, e[:, k], bad)
        np.add.at(cnt, e[:, k], 1)
    return acc / np.maximum(cnt, 1)


def random_order(n_vertices, k, seed=0):
    return np.random.default_rng(seed).permutation(n_vertices)[:k]


def fps_order(V, k, weights=None, alpha=1.0):
    """(Weighted) farthest point sampling. Returns the first k picks in order, so any prefix is a valid selection.
    Next pick = argmax of  d(i, picked)^alpha * weights[i]. weights=None -> plain FPS (spreads points evenly)."""
    n = len(V)
    k = min(k, n)
    start = int(np.argmax(np.linalg.norm(V - V.mean(0), axis=1))) if weights is None else int(np.argmax(weights))
    order = np.empty(k, dtype=np.int64)
    d = np.full(n, np.inf)
    cur = start
    for i in range(k):
        order[i] = cur
        d = np.minimum(d, np.linalg.norm(V - V[cur], axis=1))
        score = d ** alpha if weights is None else (d ** alpha) * weights
        cur = int(np.argmax(score))
    return order


def curvature_fps_order(V, F, k, alpha=1.0, eps=0.05):
    """FPS biased towards high-curvature vertices: weights = eps + normalized curvature."""
    c = curvature_proxy(V, F)
    w = eps + c / max(c.max(), 1e-12)
    return fps_order(V, k, weights=w, alpha=alpha)


def cluster_mesh(V, F, keep, position='keep', graph=None):
    """Simplify (V, F) keeping the vertices `keep`; the other vertices are merged into the nearest kept vertex
    along the mesh. position: 'keep' (original coordinates of the kept vertices) or 'centroid' (mean of the cluster).
    Every connected component must contain at least one kept vertex (use simplify_to_faces, which ensures it).
    Returns (vertices, faces, original_vertex_ids)."""
    keep = np.asarray(keep, dtype=np.int64)
    g = graph if graph is not None else edge_graph(V, F)
    _, _, src = dijkstra(g, directed=False, indices=keep, min_only=True, return_predecessors=True)
    new_id = -np.ones(len(V), dtype=np.int64)
    new_id[keep] = np.arange(len(keep))
    cluster = new_id[src]
    if (cluster < 0).any():
        raise ValueError('some vertices are not connected to any kept vertex')

    nf = cluster[F]
    nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]     # degenerate faces
    _, idx = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)                  # duplicate faces
    nf = nf[np.sort(idx)]

    if position == 'centroid':
        sums = np.zeros((len(keep), 3))
        cnt = np.zeros(len(keep))
        np.add.at(sums, cluster, V)
        np.add.at(cnt, cluster, 1)
        new_v = sums / cnt[:, None]
    else:
        new_v = V[keep].copy()

    used = np.unique(nf)                                                                 # drop unreferenced vertices
    remap = -np.ones(len(keep), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return new_v[used], remap[nf], keep[used]          # vertices, faces, ORIGINAL id of every output vertex


def simplify_to_faces(V, F, order, target_faces, position='keep'):
    """Choose K (binary search over prefixes of `order`) so that the simplified mesh has ~target_faces faces.
    `order` is a priority order of vertices (e.g. from fps_order); prefixes of it are the candidate selections.
    Returns (vertices, faces, info)."""
    g = edge_graph(V, F)
    ncomp, comp = connected_components(g, directed=False)
    # one representative per connected component, so that every component keeps at least one vertex
    first_pos = {}
    for pos, v in enumerate(order):
        first_pos.setdefault(int(comp[v]), int(v))
    rep = np.array([first_pos.get(c, int(np.flatnonzero(comp == c)[0])) for c in range(ncomp)], dtype=np.int64)

    cache = {}

    def build(K):
        if K not in cache:
            keep = np.unique(np.concatenate([order[:K], rep[~np.isin(np.arange(ncomp), comp[order[:K]])]]))
            cache[K] = cluster_mesh(V, F, keep, position, graph=g)
        return cache[K]

    lo, hi = 1, len(order)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(build(mid)[1]) >= target_faces:
            hi = mid
        else:
            lo = mid + 1
    K = lo
    if K > 1 and abs(len(build(K - 1)[1]) - target_faces) < abs(len(build(K)[1]) - target_faces):
        K -= 1
    v, f, vid = build(K)
    return v, f, {'K': K, 'faces': len(f), 'target_faces': target_faces, 'components': int(ncomp), 'orig_index': vid}


from scipy.sparse import diags
from scipy.spatial import cKDTree


def sample_surface(V, F, n, seed=0, return_face=False):
    """Area-weighted uniform sample of n points on a triangle mesh (optionally with the face index of every point)."""
    rng = np.random.default_rng(seed)
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2.0
    idx = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    t = tri[idx]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return (pts, idx) if return_face else pts


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def approx_vertex_errors(V, F, v_out, f_out, n_samples=20000, seed=0):
    """Distance from every ORIGINAL vertex to the simplified surface (KD-tree on a dense sample; fast approximation)."""
    s_out = sample_surface(v_out, f_out, n_samples, seed)
    e, _ = cKDTree(s_out).query(V)
    return e


def smooth_on_graph(x, graph, iterations=2):
    """Average a per-vertex quantity with its neighbours (spreads local information to the surroundings)."""
    a = graph.copy()
    a.data[:] = 1.0
    deg = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1.0)
    p = diags(1.0 / deg) @ a
    for _ in range(iterations):
        x = 0.5 * x + 0.5 * (p @ x)
    return x


def saliency_teacher(V, F, ratios=(0.02, 0.05, 0.10), mix=0.5, smooth_iters=2, n_samples=20000, seed=0):
    """Per-vertex importance in (0, 1] used as the TRAINING TARGET of the network's importance head.
    Saliency = how far the vertex lies from coarse uniform simplifications of the same mesh (it needs the original
    surface, which the network does not see at test time; it has to guess it from the local geometry);
    mixed with the (normalized) curvature proxy: t = eps + mix * saliency + (1 - mix) * curvature."""
    g = edge_graph(V, F)
    kmax = min(len(V), max(50, int(0.5 * len(V))))
    order = fps_order(V, kmax)                                   # uniform FPS (prefixes = coarser/finer samplings)
    acc = np.zeros(len(V))
    for r in ratios:
        v_out, f_out, _ = simplify_to_faces(V, F, order, max(4, int(len(F) * r)), 'centroid')
        e = approx_vertex_errors(V, F, v_out, f_out, n_samples, seed)
        acc += np.clip(e / (e.mean() + 1e-12), 0.0, 10.0)
    sal = smooth_on_graph(acc / len(ratios), g, smooth_iters)
    sal = sal / max(sal.max(), 1e-12)
    curv = curvature_proxy(V, F)
    curv = curv / max(curv.max(), 1e-12)
    t = 0.02 + mix * sal + (1.0 - mix) * curv
    return t / t.max()


IN_DIM = 11


def build_features(V, F):
    """Per-vertex input of the network (canonical frame):
    position (3), vertex normal (3), curvature proxy (1), curvature smoothed over 2/4/8 steps (3), mean edge length x10 (1).
    Also returns the directed edge index (2, 2E), vertex degrees and `scale` = 3 x mean edge length (the unit of
    the predicted vertex offsets)."""
    g = edge_graph(V, F)
    e = unique_edges(F)
    curv = curvature_proxy(V, F)
    nb = np.maximum(np.diff(g.indptr), 1)
    mean_len = np.asarray(g.sum(axis=1)).ravel() / nb
    multi = [smooth_on_graph(curv, g, it) for it in (2, 4, 8)]
    x = np.column_stack([V, vertex_normals(V, F), curv, *multi, mean_len * 10.0]).astype(np.float32)
    ei = np.concatenate([e, e[:, ::-1]]).T.astype(np.int64)
    degree = np.bincount(ei[1], minlength=len(V)).astype(np.float32)
    return x, ei, degree, (3.0 * mean_len).astype(np.float32)
