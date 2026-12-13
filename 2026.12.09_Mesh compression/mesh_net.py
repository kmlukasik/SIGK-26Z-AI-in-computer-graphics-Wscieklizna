"""Neural mesh simplifier

The network receives the original mesh as a graph (per-vertex features, mesh edges) and predicts for every vertex
  * an importance score (log-weight): which vertices should survive the simplification,
  * an offset: how far the surviving vertex should move (in units of the local edge length).
  
The simplified mesh is built from these predictions by the numpy code in mesh_simplify.py
(weighted farthest point sampling -> vertex clustering along the mesh -> face rewriting); the face budget
(e.g. 10 %) is reached exactly.

Training: importance head = regression to the saliency teacher (mesh_simplify.saliency_teacher);
offset head = trained end-to-end with a differentiable Chamfer + normal loss against the ORIGINAL surface.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mesh_simplify as MS


# ---------------------------------------------------------------- model
class MPLayer(nn.Module):
    """Residual message passing: h <- h + ReLU(LN(W_self h + W_nb mean_{j in N(i)} h_j))."""

    def __init__(self, d):
        super().__init__()
        self.self_lin = nn.Linear(d, d)
        self.nb_lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, degree):
        src, dst = edge_index
        agg = torch.zeros_like(h).index_add_(0, dst, h[src]) / degree.clamp(min=1.0).unsqueeze(1)
        return h + F.relu(self.norm(self.self_lin(h) + self.nb_lin(agg)))


class MeshNet(nn.Module):
    """x (N, IN_DIM), edge_index (2, E), degree (N,) -> (score (N,), offset (N, 3) in [-1, 1])."""

    def __init__(self, in_dim=MS.IN_DIM, hidden=64, layers=4):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([MPLayer(hidden) for _ in range(layers)])
        self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.offset = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.offset[-1].weight)            # start from "no offset"
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, x, edge_index, degree):
        h = F.relu(self.inp(x))
        for layer in self.layers:
            h = layer(h, edge_index, degree)
        g = h.mean(0, keepdim=True).expand_as(h)           # global (shape-level) context
        hg = torch.cat([h, g], dim=1)
        return self.score(hg).squeeze(-1), torch.tanh(self.offset(hg))


# ---------------------------------------------------------------- differentiable geometry losses
def sample_mesh_torch(v, f, n):
    """n points (differentiable w.r.t. v) and their face normals, sampled area-weighted on the triangle mesh (v, f)."""
    tri = v[f]                                                                   # (M, 3, 3)
    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    area = cross.norm(dim=1)
    idx = torch.multinomial(area.detach() + 1e-12, n, replacement=True)
    u = torch.rand(n, 1, device=v.device)
    w = torch.rand(n, 1, device=v.device)
    flip = (u + w) > 1.0
    u, w = torch.where(flip, 1.0 - u, u), torch.where(flip, 1.0 - w, w)
    t = tri[idx]
    pts = t[:, 0] + u * (t[:, 1] - t[:, 0]) + w * (t[:, 2] - t[:, 0])
    c = cross[idx]
    nrm = c / c.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return pts, nrm


def geometry_losses(v_out, f_out, cloud, cloud_normals, n_out=6000, n_orig=6000):
    """Squared Chamfer (point-to-point on dense samples) and normal loss (1 - cos) between the simplified mesh
    and the original surface (given as a dense point cloud with normals)."""
    p, n = sample_mesh_torch(v_out, f_out, n_out)
    sel = torch.randperm(len(cloud), device=cloud.device)[:n_orig]
    q, nq = cloud[sel], cloud_normals[sel]
    d2 = (p.pow(2).sum(1, keepdim=True) + q.pow(2).sum(1)[None, :] - 2.0 * p @ q.T).clamp_min(0.0)   # (n_out, n_orig)
    d_pq, arg = d2.min(dim=1)
    d_qp = d2.min(dim=0).values
    chamfer = d_pq.mean() + d_qp.mean()
    normal = (1.0 - (n * nq[arg]).sum(1)).mean()
    return chamfer, normal


def rot_z(angle, device):
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)


# ---------------------------------------------------------------- inference
@torch.no_grad()
def simplify_with_net(model, V, Fc, target_faces, device, use_offsets=True, max_weight_ratio=1e4):
    """Original mesh (V, Fc) -> simplified mesh with ~target_faces faces.
    Returns (vertices, faces, info)."""
    model.eval()
    x, ei, deg, scale = MS.build_features(V, Fc)
    score, off = model(torch.from_numpy(x).to(device), torch.from_numpy(ei).to(device), torch.from_numpy(deg).to(device))
    score = score.double().cpu().numpy()
    w = np.exp(np.clip(score - score.max(), -np.log(max_weight_ratio), 0.0))    # FPS weights in (1/ratio, 1]
    kmax = min(len(V), max(50, int(0.5 * len(V))))
    order = MS.fps_order(V, kmax, weights=w)
    v, f, info = MS.simplify_to_faces(V, Fc, order, target_faces, 'keep')
    disp = np.zeros_like(v)
    if use_offsets:
        idx = info['orig_index']
        disp = off.double().cpu().numpy()[idx] * scale[idx][:, None]
        v = v + disp
    info['disp'] = disp                      # applied vertex displacement (v - disp = mesh without offsets)
    return v, f, info
