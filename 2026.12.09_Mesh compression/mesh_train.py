"""Training utilities for MeshNet (replaces the training cells of 04_train_network.ipynb).
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

import mesh_metrics as MM
import mesh_net as MN
import mesh_simplify as MS

RATIO = 0.10
CD_EPS = 1e-4          # keeps cd_rel stable for (almost) lossless meshes


# ------------------------------------------------------------------ data
def to_dev_item(it, device, ratio=RATIO):
    """Item from the old cache (dict with keep[r], faces[r]) -> tensors on device for ONE budget."""
    d = {k: torch.from_numpy(it[k]).to(device) for k in ('V', 'x', 'ei', 'deg', 'scale', 'y', 'cloud', 'cloud_n')}
    d['keep'] = torch.from_numpy(it['keep'][ratio]).long().to(device)
    d['faces'] = torch.from_numpy(it['faces'][ratio]).long().to(device)
    d['name'] = it['name']
    d['ref_cd'] = reference_chamfer(d)
    return d


@torch.no_grad()
def reference_chamfer(d, n_rep=5):
    """Chamfer of the current clustering WITHOUT offsets (denominator of cd_rel), averaged over a few samplings."""
    v = d['V'][d['keep']]
    return float(np.mean([MN.geometry_losses(v, d['faces'], d['cloud'], d['cloud_n'])[0].item() for _ in range(n_rep)]))


@torch.no_grad()
def refresh_keep(model, items, raw, device, ratio=RATIO):
    """Recompute keep/faces of every training item from the network's own importance scores."""
    for d, (V, Fc) in zip(items, raw):
        _, f, info = MN.simplify_with_net(model, V, Fc, max(4, int(len(Fc) * ratio)), device, use_offsets=False)
        d['keep'] = torch.from_numpy(info['orig_index']).long().to(device)
        d['faces'] = torch.from_numpy(f).long().to(device)
        d['ref_cd'] = reference_chamfer(d)


# ------------------------------------------------------------------ training
def train_epoch(model, opt, items, w, batch=4, rot=False, device='cuda'):
    model.train()
    acc = dict(loss=0.0, cd_rel=0.0, chamfer=0.0, normal=0.0, teacher=0.0)
    order = np.random.permutation(len(items))
    opt.zero_grad(set_to_none=True)
    for n, i in enumerate(order):
        it = items[i]
        x, V, cloud, cloud_n = it['x'], it['V'], it['cloud'], it['cloud_n']
        if rot:
            R = MN.rot_z(random.uniform(0, 2 * np.pi), device)
            x = x.clone()
            x[:, 0:3] = x[:, 0:3] @ R.T
            x[:, 3:6] = x[:, 3:6] @ R.T
            V, cloud, cloud_n = V @ R.T, cloud @ R.T, cloud_n @ R.T
        score, off = model(x, it['ei'], it['deg'])
        keep = it['keep']
        v_out = V[keep] + off[keep] * it['scale'][keep].unsqueeze(1)
        cd, nl = MN.geometry_losses(v_out, it['faces'], cloud, cloud_n)
        cd_rel = cd / (it['ref_cd'] + CD_EPS)
        lt = F.mse_loss(score, it['y'])
        loss = w['cd'] * cd_rel + w['n'] * nl + w['t'] * lt
        (loss / batch).backward()
        if (n + 1) % batch == 0 or n == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        for k, v in zip(acc, (loss, cd_rel, cd, nl, lt)):
            acc[k] += v.item() / len(items)
    return acc


@torch.no_grad()
def validate(model, val_raw, device, ratio=RATIO, n_samples=10000):
    """Fixed protocol: budget 10 %, no rotation, fixed seed. val_raw = [(name, V, F), ...] (normalized originals).
    Point-to-point Chamfer (KD-tree) - good enough for monitoring and fast. Returns means/medians with and without offsets."""
    cd_on, cd_off = [], []
    for name, V, Fc in val_raw:
        v, f, info = MN.simplify_with_net(model, V, Fc, max(4, int(len(Fc) * ratio)), device, use_offsets=True)
        orig = trimesh.Trimesh(V, Fc, process=False)
        cd_on.append(MM.chamfer_distance(orig, trimesh.Trimesh(v, f, process=False), n_samples, 0, exact=False))
        cd_off.append(MM.chamfer_distance(orig, trimesh.Trimesh(v - info['disp'], f, process=False), n_samples, 0, exact=False))
    return dict(val_cd_mean=float(np.mean(cd_on)), val_cd_median=float(np.median(cd_on)),
                val_cd_nooff_mean=float(np.mean(cd_off)), val_cd_nooff_median=float(np.median(cd_off)))


def fit(model, train_items, train_raw, val_raw, device, epochs=150, lr=1e-3, batch=4, warm=40, refresh_every=10,
        val_every=5, rot=False, weights=None, ckpt_fn=None):
    """warm: epochs trained on the teacher's keep sets; afterwards keep sets come from the network's own scores."""
    w = weights or dict(cd=1.0, n=0.2, t=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, val_history = [], []
    t0 = time.time()
    for epoch in range(epochs):
        if epoch >= warm and (epoch - warm) % refresh_every == 0:
            refresh_keep(model, train_items, train_raw, device)
        m = train_epoch(model, opt, train_items, w, batch, rot, device)
        sched.step()
        history.append(m)
        msg = f"Epoch [{epoch + 1}/{epochs}] loss={m['loss']:.3f} cd_rel={m['cd_rel']:.3f} normal={m['normal']:.3f} teacher={m['teacher']:.3f}"
        if val_raw and ((epoch + 1) % val_every == 0 or epoch == 0):
            v = validate(model, val_raw, device)
            v['epoch'] = epoch + 1
            val_history.append(v)
            msg += f" | val CD mean={v['val_cd_mean']:.2e} (no offsets {v['val_cd_nooff_mean']:.2e}) median={v['val_cd_median']:.2e}"
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(msg, f"| {(time.time() - t0) / 60:.1f} min")
        if ckpt_fn and ((epoch + 1) % 25 == 0 or epoch + 1 == epochs):
            ckpt_fn(epoch + 1, opt, sched, history, val_history)
    return history, val_history


# ------------------------------------------------------------------ plots
def plot_history(history, val_history, smooth=5):
    import matplotlib.pyplot as plt
    ma = lambda a: np.convolve(a, np.ones(smooth) / smooth, mode='valid')
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.6))
    for a, k, t in zip(ax[:3], ('loss', 'cd_rel', 'teacher'),
                       ('Total loss', 'Chamfer relative to no-offset clustering (train)', 'Importance MSE (train)')):
        h = np.array([e[k] for e in history])
        a.plot(h, alpha=0.3); a.plot(np.arange(smooth - 1, len(h)), ma(h)); a.set_title(t, fontsize=9); a.set_xlabel('epoch')
    ax[1].axhline(1.0, color='gray', ls='--', lw=0.8)
    if val_history:
        ep = [v['epoch'] for v in val_history]
        ax[3].plot(ep, [v['val_cd_mean'] for v in val_history], label='mean, with offsets')
        ax[3].plot(ep, [v['val_cd_nooff_mean'] for v in val_history], label='mean, no offsets')
        ax[3].plot(ep, [v['val_cd_median'] for v in val_history], '--', label='median, with offsets')
        ax[3].set_yscale('log'); ax[3].legend(fontsize=7); ax[3].set_title('Validation Chamfer (10 %, fixed)', fontsize=9)
        ax[3].set_xlabel('epoch')
    plt.tight_layout(); plt.show()
