"""Metryki jakosci obrazow: FLIP, LPIPS, SSIM oraz odleglosc Hausdorffa na krawedziach Canny'ego.

Wszystkie funkcje przyjmuja obrazy RGB uint8 o ksztalcie (N,H,W,3) / (H,W,3).
Wymagane: opencv-python, scipy, scikit-image, lpips, flip-evaluator, torch.
"""
import cv2
import numpy as np
import pandas as pd
import torch
import lpips
import flip_evaluator as flip
from scipy.spatial.distance import directed_hausdorff
from skimage.metrics import structural_similarity

# Obiekt jest ciemny, wiec progi Canny'ego musza byc niskie (przy 100/200 krawedz kuli nie jest wykrywana).
CANNY_LOW, CANNY_HIGH = 50, 150


# ---------- konwersje tensor <-> uint8 ----------
def to_u8_pred(pred):
    """(N,4,H,W) wyjscie generatora -> (N,H,W,3) uint8; tlo wymuszone na czarne tam, gdzie alfa < 0.5."""
    pred = pred.detach().cpu()
    rgb = ((pred[:, :3] + 1) / 2).clamp(0, 1) * (pred[:, 3:4] > 0.5).float()
    return (rgb.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def to_u8_ref(img):
    """(N,4,H,W) obraz referencyjny (RGB w [-1,1]) -> (N,H,W,3) uint8."""
    rgb = ((img[:, :3].detach().cpu() + 1) / 2).clamp(0, 1)
    return (rgb.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


# ---------- pojedyncze metryki ----------
def canny_points(img_u8):
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    return np.argwhere(cv2.Canny(gray, CANNY_LOW, CANNY_HIGH) > 0)


def hausdorff_edges(a, b):
    """Symetryczna odleglosc Hausdorffa (w pikselach) miedzy krawedziami Canny'ego.
    Oba obrazy bez krawedzi -> 0; tylko jeden bez krawedzi -> przekatna obrazu."""
    pa, pb = canny_points(a), canny_points(b)
    if len(pa) == 0 and len(pb) == 0:
        return 0.0
    if len(pa) == 0 or len(pb) == 0:
        return float(np.hypot(*a.shape[:2]))
    return float(max(directed_hausdorff(pa, pb)[0], directed_hausdorff(pb, pa)[0]))


def flip_value(a, b):
    """Srednia wartosc bledu FLIP (tryb LDR); mniej = lepiej."""
    return float(flip.evaluate(a.astype(np.float32) / 255.0, b.astype(np.float32) / 255.0, 'LDR')[1])


def flip_map(a, b):
    """Mapa bledu FLIP (obraz RGB float32 w [0,1], do wizualizacji)."""
    return flip.evaluate(a.astype(np.float32) / 255.0, b.astype(np.float32) / 255.0, 'LDR')[0]


def ssim_value(a, b):
    return structural_similarity(a, b, channel_axis=2, data_range=255)


# ---------- LPIPS ----------
def load_lpips(device, net='alex'):
    return lpips.LPIPS(net=net, verbose=False).to(device).eval()


@torch.no_grad()
def lpips_values(lpips_fn, ref, pred, device, bs=50):
    out = []
    for i in range(0, len(ref), bs):
        a = torch.from_numpy(ref[i:i + bs]).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
        b = torch.from_numpy(pred[i:i + bs]).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
        out.append(lpips_fn(a, b).flatten().cpu())
    return torch.cat(out).numpy()


# ---------- wszystko naraz ----------
def compute_metrics(ref, pred, lpips_fn, device):
    """Metryki per obraz -> DataFrame z kolumnami flip, lpips, ssim, hausdorff."""
    rows = [dict(flip=flip_value(r, p), ssim=ssim_value(r, p), hausdorff=hausdorff_edges(r, p))
            for r, p in zip(ref, pred)]
    out = pd.DataFrame(rows)
    out['lpips'] = lpips_values(lpips_fn, ref, pred, device)
    return out[['flip', 'lpips', 'ssim', 'hausdorff']]
