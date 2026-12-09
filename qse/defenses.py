"""EAN-side aggregation rules. Each takes the (n, P) matrix of leaf updates in one cluster, per-leaf sample
counts, and returns (aggregate (P,), effective weight scalar, flags (n,) bool or None)."""

from __future__ import annotations

import torch

from .vqad.features import fingerprints


def fedavg(U, n_samples, **_):
    w = n_samples / n_samples.sum()
    return (w[:, None] * U).sum(0), float(n_samples.sum()), None


def _krum_scores(U, f):
    n = len(U)
    d = torch.cdist(U, U) ** 2
    m = max(1, n - f - 2)
    return torch.stack([d[i][torch.arange(n) != i].topk(m, largest=False).values.sum() for i in range(n)])


def krum(U, n_samples, f=2, **_):
    i = int(_krum_scores(U, f).argmin())
    flags = torch.ones(len(U), dtype=torch.bool)
    flags[i] = False
    return U[i], float(n_samples.sum()), flags.numpy()


def multi_krum(U, n_samples, f=2, **_):
    n = len(U)
    sel = _krum_scores(U, f).argsort()[: max(1, n - f)]
    flags = torch.ones(n, dtype=torch.bool)
    flags[sel] = False
    w = n_samples[sel] / n_samples[sel].sum()
    return (w[:, None] * U[sel]).sum(0), float(n_samples.sum()), flags.numpy()


def coord_median(U, n_samples, **_):
    return U.median(0).values, float(n_samples.sum()), None


def trimmed_mean(U, n_samples, beta=0.2, **_):
    n = len(U)
    k = int(beta * n)
    s = U.sort(0).values
    return s[k:n - k].mean(0), float(n_samples.sum()), None


def detector_weighted(U, n_samples, detector=None, flagged_weight=0.1, **_):
    X = fingerprints(U).numpy()
    flags = detector.flag(X)
    w = n_samples * torch.where(torch.tensor(flags), flagged_weight, 1.0).double()
    w = w / w.sum()
    return (w[:, None] * U.double()).sum(0).float(), float(n_samples.sum()), flags


def geo_median(U, n_samples, iters=20, eps=1e-8, **_):
    """Geometric median by Weiszfeld iterations (RFA, Pillutla et al. 2022), sample-count weighted."""
    w0 = (n_samples / n_samples.sum()).float()
    z = (w0[:, None] * U).sum(0)
    for _ in range(iters):
        d = (U - z).norm(dim=1).clamp_min(eps)
        w = w0 / d
        z = (w[:, None] * U).sum(0) / w.sum()
    return z, float(n_samples.sum()), None


def centered_clip(U, n_samples, iters=3, **_):
    """Centered clipping (Karimireddy et al. 2021). Centre starts at the coordinate median; tau = median distance."""
    v = U.median(0).values
    for _ in range(iters):
        d = U - v
        nrm = d.norm(dim=1).clamp_min(1e-12)
        tau = nrm.median()
        v = v + (d * (tau / nrm).clamp(max=1.0)[:, None]).mean(0)
    return v, float(n_samples.sum()), None


def dnc(U, n_samples, f=2, b=2000, c=1.0, **_):
    """Divide-and-Conquer (Shejwalkar & Houmansadr 2021): drop the c*f updates with the largest projection on the
    top singular direction of the centred (sub-sampled coordinates) update matrix."""
    n, P = U.shape
    g = torch.Generator().manual_seed(1234 + n)
    idx = torch.randperm(P, generator=g)[: min(b, P)]
    X = U[:, idx]
    X = X - X.mean(0)
    v = torch.linalg.svd(X, full_matrices=False).Vh[0]
    s = (X @ v) ** 2
    keep = s.argsort()[: max(1, n - int(c * f))]
    flags = torch.ones(n, dtype=torch.bool)
    flags[keep] = False
    w = n_samples[keep] / n_samples[keep].sum()
    return (w[:, None].float() * U[keep]).sum(0), float(n_samples.sum()), flags.numpy()


def fltrust(U, n_samples, server_update=None, **_):
    """FLTrust (Cao et al. NDSS 2021): trust score = ReLU(cosine with a server update from a small clean root set);
    updates are rescaled to the server update's norm."""
    g0 = server_update
    cos = (U @ g0) / (U.norm(dim=1).clamp_min(1e-12) * g0.norm().clamp_min(1e-12))
    ts = cos.clamp_min(0)
    flags = (ts <= 0).numpy()
    if float(ts.sum()) <= 0:
        return g0, float(n_samples.sum()), flags
    Un = U * (g0.norm() / U.norm(dim=1).clamp_min(1e-12))[:, None]
    return (ts[:, None] * Un).sum(0) / ts.sum(), float(n_samples.sum()), flags


AGGREGATORS = {
    "rfa": geo_median,
    "cclip": centered_clip,
    "dnc": dnc,
    "fltrust": fltrust,
    "fedavg": fedavg,
    "krum": krum,
    "multi_krum": multi_krum,
    "median": coord_median,
    "trimmed_mean": trimmed_mean,
    "vqad": detector_weighted,
    "mlp": detector_weighted,
    "linear": detector_weighted,
}
