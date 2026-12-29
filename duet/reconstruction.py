"""Evaluation of Experiment 2, shared by training (validation) and testing."""
import torch

from .data import scale_matrices
from .masking import MASK_TYPES, evaluation_mask


@torch.no_grad()
def reconstruct(model, matrices, tasks, scaling, constant):
    """tasks: list of (matrix index, mask seed index, mask type). Returns scaled weights, masks and predictions (b, m, n)."""
    W = torch.stack([matrices[i] for i, _, _ in tasks])
    mask = torch.stack([evaluation_mask(*W.shape[1:], t, seed) for _, seed, t in tasks])
    H, mask = scale_matrices(W, scaling, constant, mask).cuda(), mask.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(H, mask).float()
    return H, mask, pred


def evaluate(model, matrices, index, scaling, constant, batch=8):
    """R^2 over all masked weights, for each mask type, and the per-matrix errors. The k-th matrix of `index` gets the k-th mask."""
    model.eval()
    tasks = [(i, k, t) for k, i in enumerate(index) for t in MASK_TYPES]
    rows = []
    for s in range(0, len(tasks), batch):
        H, mask, pred = reconstruct(model, matrices, tasks[s:s + batch], scaling, constant)
        for (i, _, t), h, k, p in zip(tasks[s:s + batch], H, mask, pred):
            y, e = h[k], (p - h)[k]
            rows.append(dict(matrices.items[i], mask=t, n=len(y), mse=float(e.pow(2).mean()),
                             r2=1 - float(e.pow(2).sum() / (y - y.mean()).pow(2).sum()),
                             sse=float(e.pow(2).sum()), sum=float(y.sum()), sum_sq=float(y.pow(2).sum())))
    model.train()
    r2 = {}
    for t in MASK_TYPES:
        sse, total, total_sq, n = (sum(r[k] for r in rows if r["mask"] == t) for k in ("sse", "sum", "sum_sq", "n"))
        r2[t] = 1 - sse / (total_sq - total**2 / n)
    return r2, rows
