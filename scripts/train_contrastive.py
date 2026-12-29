"""Experiment 1: contrastive learning on CLIP weights.

    python scripts/train_contrastive.py --embedding relationship --out runs/contrastive_relationship

Each step draws 16 training runs and 2 weight matrices per run. All 32 matrices share one random shape (128-384 rows and
columns), with rows and columns drawn at random for each matrix. The symmetric InfoNCE loss (temperature 0.1) is computed on the
full batch; the encoder is run in chunks with exact gradients (GradCache), so --chunk only trades memory for time.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import EMBEDDINGS, ContrastiveModel, save_model
from duet.data import WeightMatrices, constant_scale, scale_matrices, scale_randomly
from duet.training import Run


class ContrastiveBatches(torch.utils.data.IterableDataset):
    """Yields (2 * runs, m, n); matrices i and i + runs come from the same training run."""

    def __init__(self, matrices, constant, runs_per_step):
        self.matrices, self.constant, self.runs_per_step = matrices, constant, runs_per_step
        self.by_run = matrices.index_by_run()

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng, g = np.random.default_rng(2000 + worker), torch.Generator().manual_seed(3000 + worker)
        runs = sorted(self.by_run)
        while True:
            pairs = [rng.choice(self.by_run[r], 2, replace=False) for r in rng.choice(runs, self.runs_per_step, replace=False)]
            m, n = (int(v) for v in torch.randint(128, 385, (2,), generator=g))
            batch = []
            for i in [p[0] for p in pairs] + [p[1] for p in pairs]:
                W = self.matrices[int(i)]
                rows = torch.randperm(W.shape[0], generator=g)[:m]
                cols = torch.randperm(W.shape[1], generator=g)[:n]
                batch.append(W[rows][:, cols])
            yield scale_randomly(torch.stack(batch), self.constant, g)


def contrastive_step(model, H, chunk, temperature=0.1, autocast=True):
    """Accumulates the gradients of the full-batch loss and returns the loss."""
    amp = lambda: torch.autocast(H.device.type, dtype=torch.bfloat16, enabled=autocast)
    with torch.no_grad(), amp():
        features = torch.cat([model.features(h).to(H.dtype) for h in H.split(chunk)])
    features.requires_grad_(True)
    z1, z2 = model.project(features).chunk(2)
    logits = z1 @ z2.T / temperature
    target = torch.arange(len(logits), device=H.device)
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    loss.backward()
    for h, grad in zip(H.split(chunk), features.grad.split(chunk)):
        with amp():
            f = model.features(h)
        (f.to(grad.dtype) * grad).sum().backward()
    return loss.item()


@torch.no_grad()
def retrieval_r1(model, matrices, index, constant, batch=8):
    """Fraction of matrices whose nearest neighbor among all others comes from the same run."""
    model.eval()
    z = []
    for s in range(0, len(index), batch):
        H = scale_matrices(torch.stack([matrices[i] for i in index[s:s + batch]]), "constant", constant).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.features(H)
        z.append(model.project(f.float()))
    model.train()
    z = torch.cat(z)
    nearest = (z @ z.T).fill_diagonal_(-9).argmax(1).tolist()
    runs = [matrices.items[i]["run"] for i in index]
    return float(np.mean([runs[i] == runs[j] for i, j in enumerate(nearest)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True, choices=list(EMBEDDINGS))
    ap.add_argument("--weights", default="weights", help="output directory of prepare_clip_weights.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-per-step", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4, help="matrices per forward pass (2 for the relationship_ffn variants)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    torch.manual_seed(42)
    train, val = WeightMatrices(a.weights, "train"), WeightMatrices(a.weights, "val")
    constant, val_index = constant_scale(train), val.subset_per_run(8)
    model = ContrastiveModel(a.embedding).cuda()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    batches = iter(torch.utils.data.DataLoader(ContrastiveBatches(train, constant, a.runs_per_step), batch_size=None,
                                               num_workers=a.workers, pin_memory=True))
    run = Run(a.out, a.patience)
    run.log(args=vars(a), scale=constant, parameters=sum(p.numel() for p in model.parameters()))
    for step in range(1, a.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = contrastive_step(model, next(batches).cuda(non_blocking=True), a.chunk)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            run.log(step=step, loss=loss)
        if step % a.eval_every == 0:
            r1 = retrieval_r1(model, val, val_index, constant)
            run.log(step=step, val_r1=r1)
            if run.update(r1):
                save_model(run.out / "best.safetensors", model, scale=constant, step=step, val_r1=r1)
            if run.should_stop:
                break
    run.log(finished=True, step=step, best_val_r1=run.best)


if __name__ == "__main__":
    main()
