"""Experiment 2: masked weight reconstruction.

    python scripts/train_reconstruction.py --embedding relationship --out runs/reconstruction_relationship

Each step uses 16 full weight matrices, each with one random mask; gradients are accumulated over chunks of --chunk matrices.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import ReconstructionModel, save_model
from duet.data import WeightMatrices, constant_scale, scale_randomly
from duet.masking import MASK_TYPES, make_mask
from duet.reconstruction import evaluate
from duet.training import Run


class ReconstructionBatches(torch.utils.data.IterableDataset):
    def __init__(self, matrices, constant, batch):
        self.matrices, self.constant, self.batch = matrices, constant, batch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        g = torch.Generator().manual_seed(3000 + (info.id if info else 0))
        while True:
            W = torch.stack([self.matrices[i] for i in torch.randint(len(self.matrices), (self.batch,), generator=g).tolist()])
            types = torch.randint(len(MASK_TYPES), (self.batch,), generator=g).tolist()
            mask = torch.stack([make_mask(*W.shape[1:], MASK_TYPES[t], g) for t in types])
            yield scale_randomly(W, self.constant, g, mask), mask


def reconstruction_step(model, H, mask, chunk, autocast=True):
    """Accumulates the gradients of the MSE over all masked weights of the batch and returns the loss."""
    total, loss = mask.sum(), 0.0
    for h, k in zip(H.split(chunk), mask.split(chunk)):
        with torch.autocast(H.device.type, dtype=torch.bfloat16, enabled=autocast):
            pred = model(h, k)
        part = ((pred.to(H.dtype) - h).pow(2) * k).sum() / total
        part.backward()
        loss += part.item()
    return loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True, choices=["pointwise", "relationship"])
    ap.add_argument("--weights", default="weights", help="output directory of prepare_clip_weights.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    torch.manual_seed(42)
    train, val = WeightMatrices(a.weights, "train"), WeightMatrices(a.weights, "val")
    constant, val_index = constant_scale(train), val.subset_per_run(8)
    model = ReconstructionModel(a.embedding).cuda()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    batches = iter(torch.utils.data.DataLoader(ReconstructionBatches(train, constant, a.batch), batch_size=None,
                                               num_workers=a.workers, pin_memory=True))
    run = Run(a.out, a.patience)
    run.log(args=vars(a), scale=constant, parameters=sum(p.numel() for p in model.parameters()))
    for step in range(1, a.max_steps + 1):
        H, mask = (x.cuda(non_blocking=True) for x in next(batches))
        opt.zero_grad(set_to_none=True)
        loss = reconstruction_step(model, H, mask, a.chunk)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            run.log(step=step, loss=loss)
        if step % a.eval_every == 0:
            r2, _ = evaluate(model, val, val_index, "constant", constant)
            score = float(np.mean(list(r2.values())))
            run.log(step=step, val_r2=r2, mean=score)
            if run.update(score):
                save_model(run.out / "best.safetensors", model, scale=constant, step=step, val_r2=score)
            if run.should_stop:
                break
    run.log(finished=True, step=step, best_val_r2=run.best)


if __name__ == "__main__":
    main()
