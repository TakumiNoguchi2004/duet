"""Experiment 3: row- and column-permuted MNIST (Table 5). Trains one model and evaluates it on the test images.

    python scripts/train_mnist.py --model duet --embedding pointwise --images permuted --out runs/mnist_duet_pointwise
    python scripts/train_mnist.py --model cnn --images original --out runs/mnist_cnn_original

The rows and columns of a training image are permuted anew every time it is drawn; the permutations of the validation and test
images are fixed. The last 10,000 training images are used for validation. MNIST is downloaded to --mnist if needed.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import MNISTCNN, MNISTClassifier, load_model, save_model
from duet.training import Run

SEED = 42


def draw_permutations(generator=None):
    """One permutation of the rows and one of the columns."""
    return torch.stack([torch.randperm(28, generator=generator) for _ in range(2)])


def fixed_permutations(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([draw_permutations(g) for _ in range(n)])


class Images(torch.utils.data.Dataset):
    """permutations: "random" (new ones at every access), a tensor of fixed ones, or None (original images)."""

    def __init__(self, images, labels, permutations=None):
        self.images, self.labels, self.permutations = images, labels, permutations

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.images[i]
        if self.permutations is not None:
            rows, cols = draw_permutations() if isinstance(self.permutations, str) else self.permutations[i]
            x = x[rows][:, cols]
        return x.float() / 255, self.labels[i]


def load_mnist(root, permuted):
    train, test = MNIST(root, train=True, download=True), MNIST(root, train=False, download=True)
    val_perm, test_perm = (fixed_permutations(10_000, SEED + 7), fixed_permutations(10_000, SEED)) if permuted else (None, None)
    return (Images(train.data[:50_000], train.targets[:50_000], "random" if permuted else None),
            Images(train.data[50_000:], train.targets[50_000:], val_perm),
            Images(test.data, test.targets, test_perm))


@torch.no_grad()
def predict(model, dataset, batch=256):
    model.eval()
    logits = [model(x.cuda()).cpu() for x, _ in torch.utils.data.DataLoader(dataset, batch_size=batch)]
    model.train()
    return torch.cat(logits)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["duet", "cnn"], default="duet")
    ap.add_argument("--embedding", choices=["pointwise", "relationship"], default="relationship", help="DuET only")
    ap.add_argument("--images", choices=["permuted", "original"], default="permuted")
    ap.add_argument("--checkpoint", help="only test this checkpoint")
    ap.add_argument("--mnist", default="mnist")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-epochs", type=int, default=100)
    a = ap.parse_args()

    train, val, test = load_mnist(a.mnist, a.images == "permuted")
    run = Run(a.out, a.patience)
    if not a.checkpoint:
        torch.manual_seed(SEED)
        model = (MNISTCNN() if a.model == "cnn" else MNISTClassifier(a.embedding)).cuda()
        index = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + 3))[:2048].tolist()
        model.standardize.fit(torch.stack([train[i][0] for i in index]))
        opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
        loader = torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=4,
                                             pin_memory=True, generator=torch.Generator().manual_seed(SEED))
        run.log(args=vars(a), parameters=sum(p.numel() for p in model.parameters()))
        for epoch in range(1, a.max_epochs + 1):
            total = 0.0
            for x, y in loader:
                loss = F.cross_entropy(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item()
            acc = (predict(model, val).argmax(1) == val.labels).float().mean().item()
            run.log(epoch=epoch, train_loss=total / len(loader), val_accuracy=acc)
            if run.update(acc):
                save_model(run.out / "best.safetensors", model, epoch=epoch, val_accuracy=acc)
            if run.should_stop:
                break

    model, _ = load_model(a.checkpoint or run.out / "best.safetensors", "cuda")
    logits = predict(model, test)
    pred = logits.argmax(1)
    with open(run.out / "test.jsonl", "w") as f:
        for i, (y, p, l) in enumerate(zip(test.labels.tolist(), pred.tolist(), logits.tolist())):
            f.write(json.dumps(dict(index=i, label=y, pred=p, logits=l)) + "\n")
    run.log(test_accuracy=(pred == test.labels).float().mean().item())


if __name__ == "__main__":
    main()
