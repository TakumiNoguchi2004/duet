"""CLIP weight matrices of Experiments 1 and 2.

data/clip_runs.csv lists the 324 training runs and their split. scripts/prepare_clip_weights.py writes one
<weights_dir>/<run>.safetensors per run with the tensors "<encoder>.<layer>.<type>" (384 x 384, bfloat16).
"""
import csv
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

RUNS_CSV = Path(__file__).resolve().parents[1] / "data" / "clip_runs.csv"
ENCODERS = ("text", "image")
TYPES = ("Q", "K", "V", "O")
N_LAYERS = 12


def read_runs(split=None):
    with open(RUNS_CSV) as f:
        return [r for r in csv.DictReader(f) if split in (None, r["split"])]


class WeightMatrices(torch.utils.data.Dataset):
    """All query / key / value / output projection weight matrices of one split, as float32 (384, 384).

    `items` holds (run, encoder, layer, type). Its order is fixed: the evaluation masks and the validation subsets are
    drawn by index, so changing it changes them.
    """

    def __init__(self, weights_dir, split):
        self.dir = Path(weights_dir)
        layers = sorted(range(N_LAYERS), key=str)
        self.runs = [r["run"] for r in read_runs(split)]
        self.items = [dict(run=run, encoder=e, layer=l, type=t)
                      for run in self.runs for e in ENCODERS for l in layers for t in TYPES]
        missing = [r for r in self.runs if not (self.dir / f"{r}.safetensors").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(self.runs)} {split} runs are missing in {self.dir}; "
                                    "run scripts/prepare_clip_weights.py first")
        self._files = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if it["run"] not in self._files:
            self._files[it["run"]] = safe_open(str(self.dir / f"{it['run']}.safetensors"), "pt")
        return self._files[it["run"]].get_tensor(f"{it['encoder']}.{it['layer']}.{it['type']}").float()

    def index_by_run(self):
        out = {}
        for i, it in enumerate(self.items):
            out.setdefault(it["run"], []).append(i)
        return out

    def subset_per_run(self, k, seed=0):
        """k random matrices of every run (fixed by the seed), used for validation."""
        rng, by_run = np.random.default_rng(seed), self.index_by_run()
        return [int(i) for run in sorted(by_run) for i in rng.choice(by_run[run], k, replace=False)]


def constant_scale(train_set, k=400):
    """The dataset-level constant s: RMS over k training weight matrices."""
    idx = np.random.default_rng(0).choice(len(train_set), k, replace=False)
    return float(torch.stack([train_set[int(i)].pow(2).mean() for i in idx]).mean().sqrt())


def rms(W, mask=None):
    """RMS of each weight matrix (b, m, n), over the unmasked weights if a mask (True = masked) is given."""
    if mask is None:
        return W.pow(2).mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    keep = ~mask
    return ((W.pow(2) * keep).sum((-2, -1), keepdim=True) / keep.sum((-2, -1), keepdim=True)).sqrt().clamp_min(1e-12)


def scale_matrices(W, scaling, constant, mask=None):
    """H = W / s with s = the dataset constant ("constant") or the RMS of each matrix ("rms")."""
    return W / constant if scaling == "constant" else W / rms(W, mask)


def scale_randomly(W, constant, generator, mask=None):
    """Training: each matrix uses RMS or constant scaling with probability 1/2."""
    use_rms = torch.rand(len(W), generator=generator) < 0.5
    s = rms(W, mask)
    return W / torch.where(use_rms[:, None, None], s, torch.full_like(s, constant))
