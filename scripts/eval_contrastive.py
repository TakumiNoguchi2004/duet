"""Experiment 1: same-run retrieval (Tables 1 and 3) and linear probing (Table 2) on the test runs.

    python scripts/eval_contrastive.py --checkpoint runs/contrastive_relationship/best.safetensors --out results/contrastive_relationship
    python scripts/eval_contrastive.py --untrained --tasks probing --out results/contrastive_untrained
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import ContrastiveModel, load_model
from duet.data import ENCODERS, N_LAYERS, TYPES, WeightMatrices, constant_scale, scale_matrices

# name: (query types, gallery type or None = same as the query, layer offset, gallery in the other encoder)
RELATIONS = {
    "Layer +1": (TYPES, None, 1, False),
    "Layer +8": (TYPES, None, 8, False),
    "Q -> K": (("Q",), "K", 0, False),
    "Q -> O": (("Q",), "O", 0, False),
    "Image <-> text": (TYPES, None, 0, True),
}


@torch.no_grad()
def extract_features(model, matrices, scaling, constant, batch):
    out = []
    for s in range(0, len(matrices), batch):
        W = torch.stack([matrices[i] for i in range(s, min(s + batch, len(matrices)))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.features(scale_matrices(W, scaling, constant).cuda()).float())
    return torch.cat(out)


@torch.no_grad()
def retrieval(model, features, matrices):
    """R@1 of each relation; the gallery holds one weight matrix from each test run. Also returns the per-query ranks."""
    z = torch.cat([model.project(f) for f in features.split(256)]).cpu()
    index = {(it["run"], it["encoder"], it["layer"], it["type"]): i for i, it in enumerate(matrices.items)}
    r1, rows = {}, []
    for name, (types, gallery_type, offset, other) in RELATIONS.items():
        hits = []
        for encoder in ENCODERS:
            gallery_encoder = ENCODERS[1 - ENCODERS.index(encoder)] if other else encoder
            for layer in range(N_LAYERS - offset):
                for t in types:
                    q = z[[index[r, encoder, layer, t] for r in matrices.runs]]
                    g = z[[index[r, gallery_encoder, layer + offset, gallery_type or t] for r in matrices.runs]]
                    S = q @ g.T
                    rank = (S > S.diag()[:, None]).sum(1).tolist()   # 0 = the matrix of the same run is the nearest one
                    hits += [k == 0 for k in rank]
                    rows += [dict(relation=name, run=r, encoder=encoder, layer=layer, type=t, rank=k) for r, k in zip(matrices.runs, rank)]
        r1[name] = float(np.mean(hits))
    return r1, rows


def classification_probe(X, y, n_classes):
    """Linear softmax classifier; the weight decay is chosen on validation. X, y: dicts of splits. Returns test predictions."""
    best = (-1.0, None)
    for weight_decay in (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        torch.manual_seed(42)
        probe = nn.Linear(X["train"].shape[1], n_classes).cuda()
        opt = torch.optim.AdamW(probe.parameters(), 1e-2, weight_decay=weight_decay)
        for _ in range(500):
            opt.zero_grad()
            F.cross_entropy(probe(X["train"]), y["train"]).backward()
            opt.step()
        with torch.no_grad():
            acc = (probe(X["val"]).argmax(1) == y["val"]).float().mean().item()
            if acc > best[0]:
                best = (acc, probe(X["test"]).argmax(1))
    return best[1]


def depth_ordering(items, pred):
    """Fraction of pairs (same type, encoder and run) for which the deeper layer gets the larger prediction."""
    groups = {}
    for it, p in zip(items, pred.tolist()):
        groups.setdefault((it["run"], it["encoder"], it["type"]), []).append((it["layer"], p))
    return float(np.mean([(a[0] < b[0]) == (a[1] < b[1]) for v in groups.values() for a, b in combinations(v, 2)]))


def depth_probe(X, y, items):
    """Ridge regression on the relative depth; the penalty is chosen on validation. Returns test predictions."""
    A = {s: torch.cat([x, torch.ones_like(x[:, :1])], 1) for s, x in X.items()}
    best = (-1.0, None)
    for penalty in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        w = torch.linalg.solve(A["train"].T @ A["train"] + penalty * torch.eye(A["train"].shape[1], device="cuda"), A["train"].T @ y)
        acc = depth_ordering(items["val"], A["val"] @ w)
        if acc > best[0]:
            best = (acc, A["test"] @ w)
    return best[1]


def linear_probing(features, items):
    mean, std = features["train"].mean(0), features["train"].std(0) + 1e-6
    X = {s: (f - mean) / std for s, f in features.items()}
    label = lambda fn: {s: torch.tensor([fn(it) for it in v]).cuda() for s, v in items.items()}
    types, encoders = label(lambda it: TYPES.index(it["type"])), label(lambda it: ENCODERS.index(it["encoder"]))
    type_pred, encoder_pred = classification_probe(X, types, 4), classification_probe(X, encoders, 2)
    depth_pred = depth_probe(X, torch.tensor([it["layer"] / (N_LAYERS - 1) for it in items["train"]]).cuda(), items)
    result = {"Weight matrix type": (type_pred == types["test"]).float().mean().item(),
              "Image / text": (encoder_pred == encoders["test"]).float().mean().item(),
              "Depth ordering": depth_ordering(items["test"], depth_pred)}
    rows = [dict(it, type_pred=TYPES[t], encoder_pred=ENCODERS[e], depth_pred=d)
            for it, t, e, d in zip(items["test"], type_pred.tolist(), encoder_pred.tolist(), depth_pred.tolist())]
    return result, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--untrained", action="store_true", help="randomly initialized encoder with the pointwise embedding")
    ap.add_argument("--tasks", nargs="+", default=["retrieval", "probing"], choices=["retrieval", "probing"])
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    splits = ("train", "val", "test") if "probing" in a.tasks else ("test",)
    data = {s: WeightMatrices(a.weights, s) for s in splits}
    if a.untrained:
        torch.manual_seed(42)
        model, constant = ContrastiveModel("pointwise").cuda().eval(), constant_scale(WeightMatrices(a.weights, "train"))
    else:
        model, info = load_model(a.checkpoint, "cuda")
        constant = info["scale"]
    a.out.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        (a.out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    results = {}
    for scaling in ("constant", "rms"):
        features = {s: extract_features(model, d, scaling, constant, a.batch) for s, d in data.items()}
        results[scaling] = {}
        if "retrieval" in a.tasks:
            results[scaling]["retrieval"], rows = retrieval(model, features["test"], data["test"])
            save(f"retrieval_{scaling}.jsonl", rows)
        if "probing" in a.tasks:
            results[scaling]["probing"], rows = linear_probing(features, {s: d.items for s, d in data.items()})
            save(f"probing_{scaling}.jsonl", rows)
        print(scaling, json.dumps(results[scaling], indent=1), flush=True)
    (a.out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
