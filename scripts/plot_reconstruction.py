"""Figure 2: for each weight matrix type, the test example with the highest R^2 among blocks with both sides >= 20 (one per run).

    python scripts/plot_reconstruction.py --checkpoint runs/reconstruction_relationship/best.safetensors \
        --results results/reconstruction_relationship --out assets/masked_reconstruction.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import load_model
from duet.data import TYPES, WeightMatrices
from duet.masking import evaluation_mask
from duet.reconstruction import reconstruct

CROP = 40


def select(rows):
    """rows: per-matrix results of the block masks, in the order of the test set."""
    selected, runs = [], set()
    for t in TYPES:
        for i in sorted(range(len(rows)), key=lambda i: -rows[i]["r2"]):
            if rows[i]["type"] == t and rows[i]["run"] not in runs:
                mask = evaluation_mask(384, 384, "block", i)
                if min(mask.any(1).sum(), mask.any(0).sum()) >= 20:
                    selected.append(i)
                    runs.add(rows[i]["run"])
                    break
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--results", required=True, type=Path, help="output directory of eval_reconstruction.py")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, open(a.results / "reconstruction_constant.jsonl")) if r["mask"] == "block"]
    index = select(rows)
    model, info = load_model(a.checkpoint, "cuda")
    H, mask, pred = (x.cpu().numpy() for x in reconstruct(
        model, WeightMatrices(a.weights, "test"), [(i, i, "block") for i in index], "constant", info["scale"]))

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.6")
    fig, ax = plt.subplots(3, 4, figsize=(8.6, 7.0), constrained_layout=True)
    for j, i in enumerate(index):
        r, c = np.where(mask[j].any(1))[0], np.where(mask[j].any(0))[0]
        r0, c0 = (min(max((x[0] + x[-1] + 1 - CROP) // 2, 0), 384 - CROP) for x in (r, c))
        crop = np.s_[r0:r0 + CROP, c0:c0 + CROP]
        truth, vmax = H[j][crop], np.percentile(np.abs(H[j][crop]), 99)
        images = np.where(mask[j][crop], np.nan, truth), truth, np.where(mask[j], pred[j], H[j])[crop]
        for k, (image, name) in enumerate(zip(images, ("Masked input", "Ground truth", "Prediction"))):
            ax[k, j].imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
            ax[k, j].set(xticks=[], yticks=[])
            if k:
                ax[k, j].add_patch(plt.Rectangle((c[0] - c0 - 0.5, r[0] - r0 - 0.5), len(c), len(r), fill=False, ec="k", lw=1.2))
            if j == 0:
                ax[k, 0].set_ylabel(name)
        ax[0, j].set_title(f"$W^{rows[i]['type']}$", fontsize=13)
        ax[2, j].set_xlabel(f"MSE {rows[i]['mse']:.3f}   $R^2$ {rows[i]['r2']:.2f}", fontsize=9)
    fig.savefig(a.out, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
