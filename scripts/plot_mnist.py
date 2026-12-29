"""Figure 1: for each digit, the first test image that DuET classifies correctly, with the predictions of DuET and the CNN.

    python scripts/plot_mnist.py --duet runs/mnist_duet_relationship/test.jsonl --cnn runs/mnist_cnn_permuted/test.jsonl \
        --out assets/permuted_mnist.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_mnist import SEED, MNIST, fixed_permutations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duet", required=True)
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--mnist", default="mnist")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    duet, cnn = ([json.loads(line) for line in open(p)] for p in (a.duet, a.cnn))
    test, perms = MNIST(a.mnist, train=False, download=True), fixed_permutations(10_000, SEED)
    index = [next(r["index"] for r in duet if r["label"] == r["pred"] == d) for d in range(10)]

    fig, ax = plt.subplots(2, 10, figsize=(12.6, 3.35), dpi=160, facecolor="white")
    for j, i in enumerate(index):
        rows, cols = perms[i]
        for k, image in enumerate((test.data[i], test.data[i][rows][:, cols])):
            ax[k, j].imshow(image, cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
            ax[k, j].set(xticks=[], yticks=[])
            for spine in ax[k, j].spines.values():
                spine.set_color("#c8ccd2")
        for y, r in ((-0.19, duet[i]), (-0.43, cnn[i])):
            ax[1, j].text(0.5, y, str(r["pred"]), transform=ax[1, j].transAxes, ha="center", va="center", fontsize=15,
                          color="#1a7f37" if r["pred"] == r["label"] else "#cf222e")
    for axis, y, text in ((ax[0, 0], 0.5, "Original\n(not shown\nto models)"), (ax[1, 0], 0.5, "Input"),
                          (ax[1, 0], -0.19, "DuET"), (ax[1, 0], -0.43, "CNN")):
        axis.text(-0.22, y, text, transform=axis.transAxes, ha="right", va="center", fontsize=12, color="#444")
    fig.subplots_adjust(left=0.095, right=0.995, top=0.98, bottom=0.21, wspace=0.12, hspace=0.12)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
