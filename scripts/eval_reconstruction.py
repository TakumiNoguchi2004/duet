"""Experiment 2: R^2 on all 4,800 test weight matrices (Table 4).

    python scripts/eval_reconstruction.py --checkpoint runs/reconstruction_relationship/best.safetensors --out results/reconstruction_relationship
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import load_model
from duet.data import WeightMatrices
from duet.reconstruction import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    model, info = load_model(a.checkpoint, "cuda")
    test = WeightMatrices(a.weights, "test")
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for scaling in ("constant", "rms"):
        results[scaling], rows = evaluate(model, test, range(len(test)), scaling, info["scale"])
        (a.out / f"reconstruction_{scaling}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(scaling, json.dumps(results[scaling]), flush=True)
    (a.out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
