"""Download the CLIP weight matrices of Experiments 1 and 2 from the LAION scaling-law model collection.

    python scripts/prepare_clip_weights.py --out weights

The collection (https://huggingface.co/laion/scaling-laws-for-comparison) stores full training checkpoints including the
optimizer state. This script reads only the query, key, value and output projection weights of each checkpoint listed in
data/clip_runs.csv with HTTP range requests (about 57 MB instead of about 750 MB per run) and stores them in bfloat16, the
precision used in the report (about 28 MB per run, 9 GB in total). Finished runs are skipped, so it can be restarted.
"""
import argparse
import os
import pickle
import sys
import zipfile
from collections import OrderedDict, namedtuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from huggingface_hub import HfFileSystem
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet.data import N_LAYERS, read_runs

REPO = "laion/scaling-laws-for-comparison"
TensorInfo = namedtuple("TensorInfo", "storage offset shape stride")
Storage = namedtuple("Storage", "dtype key")
_DTYPES = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "BFloat16Storage": torch.bfloat16,
           "DoubleStorage": torch.float64, "LongStorage": torch.int64, "IntStorage": torch.int32}


class _Ignored:
    """Stands in for training metadata that is not needed (numpy values)."""

    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


class _IndexUnpickler(pickle.Unpickler):
    """Reads where each tensor is stored, without loading any tensor. Only the names below can be resolved."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, stride, *_: TensorInfo(storage, offset, shape, stride)
        if module.startswith("numpy") or (module, name) == ("_codecs", "encode"):
            return _Ignored
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        raise pickle.UnpicklingError(f"unexpected object in the checkpoint: {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return Storage(dtype, key)


def read_attention_weights(file):
    """file: a seekable file object of a torch.save checkpoint. Returns {"<encoder>.<layer>.<type>": (d, d) bfloat16}."""
    with zipfile.ZipFile(file) as ar:
        (index,) = [n for n in ar.namelist() if n.endswith("/data.pkl")]
        with ar.open(index) as f:
            infos = {k.removeprefix("module."): v for k, v in _IndexUnpickler(f).load()["state_dict"].items()}

        def tensor(name):
            t = infos[name]
            x = torch.frombuffer(bytearray(ar.read(index.removesuffix("data.pkl") + "data/" + t.storage.key)), dtype=t.storage.dtype)
            return x.as_strided(t.shape, t.stride, t.offset)

        out = {}
        for encoder, prefix in (("text", ""), ("image", "visual.")):
            for layer in range(N_LAYERS):
                block = f"{prefix}transformer.resblocks.{layer}.attn."
                weights = [*tensor(block + "in_proj_weight").chunk(3), tensor(block + "out_proj.weight")]
                for t, W in zip("QKVO", weights):
                    out[f"{encoder}.{layer}.{t}"] = W.to(torch.bfloat16).contiguous().clone()
    return out


def prepare(run, out):
    path = f"{REPO}/{run['run']}/epoch_{run['epoch']}.pt"
    with HfFileSystem().open(path, "rb", block_size=2 << 20) as f:
        tensors = read_attention_weights(f)
    tmp = out / f"{run['run']}.tmp"
    save_file(tensors, str(tmp), metadata=dict(source=path))
    os.replace(tmp, out / f"{run['run']}.safetensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="weights", type=Path)
    ap.add_argument("--split", choices=["train", "val", "test"], help="only this split (default: all)")
    ap.add_argument("--limit", type=int, help="only the first N runs")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = read_runs(a.split)[:a.limit]
    todo = [r for r in runs if not (a.out / f"{r['run']}.safetensors").exists()]
    print(f"{len(runs)} runs, {len(todo)} to download")
    failed = []
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(prepare, r, a.out): r["run"] for r in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed.append(jobs[job])
            print(f"[{i}/{len(todo)}] {jobs[job]}" + (f"  FAILED: {job.exception()!r}" if job.exception() else ""), flush=True)
    if failed:
        sys.exit(f"{len(failed)} runs failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
