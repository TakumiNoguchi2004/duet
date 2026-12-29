"""Early stopping and logging shared by the training scripts."""
import json
import time
from pathlib import Path


class Run:
    """Writes <out>/log.jsonl and tracks the best validation score; stops after `patience` evaluations without improvement."""

    def __init__(self, out, patience):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / "log.jsonl").exists():
            raise FileExistsError(f"{self.out} already contains a run")
        self.patience, self.best, self.bad, self.start = patience, float("-inf"), 0, time.time()

    def log(self, **values):
        line = json.dumps(dict(values, minutes=round((time.time() - self.start) / 60, 2)))
        print(line, flush=True)
        with open(self.out / "log.jsonl", "a") as f:
            f.write(line + "\n")

    def update(self, score):
        """Returns True if the score is the best so far."""
        improved = score > self.best
        self.best, self.bad = (score, 0) if improved else (self.best, self.bad + 1)
        return improved

    @property
    def should_stop(self):
        return self.bad >= self.patience
