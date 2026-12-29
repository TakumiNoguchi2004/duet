"""Masks of Experiment 2 (True = masked)."""
import torch

MASK_TYPES = ("random", "row", "column", "block")


def make_mask(m, n, mask_type, generator):
    mask = torch.zeros(m, n, dtype=torch.bool)
    if mask_type == "random":     # 2% of the weights
        mask.view(-1)[torch.randperm(m * n, generator=generator)[:round(0.02 * m * n)]] = True
    elif mask_type == "row":
        mask[int(torch.randint(m, (1,), generator=generator))] = True
    elif mask_type == "column":
        mask[:, int(torch.randint(n, (1,), generator=generator))] = True
    elif mask_type == "block":    # contiguous block with sides of 8 to 32
        a, b = (int(torch.randint(8, 33, (1,), generator=generator)) for _ in range(2))
        i, j = int(torch.randint(m - a + 1, (1,), generator=generator)), int(torch.randint(n - b + 1, (1,), generator=generator))
        mask[i:i + a, j:j + b] = True
    else:
        raise ValueError(mask_type)
    return mask


def evaluation_mask(m, n, mask_type, i):
    """The fixed mask of the i-th weight matrix of a validation or test set."""
    seed = 10_000 * MASK_TYPES.index(mask_type) + i
    return make_mask(m, n, mask_type, torch.Generator().manual_seed(seed))
