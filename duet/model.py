"""DuET (Dual-axis Equivariant Transformer) and the task models used in Experiments 1-3.

Shapes: H is a batch of scaled weight matrices (b, m, n); the state E is (b, m, n, c) in every layer.
Every operation commutes with independent permutations of the rows and the columns of H.
"""
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _weight_mlp(c):
    """A learnable function R -> R^c applied to each weight."""
    return nn.Sequential(nn.Linear(1, c), nn.GELU(), nn.Linear(c, c))


# ---------------------------------------------------------------- input embeddings


class PointwiseEmbedding(nn.Module):
    """E0_ij = phi(H_ij). If a mask is given, masked positions get a learned vector instead."""

    def __init__(self, c, masked=False):
        super().__init__()
        self.phi = _weight_mlp(c)
        self.mask_vector = nn.Parameter(torch.randn(c) * 0.02) if masked else None

    def forward(self, H, mask=None):
        """mask: (b, m, n) bool, True = masked. The values of H at masked positions are never used."""
        if mask is None:
            return self.phi(H[..., None])
        E = self.phi(H.masked_fill(mask, 0.0)[..., None])
        return torch.where(mask[..., None], self.mask_vector.to(E.dtype), E)


class RelationFFN(nn.Module):
    """D <- D + FFN(LN(D)), used by ablation variants (c) and (d)."""

    def __init__(self, c, mult=4):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, mult * c), nn.GELU(), nn.Linear(mult * c, c))

    def forward(self, D):
        return D + self.ffn(self.norm(D))


class RelationshipEmbedding(nn.Module):
    """Relationship-based embedding, per channel a:

        D^r_il = (1/n) sum_k q_r(H_ik) k_r(H_lk),   D^c_jl = (1/m) sum_k q_c(H_kj) k_c(H_kl)
        E0_ij  = H_ij + (1/m) sum_l D^r_il H_lj + (1/n) sum_l H_il D^c_jl

    With a mask, every sum runs over (and is divided by the number of) the unmasked weights only, and a learned vector
    takes the place of the first term H_ij at masked positions.
    use_weight=False drops the first term; relation_ffn=True adds RelationFFN to D^r and D^c (ablation study).
    """

    def __init__(self, c, masked=False, use_weight=True, relation_ffn=False):
        super().__init__()
        assert not (masked and (not use_weight or relation_ffn)), "the ablation variants are defined without masking"
        self.use_weight = use_weight
        self.q_r, self.k_r, self.k_c, self.q_c = (_weight_mlp(c) for _ in range(4))
        self.ffn_r, self.ffn_c = (RelationFFN(c), RelationFFN(c)) if relation_ffn else (nn.Identity(), nn.Identity())
        self.mask_vector = nn.Parameter(torch.randn(c) * 0.02) if masked else None

    def forward(self, H, mask=None):
        if mask is not None:
            return self._forward_masked(H, mask)
        m, n = H.shape[1:]
        x = H[..., None]
        D_r = self.ffn_r(torch.einsum("bika,blka->bila", self.q_r(x), self.k_r(x)) / n)
        D_c = self.ffn_c(torch.einsum("bkja,bkla->bjla", self.q_c(x), self.k_c(x)) / m)
        E = torch.einsum("bila,blj->bija", D_r, H) / m + torch.einsum("bil,bjla->bija", H, D_c) / n
        return x + E if self.use_weight else E

    def _forward_masked(self, H, mask):
        keep = (~mask).to(H.dtype)
        H = H * keep
        x, w = H[..., None], keep[..., None]
        q_r, k_r, q_c, k_c = self.q_r(x) * w, self.k_r(x) * w, self.q_c(x) * w, self.k_c(x) * w
        D_r = torch.einsum("bika,blka->bila", q_r, k_r) / torch.einsum("bik,blk->bil", keep, keep).clamp_min(1)[..., None]
        D_c = torch.einsum("bkja,bkla->bjla", q_c, k_c) / torch.einsum("bkj,bkl->bjl", keep, keep).clamp_min(1)[..., None]
        E = (torch.einsum("bila,blj->bija", D_r, H) / keep.sum(1).clamp_min(1)[:, None, :, None]
             + torch.einsum("bil,bjla->bija", H, D_c) / keep.sum(2).clamp_min(1)[:, :, None, None])
        return torch.where(mask[..., None], self.mask_vector.to(E.dtype), x.expand_as(E)) + E


# Input embeddings of the report. (a)-(d) are the rows of the ablation study (Table 3).
EMBEDDINGS = {
    "pointwise": PointwiseEmbedding,
    "relationship": RelationshipEmbedding,                                                               # (a)
    "relationship_no_weight": lambda c, **k: RelationshipEmbedding(c, use_weight=False, **k),            # (b)
    "relationship_ffn": lambda c, **k: RelationshipEmbedding(c, relation_ffn=True, **k),                 # (c)
    "relationship_ffn_no_weight": lambda c, **k: RelationshipEmbedding(c, use_weight=False, relation_ffn=True, **k),  # (d)
}


# ---------------------------------------------------------------- encoder


class _MatrixNorm(torch.autograd.Function):
    """Same result as F.layer_norm over (m, n, c) followed by the scale and the bias, but about 2-3 times faster on the GPU for
    matrices of this size. Only the input is saved for the backward pass; statistics are computed in float32 or higher."""

    @staticmethod
    def forward(ctx, x, scale, bias, eps):
        dtype = torch.promote_types(x.dtype, torch.float32)
        y = x.to(dtype)
        mean = y.mean((1, 2, 3), keepdim=True)
        rstd = torch.rsqrt((y - mean).pow(2).mean((1, 2, 3), keepdim=True) + eps)
        ctx.save_for_backward(x, scale, mean, rstd)
        return (y - mean) * rstd * scale.to(dtype) + bias.to(dtype)

    @staticmethod
    def backward(ctx, grad):
        x, scale, mean, rstd = ctx.saved_tensors
        grad, y = grad.to(mean.dtype), (x.to(mean.dtype) - mean) * rstd
        d_scale, d_bias = (grad * y).sum((0, 1, 2)), grad.sum((0, 1, 2))
        g = grad * scale.to(mean.dtype)
        d_x = rstd * (g - g.mean((1, 2, 3), keepdim=True) - y * (g * y).mean((1, 2, 3), keepdim=True))
        return d_x.to(x.dtype), d_scale.to(scale.dtype), d_bias.to(scale.dtype), None


class MatrixNorm(nn.Module):
    """Normalization over all weights and channels of each weight matrix, with a scale and a bias per channel."""

    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, E):
        return _MatrixNorm.apply(E, self.scale, self.bias, self.eps)


class DuETLayer(nn.Module):
    """Row and column attention (one head per channel), combined through learnable gates, followed by a feed-forward network."""

    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = MatrixNorm(c), MatrixNorm(c)
        self.to_qkv = nn.Linear(c, 6 * c)
        self.gate = nn.Linear(c, 2 * c)
        self.out = nn.Linear(2 * c, c)   # [O_r; O_c], one linear map per axis and one shared bias
        self.ffn = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))

    def forward(self, E):
        m, n, c = E.shape[1:]
        x = self.norm1(E)
        q_r, k_r, v_r, k_c, q_c, v_c = self.to_qkv(x).chunk(6, dim=-1)
        # Attention scores are inner products between entire rows (length n) and between entire columns (length m).
        P_r = (torch.einsum("bikc,blkc->bilc", q_r, k_r) / n**0.5).softmax(2)
        P_c = (torch.einsum("bkjc,bklc->bjlc", q_c, k_c) / m**0.5).softmax(2)
        Y_r = torch.einsum("bilc,bljc->bijc", P_r, v_r)
        Y_c = torch.einsum("bjlc,bilc->bijc", P_c, v_c)
        g_r, g_c = torch.sigmoid(self.gate(x)).chunk(2, dim=-1)
        O_r, O_c = self.out.weight[:, :c], self.out.weight[:, c:]
        E = E + g_r * F.linear(Y_r, O_r) + g_c * F.linear(Y_c, O_c) + self.out.bias
        return E + self.ffn(self.norm2(E))


class DuET(nn.Module):
    """Scaled weight matrices H (b, m, n) of any shape -> representations (b, m, n, c)."""

    def __init__(self, c=128, depth=4, embedding="relationship", masked=False):
        super().__init__()
        self.embed = EMBEDDINGS[embedding](c, masked=masked)
        self.layers = nn.ModuleList(DuETLayer(c) for _ in range(depth))
        self.norm = MatrixNorm(c)

    def forward(self, H, mask=None):
        E = self.embed(H, mask)
        for layer in self.layers:
            E = layer(E)
        return self.norm(E)


# ---------------------------------------------------------------- readout and task models


class ReadoutBlock(nn.Module):
    """Cross-attention from the queries to all weights, FFN, self-attention among the queries, FFN (pre-norm, residual)."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.norm_cross, self.cross = nn.LayerNorm(c), nn.MultiheadAttention(c, heads, batch_first=True)
        self.norm_ffn1, self.ffn1 = nn.LayerNorm(c), nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        self.norm_self, self.self = nn.LayerNorm(c), nn.MultiheadAttention(c, heads, batch_first=True)
        self.norm_ffn2, self.ffn2 = nn.LayerNorm(c), nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, q, x):
        with sdpa_kernel(SDPBackend.MATH):   # much faster backward than the memory-efficient kernel for 8 queries x 147k keys
            q = q + self.cross(self.norm_cross(q), x, x, need_weights=False)[0]
        q = q + self.ffn1(self.norm_ffn1(q))
        h = self.norm_self(q)
        q = q + self.self(h, h, h, need_weights=False)[0]
        return q + self.ffn2(self.norm_ffn2(q))


class Readout(nn.Module):
    """Permutation-invariant readout: (b, m, n, c) -> (b, queries * c)."""

    def __init__(self, c, queries=8, blocks=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, queries, c) * c**-0.5)
        self.blocks = nn.ModuleList(ReadoutBlock(c) for _ in range(blocks))
        self.norm = nn.LayerNorm(c)

    def forward(self, E):
        x = E.flatten(1, 2)
        q = self.queries.expand(len(x), -1, -1)
        for block in self.blocks:
            q = block(q, x)
        return self.norm(q).flatten(1)


def projection_head(d_in, d_out):
    return nn.Sequential(nn.BatchNorm1d(d_in), nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, d_out))


class ContrastiveModel(nn.Module):
    """Experiment 1. `features` returns the 1024-d readout, `head` maps it to the 128-d contrastive space."""

    def __init__(self, embedding="relationship", c=128, depth=4):
        super().__init__()
        self.config = dict(embedding=embedding, c=c, depth=depth)
        self.encoder = DuET(c, depth, embedding)
        self.readout = Readout(c)
        self.head = projection_head(8 * c, 128)

    def features(self, H):
        return self.readout(self.encoder(H).float())

    def project(self, features):
        return F.normalize(self.head(features), dim=1)

    def forward(self, H):
        return self.project(self.features(H))


class ReconstructionModel(nn.Module):
    """Experiment 2. Predicts a scaled weight at every position; only the masked positions are evaluated."""

    def __init__(self, embedding="relationship", c=128, depth=4):
        super().__init__()
        self.config = dict(embedding=embedding, c=c, depth=depth)
        self.encoder = DuET(c, depth, embedding, masked=True)
        self.out = nn.Linear(c, 1)

    def forward(self, H, mask):
        return self.out(self.encoder(H, mask))[..., 0]


class _PixelStandardization(nn.Module):
    """(x - mean) / std with one mean and one std for the whole dataset."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))

    @torch.no_grad()
    def fit(self, images):
        self.mean.fill_(images.mean())
        self.std.fill_(images.std())

    def forward(self, x):
        return (x - self.mean) / self.std


class MNISTClassifier(nn.Module):
    """Experiment 3, DuET. Images (b, 28, 28) -> logits (b, 10)."""

    def __init__(self, embedding="relationship", c=128, depth=4):
        super().__init__()
        self.config = dict(embedding=embedding, c=c, depth=depth)
        self.standardize = _PixelStandardization()
        self.encoder = DuET(c, depth, embedding)
        self.readout = Readout(c)
        self.head = projection_head(8 * c, 10)

    def forward(self, x):
        return self.head(self.readout(self.encoder(self.standardize(x))))


class MNISTCNN(nn.Module):
    """Experiment 3, CNN. Same network as the PyTorch MNIST example:
    https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py
    It returns logits; the log_softmax of the example is part of the cross-entropy loss here."""

    def __init__(self):
        super().__init__()
        self.config = {}
        self.standardize = _PixelStandardization()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Flatten(), nn.Linear(9216, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(self.standardize(x)[:, None])


# ---------------------------------------------------------------- checkpoints


_MODELS = {cls.__name__: cls for cls in (ContrastiveModel, ReconstructionModel, MNISTClassifier, MNISTCNN)}


def save_model(path, model, **info):
    """Writes a .safetensors file. info: plain values stored with the weights, e.g. the constant `scale` of Experiments 1 and 2."""
    metadata = dict(model_class=type(model).__name__, config=json.dumps(model.config), info=json.dumps(info))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=metadata)


def load_model(path, device="cpu"):
    """Returns (model in eval mode, info)."""
    with safe_open(str(path), "pt") as f:
        metadata, state = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    model = _MODELS[metadata["model_class"]](**json.loads(metadata["config"]))
    model.load_state_dict(state)
    return model.to(device).eval(), json.loads(metadata["info"])
