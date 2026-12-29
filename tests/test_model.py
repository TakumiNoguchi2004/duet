"""CPU checks of the properties stated in the report: python -m pytest tests"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duet import EMBEDDINGS, ContrastiveModel, DuET
from duet.model import MatrixNorm
from duet.masking import MASK_TYPES, make_mask


@pytest.fixture(autouse=True)
def double_precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("embedding", EMBEDDINGS)
def test_equivariance(embedding):
    f, H = DuET(8, 2, embedding), torch.randn(2, 12, 10)
    r, c = torch.randperm(12), torch.randperm(10)
    assert torch.allclose(f(H[:, r][:, :, c]), f(H)[:, r][:, :, c])


@pytest.mark.parametrize("embedding", EMBEDDINGS)
def test_invariant_readout(embedding):
    model, H = ContrastiveModel(embedding, c=8, depth=1).double().eval(), torch.randn(2, 12, 10)
    model.features = lambda H: model.readout(model.encoder(H))   # keep double precision
    r, c = torch.randperm(12), torch.randperm(10)
    assert torch.allclose(model(H[:, r][:, :, c]), model(H))


@pytest.mark.parametrize("mask_type", MASK_TYPES)
@pytest.mark.parametrize("embedding", ["pointwise", "relationship"])
def test_masking(embedding, mask_type):
    f, H = DuET(8, 1, embedding, masked=True), torch.randn(1, 40, 36)
    mask = make_mask(40, 36, mask_type, torch.Generator().manual_seed(0))[None]
    changed = torch.where(mask, 100 * torch.randn_like(H), H)
    assert torch.equal(f(H, mask), f(changed, mask)), "masked values must not leak"
    r, c = torch.randperm(40), torch.randperm(36)
    assert torch.allclose(f(H[:, r][:, :, c], mask[:, r][:, :, c]), f(H, mask)[:, r][:, :, c])


def test_empty_mask_equals_unmasked_embedding():
    masked, H = EMBEDDINGS["relationship"](8, masked=True), torch.randn(2, 12, 10)
    assert torch.allclose(masked(H, torch.zeros_like(H, dtype=torch.bool)), masked(H))


def test_matrix_norm():
    norm, x = MatrixNorm(3), torch.randn(2, 4, 5, 3, requires_grad=True)
    norm.scale.data, norm.bias.data = torch.randn(3), torch.randn(3)
    expected = torch.nn.functional.layer_norm(x, x.shape[1:], eps=norm.eps) * norm.scale + norm.bias
    assert torch.allclose(norm(x), expected)
    assert torch.autograd.gradcheck(lambda x, *_: norm(x), (x, norm.scale, norm.bias))
