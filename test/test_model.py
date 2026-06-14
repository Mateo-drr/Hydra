
import pytest
import torch
import torch.nn as nn

from src.models.model import Conv2dEinsum


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


CONFIGS = [
    # (in_ch, out_ch, kernel_size, stride, padding, bias, description)
    (8,  16, 3, 1, 1, True,  "baseline"),
    (8,  16, 3, 2, 1, True,  "stride 2"),
    (8,  16, 5, 1, 0, True,  "kernel 5 no padding"),
    (8,  16, 5, 2, 2, True,  "kernel 5 stride 2 padding 2"),
    (8,  16, 1, 1, 0, True,  "pointwise kernel 1"),
    (8,  16, 3, 1, 0, True,  "kernel 3 no padding"),
    (8,  16, 7, 1, 3, True,  "kernel 7 padding 3"),
    (8,  16, 7, 3, 0, True,  "kernel 7 stride 3 no padding"),
    (1,   1, 3, 1, 1, True,  "single channel"),
    (16, 32, 3, 1, 1, True,  "larger channels"),
    (8,  16, 3, 1, 1, False, "no bias"),
]


@pytest.mark.parametrize(
    "in_ch, out_ch, kernel_size, stride, padding, bias, desc",
    CONFIGS,
    ids=[c[-1] for c in CONFIGS],
)
def test_conv2d_einsum(in_ch, out_ch, kernel_size, stride, padding, bias, desc):
    x = torch.randn(4, in_ch, 32, 32)

    ref  = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)
    ours = Conv2dEinsum(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

    ours.weight.data.copy_(ref.weight.data)
    if bias:
        ours.bias.data.copy_(ref.bias.data)

    with torch.no_grad():
        y_ref  = ref(x)
        y_ours = ours(x)

    assert y_ref.shape == y_ours.shape, f"shape mismatch: {y_ref.shape} vs {y_ours.shape}"
    assert (y_ref - y_ours).abs().max().item() < 1e-5, "output exceeds numerical tolerance"