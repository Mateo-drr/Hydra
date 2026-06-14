
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

class Snake(nn.Module):
    def __init__(self, channels: int, eps=1e-6):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.a = nn.Parameter(torch.ones(1, channels, 1, 1) / 2)

    def forward(self, x: Tensor) -> Tensor:
        x = x + (1/(self.a+self.eps)) * torch.sin(self.a * x) ** 2
        return x

class Hydra(nn.Module):
    def __init__(self, pixels: int, channels: int, eps=1e-6):
        super().__init__()
        self.pixels = pixels
        self.channels = channels
        self.eps = eps
        self.a = nn.Parameter(torch.rand(1, pixels, channels, 1, 1) *10)

    def forward(self, x: Tensor) -> Tensor:
        # shape [b, pixels, channels, kernel_h, kernel_w]
        x = x + (1/(self.a+self.eps)) * torch.sin(self.a * x) ** 2
        return x

class Conv2dEinsum(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        bias: bool = True,
    ):
        super().__init__()

        def _pair(x):
            return (x, x) if isinstance(x, int) else tuple(x)

        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.kernel_size  = _pair(kernel_size)
        self.stride       = _pair(stride)
        self.padding      = _pair(padding)

        # weight shape: (out_channels, in_channels, kH, kW)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            bound  = 1 / fan_in ** 0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        kH, kW     = self.kernel_size
        sH, sW     = self.stride
        pH, pW     = self.padding

        # padding
        if pH > 0 or pW > 0:
            x = F.pad(x, (pW, pW, pH, pH))   # (N, C, H+2pH, W+2pW)

        # sliding windows
        x = x.unfold(2, kH, sH)              # (N, C, oH, W', kH)
        x = x.unfold(3, kW, sW)              # (N, C, oH, oW, kH, kW)
        # x shape: (N, C, oH, oW, kH, kW)

        # convolution
        # n=batch, c=in_channels, h=out_height, w=out_width, p=kH, q=kW, o=out_channels
        out = torch.einsum("nchwpq, ocpq -> nohw", x, self.weight)

        # bias
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)

        return out


class HydraConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        input_size,
        stride=1,
        padding=0,
        bias: bool = True,
    ):
        super().__init__()

        def _pair(x):
            return (x, x) if isinstance(x, int) else tuple(x)

        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.kernel_size  = _pair(kernel_size)
        self.stride       = _pair(stride)
        self.padding      = _pair(padding)

        # weight shape: (out_channels, in_channels, kH, kW)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        # compute output spatial size
        H, W   = _pair(input_size)
        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding
        oH = (H + 2 * pH - kH) // sH + 1
        oW = (W + 2 * pW - kW) // sW + 1
        self.oH = oH
        self.oW = oW

        # one Snake per output position
        self.hydra = Hydra(oH * oW, in_channels)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            bound  = 1 / fan_in ** 0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:

        b, c, h, w = x.shape

        kH, kW = self.kernel_size
        sH, sW = self.stride
        pH, pW = self.padding

        # padding
        if pH > 0 or pW > 0:
            x = F.pad(x, (pW, pW, pH, pH))

        x = x.unfold(2, kH, sH).unfold(3, kW, sW) # (b, c, oH, oW, kH, kW)
        x = x.permute(0, 2, 3, 1, 4, 5) # (b, oH, oW, c, kH, kW)
        x = x.reshape(b, self.oH * self.oW, c, kH, kW) # (b, oH*oW, c, kH, kW)

        x = self.hydra(x) # (b, oH*oW, c, kH, kW)

        out = torch.einsum("bscpq, ocpq -> bso", x, self.weight) # (b, oH*oW, out_channels)
        out = out.permute(0, 2, 1).reshape(b, self.out_channels, self.oH, self.oW) # (b, o, oH, oW)

        # bias
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)

        return out
