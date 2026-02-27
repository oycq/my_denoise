#!/usr/bin/env python3
import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.group_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=1,
            padding=padding,
            groups=in_channels // 2,
            bias=False,
        )
        self.point_wise = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.group_conv(x)
        y = self.point_wise(y)
        y = self.act(y)
        return y + x


class Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pack = nn.PixelUnshuffle(2)
        self.unpack = nn.PixelShuffle(2)

        self.down2 = nn.PixelUnshuffle(2)
        self.down3 = nn.PixelUnshuffle(2)
        self.down4 = nn.PixelUnshuffle(2)

        self.up3 = nn.PixelShuffle(2)
        self.up2 = nn.PixelShuffle(2)
        self.up1 = nn.PixelShuffle(2)

        self.encode1 = SeparableConv2d(4, 4)
        self.encode2 = SeparableConv2d(16, 16)
        self.encode3 = SeparableConv2d(64, 64)
        self.encode4 = SeparableConv2d(256, 256)

        self.decode4 = SeparableConv2d(256, 256)
        self.decode3 = SeparableConv2d(64, 64)
        self.decode2 = SeparableConv2d(16, 16)
        self.decode1 = SeparableConv2d(4, 4)

        self.out = nn.Conv2d(4, 4, 3, stride=1, padding=1, bias=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        packed = self.pack(inp)
        enc1 = self.encode1(packed)
        x = self.down2(enc1)
        enc2 = self.encode2(x)
        x = self.down3(enc2)
        enc3 = self.encode3(x)
        x = self.down4(enc3)
        x = self.encode4(x)
        x = self.decode4(x)
        x = self.up3(x)
        x = self.decode3(x)
        x = self.up2(x)
        x = self.decode2(x)
        x = self.up1(x)
        x = self.decode1(x)
        x = packed + self.out(x)
        return self.unpack(x)
