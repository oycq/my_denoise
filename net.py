#!/usr/bin/env python3
import torch
import torch.nn as nn


def _assert_even_channels(ch: int, name: str) -> None:
    # 你要求 groups = channel//2，因此 channel 必须是偶数
    if ch % 2 != 0:
        raise ValueError(f"{name} 必须是偶数以满足 groups=channel//2，但得到 {ch}")


class GroupSeparableConv2d(nn.Module):
    """
    按你的要求实现“可分离卷积”：
    - group conv: in->in, groups=in_channels//2（每组 2 个通道）
    - pointwise: 1x1, in->out
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        has_relu: bool = True,
    ) -> None:
        super().__init__()
        _assert_even_channels(in_channels, "in_channels")
        if in_channels < 2:
            raise ValueError(f"in_channels 需要 >=2 才能使用 groups=channel//2: got {in_channels}")

        self.group = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels // 2,
            bias=False,
        )
        self.point = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        self.act = nn.ReLU(inplace=True) if has_relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.group(x)
        x = self.point(x)
        return self.act(x)


class ConvBlock(nn.Module):
    """两层可分离卷积；可选在第一层做 stride=2 下采样。"""

    def __init__(self, in_channels: int, out_channels: int, *, downsample: bool = False) -> None:
        super().__init__()
        stride0 = 2 if downsample else 1
        self.conv0 = GroupSeparableConv2d(in_channels, out_channels, stride=stride0, has_relu=True)
        self.conv1 = GroupSeparableConv2d(out_channels, out_channels, stride=1, has_relu=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv0(x)
        x = self.conv1(x)
        return x


class Conv2DInterpolate(nn.Module):
    """
    用 conv + PixelShuffle(DepthToSpace) 等效替代 nearest 上采样（避免 Resize 算子）。

    说明：当 scale_factor=2 时，conv 会把通道变为原来的 4 倍，然后 PixelShuffle 恢复通道数，
    并把 H/W 放大 2 倍。

    为了更快：这里用 1x1 的分组卷积（groups=in_channels//2）做通道扩展并固定权重，
    与 nearest 的行为仍然完全等效（只是“复制值到 4 个子像素”，不需要 3x3 参与）。
    """

    def __init__(self, inputs_channel: int, scale_factor: int = 2) -> None:
        super().__init__()
        if scale_factor != 2:
            raise ValueError("当前网络每次上采样固定为 2 倍；如需更大倍率建议级联多次 2x。")
        _assert_even_channels(inputs_channel, "inputs_channel")
        if inputs_channel < 2:
            raise ValueError(f"inputs_channel 需要 >=2 才能使用 groups=channel//2: got {inputs_channel}")

        self.conv = nn.Conv2d(
            in_channels=inputs_channel,
            out_channels=inputs_channel * (scale_factor**2),
            kernel_size=1,
            bias=False,
            padding=0,
            groups=inputs_channel // 2,
        )
        self.depth2space = nn.PixelShuffle(scale_factor)
        self._init_weights(scale_factor=scale_factor)

    def _init_weights(self, scale_factor: int) -> None:
        with torch.no_grad():
            w = torch.zeros_like(self.conv.weight)
            # conv weight shape: [out_channels, in_channels/groups, 1, 1]
            # groups = C/2, 每组 2 个输入通道，对应 8 个输出通道（每个输入复制 4 份）。
            groups = self.conv.groups
            in_per_group = self.conv.in_channels // groups  # 2
            out_per_group = self.conv.out_channels // groups  # 8 (当 scale_factor=2)

            for g in range(groups):
                # 组内第 0 个输入通道 -> 组内前 4 个输出
                for k in range(scale_factor**2):
                    w[g * out_per_group + k, 0, 0, 0] = 1.0
                # 组内第 1 个输入通道 -> 组内后 4 个输出
                for k in range(scale_factor**2):
                    w[g * out_per_group + (scale_factor**2) + k, 1, 0, 0] = 1.0
            self.conv.weight.copy_(w)
        self.conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return self.depth2space(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # BPU/工具链：Resize(int16) 支持不佳，因此用 conv + PixelShuffle 等效替代 nearest 上采样
        self.upsample = Conv2DInterpolate(inputs_channel=in_channels, scale_factor=2)
        self.fuse = ConvBlock(in_channels + skip_channels, out_channels, downsample=False)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class Network(nn.Module):

    def __init__(self):
        super().__init__()

        self.pack = nn.PixelUnshuffle(2)
        self.unpack = nn.PixelShuffle(2)

        # 4 层 UNet（3 次下采样 + bottleneck），最大通道保持 28（和你原始网络一致）。
        # 注意：全程要求 groups=in_channels/2，因此所有通道都选偶数。
        c1, c2, c3, c4 = 16, 20, 24, 28

        # encoder（输入来自 pack 后 4 通道）
        self.enc1 = ConvBlock(4, c1, downsample=False)   # 1/2
        self.enc2 = ConvBlock(c1, c2, downsample=True)   # 1/4
        self.enc3 = ConvBlock(c2, c3, downsample=True)   # 1/8
        self.enc4 = ConvBlock(c3, c4, downsample=True)   # 1/16

        self.bottleneck = ConvBlock(c4, c4, downsample=False)

        # decoder
        self.dec3 = UpBlock(in_channels=c4, skip_channels=c3, out_channels=c3)  # 1/8
        self.dec2 = UpBlock(in_channels=c3, skip_channels=c2, out_channels=c2)  # 1/4
        self.dec1 = UpBlock(in_channels=c2, skip_channels=c1, out_channels=c1)  # 1/2

        # 输出到 packed 的 4 通道，再 residual + unpack 回原图
        self.out = nn.Conv2d(c1, 4, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, inp):
        packed = self.pack(inp)

        s1 = self.enc1(packed)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        x = self.bottleneck(s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.out(x)

        pred = packed + x
        pred = self.unpack(pred)
        return pred

