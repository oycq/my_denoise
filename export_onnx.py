#!/usr/bin/env python3
import torch

from net import Network


def _register_pixel_shuffle_unshuffle_symbolics(opset_version: int) -> None:
    """
    让 PyTorch ONNX 导出时把：
    - PixelUnshuffle / aten::pixel_unshuffle -> SpaceToDepth
    - PixelShuffle   / aten::pixel_shuffle   -> DepthToSpace
    """
    import torch.onnx.symbolic_helper as sym_help
    from torch.onnx import register_custom_op_symbolic

    def _pixel_unshuffle_symbolic(g, x, downscale_factor):
        r = sym_help._parse_arg(downscale_factor, "i")
        return g.op("SpaceToDepth", x, blocksize_i=r)

    def _pixel_shuffle_symbolic(g, x, upscale_factor):
        r = sym_help._parse_arg(upscale_factor, "i")
        # PyTorch PixelShuffle 对应 ONNX DepthToSpace 的 DCR 模式
        return g.op("DepthToSpace", x, blocksize_i=r, mode_s="DCR")

    register_custom_op_symbolic("aten::pixel_unshuffle", _pixel_unshuffle_symbolic, opset_version)
    register_custom_op_symbolic("aten::pixel_shuffle", _pixel_shuffle_symbolic, opset_version)


def main():
    model = Network().eval()

    # 加载训练好的权重
    #state_dict = torch.load("results/denoise_epoch_280.pth", map_location="cpu")
    #model.load_state_dict(state_dict)

    # Input shape: NCHW = 1x4x640x544
    dummy_input = torch.randn(1, 1, 1280, 1088, dtype=torch.float32)

    opset_version = 11
    _register_pixel_shuffle_unshuffle_symbolics(opset_version)

    torch.onnx.export(
        model,
        dummy_input,
        "network.onnx",
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )

    print("ONNX 导出完成: network.onnx")


if __name__ == "__main__":
    main()

