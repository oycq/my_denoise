#!/usr/bin/env python3
import torch

from net import Network


def main():
    model = Network().eval()

    # 加载训练好的权重
    state_dict = torch.load("results/denoise_epoch_280.pth", map_location="cpu")
    #model.load_state_dict(state_dict)

    # Input shape: NCHW = 1x4x640x544
    dummy_input = torch.randn(1, 1, 1280, 1088, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        "network.onnx",
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )

    print("ONNX 导出完成: network.onnx")


if __name__ == "__main__":
    main()

