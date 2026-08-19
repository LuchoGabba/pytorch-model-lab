"""
Shared helpers for exporting SimpleModel (models/cnn.py) checkpoints to ONNX.

Keeps the boilerplate (architecture reconstruction + checkpoint loading,
wrapping, export, and PyTorch/ONNX Runtime parity check) in one place so
each per-checkpoint export script only needs to declare its own
architecture kwargs and paths.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

# This module lives in wodan_experiments/, but `models` is a top-level
# package at the repo root, so the repo root must be on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.cnn import SimpleModel


class ExportWrapper(nn.Module):
    """
    SimpleModel.forward() returns (logits, (convolutions_out,)).
    Wrap it so the exported ONNX graph has a single tensor output: the logits.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _ = self.model(x)
        return logits


def load_simplemodel(checkpoint_path, **arch_kwargs):
    """
    Reconstruct a SimpleModel from `arch_kwargs` (the same keyword arguments
    accepted by models.cnn.SimpleModel), load `checkpoint_path`'s weights
    into it, and return it in eval() mode.

    Before calling load_state_dict, this compares the reconstructed model's
    parameter names/shapes against the checkpoint's, and raises a clear
    error naming the mismatch if `arch_kwargs` doesn't actually match what
    was trained (e.g. filters/strides/kernel_sizes/paddings lists that
    don't all have the same length silently build fewer conv layers than
    intended).
    """
    model = SimpleModel(**arch_kwargs)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["net"]

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    if missing or unexpected:
        raise ValueError(
            "Architecture mismatch between the reconstructed model and "
            f"'{checkpoint_path}'.\n"
            f"  Missing from checkpoint (model expects, checkpoint doesn't have): {missing}\n"
            f"  Unexpected in checkpoint (checkpoint has, model doesn't expect): {unexpected}\n"
            "This usually means filters/strides/kernel_sizes/paddings don't all have "
            "the same number of values, so the reconstructed model has a different "
            "number of conv layers than the one that was actually trained."
        )

    for key in model_keys:
        model_shape = tuple(model.state_dict()[key].shape)
        ckpt_shape = tuple(state_dict[key].shape)
        if model_shape != ckpt_shape:
            raise ValueError(
                f"Shape mismatch for '{key}': reconstructed model has {model_shape}, "
                f"checkpoint has {ckpt_shape}. Double-check filters/strides/kernel_sizes/"
                "paddings/linear_widths match the training command exactly."
            )

    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_and_verify(model, output_path, dummy_input, opset_version=17,
                       input_name="input", output_name="logits"):
    """
    Wrap `model` (a raw SimpleModel, or anything returning (logits, extras))
    for single-tensor-output export, export it to `output_path`, validate the
    ONNX graph, and check PyTorch/ONNX Runtime numerical parity on
    `dummy_input`. Returns the max absolute error between the two.
    """
    export_model = ExportWrapper(model)
    export_model.eval()

    torch.onnx.export(
        export_model,
        dummy_input,
        str(output_path),
        input_names=[input_name],
        output_names=[output_name],
        opset_version=opset_version,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_output = export_model(dummy_input).numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run([output_name], {input_name: dummy_input.numpy()})[0]

    return float(np.max(np.abs(torch_output - onnx_output)))
