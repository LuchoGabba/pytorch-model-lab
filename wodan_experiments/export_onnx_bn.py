"""
Export the batchnorm SimpleModel checkpoint (cifar10_simplecnn_16-32_bn) to ONNX.

Architecture verified directly against the checkpoint's tensor shapes
(conv_layers.0/.1 weights, BatchNorm running stats, linear_layers.0.0 shape),
not just transcribed from the training command -- see conversation notes.
"""
import torch

from onnx_export_utils import load_simplemodel, export_and_verify

CHECKPOINT = "log/cifar10_simplecnn_16-32_bn/saved_models/29_checkpoint.pth.tar"
OUTPUT = "wodan_experiments/cifar10_simplecnn_bn.onnx"

# Reconstruct exactly the trained architecture
ARCH = dict(
    in_shape=(32, 32, 3),
    activation="relu",
    filters=[16, 32],
    strides=[2, 2],
    kernel_sizes=[3, 3],
    paddings=[0, 0],
    linear_widths=[64],
    num_classes=10,
    use_batch_norm=True,
)

model = load_simplemodel(CHECKPOINT, **ARCH)

dummy_input = torch.randn(1, 3, 32, 32)
max_error = export_and_verify(model, OUTPUT, dummy_input)

print(f"Exported {CHECKPOINT} to {OUTPUT}")
print(f"Max PyTorch/ONNX error: {max_error}")
