# CIFAR-10 Simple CNN 16-32 — padding 0

Baseline CNN trained on CIFAR-10 for ONNX export and converter testing.


## Architecture

Input: `3 x 32 x 32`

```text
Conv2d(3 → 16, kernel=3, stride=2, padding=0)
ReLU
Conv2d(16 → 32, kernel=3, stride=2, padding=0)
ReLU
Flatten
Linear(1568 → 64)
ReLU
Linear(64 → 10)
```

Spatial dimensions:

```text
32 × 32
  → 15 × 15
  → 7 × 7
```
Batch normalization: disabled.

Total trainable parameters: `106,154`.

## Training

Dataset: CIFAR-10

- Training samples: 50,000
- Test samples: 10,000
- Batch size: 128
- Test batch size: 100
- Epochs: 30
- Optimizer: SGD
- Initial learning rate: 0.1
- Momentum: 0.9
- Weight decay: 5e-4
- Scheduler: MultiStepLR
- LR milestones: epochs 10 and 20
- Seed: 0

Training augmentation:

- random horizontal flip
- random crop
- cutout

Input normalization: `standardize`.

## Command

Run from the repository root:

```bash
rm -rf log/cifar10_simplecnn_16-32

python train.py \
  -data Cifar-10 \
  -root "$(pwd)/data" \
  -norm standardize \
  -batch 128 \
  -tbatch 100 \
  -x 30 \
  -s 0 \
  -aug random_h_flip random_crop cutout \
  -test 1 \
  -model cnn \
  -act relu \
  -fil 16 32 \
  -str 2 2 \
  -ker 3 3 \
  -pad 0 0 \
  -lin 64 \
  -bn 0 \
  -l 0.1 \
  -sched MultiStep \
  -mile 10 20 \
  -optim SGD \
  -wd 0.0005 \
  -mom 0.9 \
  -en cifar10_simplecnn_16-32 \
  -save 1
```

The experiment output is written to:

```text
log/cifar10_simplecnn_16-32/
```

The final checkpoint after 30 epochs is expected at:

```text
log/cifar10_simplecnn_16-32/saved_models/29_checkpoint.pth.tar
```

## Results

Final epoch:

```text
Train loss:     1.1038
Train accuracy: 60.56 %

Test loss:      0.9420
Test accuracy:  66.89 %
```

Best observed test accuracy during the run:

```text
67.01 %
```

The best accuracy was reached near the end of training, with no indication of significant overfitting.

Total training time:

```text
11m 35s
```

## Notes

This experiment uses zero padding in both convolutional layers so that the resulting model does not require convolution padding support in downstream backends.

The repository's CNN spatial-dimension bookkeeping was updated to use the actual `Conv2d` output-size formula, allowing the first `Linear` layer size to be computed correctly for configurable kernel, stride, and padding values.

For this configuration, the convolutional output contains:

```text
32 channels × 7 × 7 = 1568 features
```

which determines the first fully connected layer:

```text
Linear(1568 → 64)
```

## ONNX export

The trained checkpoint can be exported using:

```bash
python experiments/export_onnx.py
```

The exported ONNX model is stored in:

```text
experiments/cifar10_simplecnn.onnx
```