# image-fitting

## 1. Task Description

Fit one coordinate network from scratch to each RGB image. Its decoder maps normalized pixel coordinates to RGB. All pixels of the current image are available during fitting.

## 2. Dataset

Natural-Image-16 contains 16 RGB images at 512 × 512 pixels. Use four images for development and freeze the recipe before fitting the twelve remaining images. The official evaluation includes all sixteen images, including the four development images. [Data and split](data/README.md)

## 3. Evaluation Metrics

The primary score is the arithmetic mean of all 16 per-image RGB PSNR values in dB. Each image contributes 1/16. The 4-image development and 12-image test-subset scores are diagnostics. The evaluator also reports RGB SSIM, parameter count, fitting time and peak allocated GPU memory per image. The report includes the physical GPU model and total fitting time for each split. It clips predictions to [0, 1], uses unit peak intensity and floors MSE at 10⁻¹². SSIM uses an 11 × 11 Gaussian window (σ = 1.5), valid borders and equal RGB channel weights.

Use [baseline_scores.json](baseline_scores.json) for reference comparisons. An agent beats the reference when its official score strictly exceeds the highest stored baseline score.

## 4. Baselines

All three methods fit one network per image with four width-256 hidden layers and a linear RGB head. They differ in how they represent spatial detail.

| Method | Coordinate representation | Trainable parameters per image |
| --- | --- | ---: |
| FINER | Variable-periodic hidden activations, `sin(30 × (1 + abs(z)) × z)`. The frequency changes with the affine response `z`. | 198,915 |
| SIREN | Raw coordinates pass through sine hidden layers, `sin(30 × z)`. The first layer and subsequent layers use different weight initialization scales to keep the periodic signal trainable. | 198,915 |
| PE-MLP | Concatenate the two coordinates with sine and cosine features at ten frequencies (1 through 512, doubling each time). A ReLU MLP maps the 42 input features to RGB. | 209,155 |

The FINER repository supplies the model definitions and method-specific learning rates. This task fixes the data split, seed policy and step budget across methods. [Pinned reference implementation](https://github.com/liuzhen0212/FINER/blob/51a9254e371b1cbfacc408aee7a6d215d6fa0057/models.py) · [Training and scoring commands](baseline/README.md) · [Reference results and checkpoints](result/README.md)

For context, the width-182 two-branch Split-Layer image-fitting model uses 201,477 parameters. [Split-Layer results](https://github.com/Aiolus-X/Split-Layer/blob/main/finer-split-image-fitting/log/results_mean.json)

## 5. Expected Output

Save one self-contained TorchScript decoder per image in `result/<split>/<id>.pt`. Its forward method maps float32 coordinates of shape [N, 2] in (row, column) order to RGB of shape [N, 3]. The first and last pixel centers map to −1 and +1 on each axis. Embed `fit.json` with `image_id`, `steps`, `fit_seconds`, `peak_memory_bytes` and `gpu_model`. The evaluator renders the checkpoints independently against the pinned original images.

## 6. Constraints

- One A100 GPU and 10,000 optimizer updates per image.
- At most 250,000 model scalars per image, including stored buffers, embeddings and latent codes.
- Use one recipe across all images, without external training data, pretrained weights or cross-image warm starts. At evaluation the decoder receives coordinates only.

[Resource specification](source.json) · [Environment setup](env/README.md)
