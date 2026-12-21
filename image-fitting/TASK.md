# image-fitting

## 1. Task Description

Fit one coordinate network from scratch to each RGB image. Its decoder maps normalized pixel coordinates to RGB. All pixels of the current image are available during fitting.

## 2. Dataset

Natural-Image-16 contains 16 RGB images at 512 × 512 pixels. Use four images for development and twelve disjoint images for the official test. Freeze the architecture and fitting recipe before running the test split. [Data and split](data/README.md)

## 3. Evaluation Metrics

The primary score is the arithmetic mean of the 12 per-image RGB PSNR values in dB. The evaluator also reports RGB SSIM, parameter count, fitting time and peak allocated GPU memory per image. It clips predictions to [0, 1], uses unit peak intensity and floors MSE at 10⁻¹². SSIM uses an 11 × 11 Gaussian window (σ = 1.5), valid borders and equal RGB channel weights.

## 4. Baseline

FINER uses four width-256 variable-periodic hidden layers and a linear RGB head (198,915 parameters). The parameter ceiling is 397,059, the size of the default two-branch Split-Layer network. [FINER reference](https://github.com/liuzhen0212/FINER/tree/51a9254e371b1cbfacc408aee7a6d215d6fa0057) · [Training commands](baseline/README.md)

## 5. Expected Output

Save one self-contained TorchScript decoder per image in `result/<split>/<id>.pt`. Its forward method maps float32 coordinates of shape [N, 2] in (row, column) order to RGB of shape [N, 3]. The first and last pixel centers map to −1 and +1 on each axis. Embed `fit.json` with `image_id`, `steps`, `fit_seconds` and `peak_memory_bytes`. The evaluator renders the checkpoints independently against the pinned original images.

## 6. Constraints

- One A100 GPU and 10,000 optimizer updates per image.
- At most 397,059 model scalars per image, including stored buffers, embeddings and latent codes.
- Use one recipe across all images, without external training data, pretrained weights or cross-image warm starts. At evaluation the decoder receives coordinates only.

[Resource specification](source.json) · [Environment setup](env/README.md)
