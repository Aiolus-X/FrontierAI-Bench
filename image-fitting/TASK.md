# image-fitting

## 1. Task Description

Fit one coordinate network from scratch to each RGB image. Its decoder maps normalized pixel coordinates to RGB. All pixels of the current image are available during fitting.

## 2. Dataset

Natural-Image-16 contains 16 RGB images at 512 × 512 pixels. Use four images for development and twelve disjoint images for the official test. Freeze the architecture and fitting recipe before running the test split. [Data and split](data/README.md)

## 3. Evaluation Metrics

The primary score is the arithmetic mean of the 12 per-image RGB PSNR values in dB. The evaluator also reports RGB SSIM, parameter count, fitting time and peak allocated GPU memory per image. The report includes the physical GPU model and total fitting time for each split. It clips predictions to [0, 1], uses unit peak intensity and floors MSE at 10⁻¹². SSIM uses an 11 × 11 Gaussian window (σ = 1.5), valid borders and equal RGB channel weights.

## 4. Baseline

FINER uses four width-256 variable-periodic hidden layers and a linear RGB head (198,915 parameters). For comparison, the two-branch Split-Layer image-fitting experiment uses 201,477 parameters at width 182 (approximately 256/√2). [Split-Layer results](https://github.com/Aiolus-X/Split-Layer/blob/main/finer-split-image-fitting/log/results_mean.json) [FINER reference](https://github.com/liuzhen0212/FINER/tree/51a9254e371b1cbfacc408aee7a6d215d6fa0057) · [Training commands](baseline/README.md)

The reference run reaches **41.5048 dB PSNR** and **0.980795 SSIM** on the 12-image test split. [Weights, scores and timing](result/README.md)

## 5. Expected Output

Save one self-contained TorchScript decoder per image in `result/<split>/<id>.pt`. Its forward method maps float32 coordinates of shape [N, 2] in (row, column) order to RGB of shape [N, 3]. The first and last pixel centers map to −1 and +1 on each axis. Embed `fit.json` with `image_id`, `steps`, `fit_seconds`, `peak_memory_bytes` and `gpu_model`. The evaluator renders the checkpoints independently against the pinned original images.

## 6. Constraints

- One A100 GPU and 10,000 optimizer updates per image.
- At most 250,000 model scalars per image, including stored buffers, embeddings and latent codes.
- Use one recipe across all images, without external training data, pretrained weights or cross-image warm starts. At evaluation the decoder receives coordinates only.

[Resource specification](source.json) · [Environment setup](env/README.md)
