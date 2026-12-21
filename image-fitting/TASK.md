# image-fitting

## 1. Task Description

Represent one RGB image with one implicit neural representation (INR). The decoder takes normalized pixel coordinates and returns RGB values. Each image gets its own model fitted from scratch.

## 2. Dataset

Natural-Image-16 contains 16 RGB images at 512 × 512 pixels. Use `00`, `03`, `04`, and `11` to develop the algorithm. Freeze the recipe and independently fit all 16 originals, including the development images, for the official score. All pixels in the current image are available for fitting. [Data and split](data/README.md)

## 3. Evaluation Metrics

Rank by arithmetic mean per-image RGB PSNR (dB) across all 16 images. The evaluator also reports mean SSIM, fit time (seconds/image), decode throughput (MPix/s) and serialized size (KiB/image). It clips rendered RGB to [0, 1], uses unit peak intensity and floors MSE at 10⁻¹². SSIM uses an 11 × 11 Gaussian window (σ = 1.5), valid borders and equal RGB channel weights.

## 4. Baseline

Split-FINER has four width-256 hidden layers. Each layer multiplies two independently projected FINER activations. The RGB head is linear. The decoder uses 397,059 scalar parameters per image. [Training recipe](baseline/README.md) · [FINER](https://github.com/liuzhen0212/FINER)

## 5. Expected Output

Save one self-contained TorchScript decoder per image in `result/all/{00..15}.pt`. Its forward method maps a float32 tensor of shape [N, 2] in (row, column) order to RGB of shape [N, 3]. The first and last pixel centers map to −1 and +1 on both axes. Embed `fit.json` with the image ID, optimizer step count and elapsed fitting time in seconds. Development runs write to `result/dev/`.

## 6. Constraints

- One A100 GPU. At most 10,000 optimizer updates and 397,059 model scalars per image, including parameters and persistent buffers.
- Fit each representation independently. Use one recipe for all images, with no external training data, pretrained weights or cross-image warm starts.
- At evaluation the decoder receives coordinates only. Per-image tables, encodings or latent codes must count toward the model budget. Do not embed targets in code or supply image sidecars.

[Resource specification](source.json)
