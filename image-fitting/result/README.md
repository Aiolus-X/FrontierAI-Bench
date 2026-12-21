# Reference results

The official score is the mean of 16 per-image PSNR values. The evaluator reads the stored references from [task.json](../task.json) when invoked with `--compare-baselines`. For a set of valid official runs, the percentage that beat the reference is 100 times the fraction with `baseline_comparison.beats_reference` set to true. Use the same task and reference version across comparisons.

## FINER

FINER, seed 42 + image ID, 10,000 full-image Adam updates per image. The run used one NVIDIA A800-SXM4-80GB, Python 3.11 and PyTorch 2.5.1+cu124. [Training code](https://github.com/Aiolus-X/FrontierAI-Bench/tree/84b55894d4c813e5f9fe045b70955e7b8b093847/image-fitting)

| Subset | Images | Mean PSNR (dB) | Mean SSIM | Parameters/image | Fit time (s/image) | Total fit time (s) | Peak allocated memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **all (official)** | **16** | **41.8084** | **0.980827** | 198,915 | 191.89 | 3070.23 | 3611.41 |
| dev | 4 | 42.7190 | 0.980921 | 198,915 | 191.86 | 767.46 | 3611.41 |
| test | 12 | 41.5048 | 0.980795 | 198,915 | 191.90 | 2302.77 | 3611.41 |

![Reconstructions from all 12 test decoders, labeled with image ID and PSNR in dB](test-reconstructions.png)

End-to-end job time was 3214.87 s from submission to completion. Per-image fitting time covers the optimizer loop. [Official 16-image report](baseline/all.json) · [Development measurements](baseline/dev.json) · [Test measurements](baseline/test.json) · [Wall times](baseline/timing.json)

To rescore the saved decoders, run the following command from the task directory after preparing the images.

```bash
python evaluator/score.py --split all --result-dir result/baseline --compare-baselines
```

## Single-GPU concurrency

Four development images, 1,000 steps each, on one A800-SXM4-80GB. Wall time includes worker startup. Device memory is the board-wide peak sampled by `nvidia-smi` at 1 Hz.

| Concurrent fits | Wall time (s) | Image-steps/s | Peak device memory (MiB) |
| ---: | ---: | ---: | ---: |
| 1 | 77.89 | 51.35 | 4,144 |
| 2 | 89.94 | 44.47 | 8,286 |
| 4 | 90.37 | 44.26 | 16,568 |

One fit at a time had the highest throughput. All three modes produced the same mean PSNR and SSIM at 1,000 steps. [Measurements](baseline/parallelism.json)
