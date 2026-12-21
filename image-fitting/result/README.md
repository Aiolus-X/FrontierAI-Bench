# Image-fitting reference results

Each method fit 16 independent decoders from scratch for 10,000 full-image updates per image on one NVIDIA A800-SXM4-80GB. The official score gives each of the 16 images equal weight.

| Method | Official PSNR (dB) | Mean SSIM | Parameters/image | Mean fit time (s/image) | Peak allocated GPU memory (MiB) | Weights and timing |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FINER | [41.8084](baseline/all.json) | 0.980827 | 198,915 | 191.89 | 3611.41 | [dev](baseline/dev) · [test](baseline/test) · [timing](baseline/timing.json) |
| SIREN | [39.7523](siren/all.json) | 0.973952 | 198,915 | 143.37 | 2587.41 | [dev](siren/dev) · [test](siren/test) · [timing](siren/timing.json) |
| PE-MLP | [31.8310](pe/all.json) | 0.888318 | 209,155 | 110.61 | 1605.53 | [dev](pe/dev) · [test](pe/test) · [timing](pe/timing.json) |

The source of reference scores for automation is [task.json](../task.json). For any set of valid official runs evaluated against the same references, the win rate is 100 times the fraction for which `baseline_comparison.beats_reference` is true. Ties count as zero wins. The [SIREN report](siren/all.json) includes a complete example of the comparison output.

To rescore a published baseline, prepare the [images](../data/README.md), then use its result directory.

```bash
python evaluator/score.py --split all --result-dir result/baseline --compare-baselines  # FINER
python evaluator/score.py --split all --result-dir result/siren --compare-baselines
python evaluator/score.py --split all --result-dir result/pe --compare-baselines
```

The 4-image development and 12-image test-subset reports are available as `dev.json` and `test.json` alongside each official report. Fitting time measures the synchronized optimizer loop. The timing files also record wall time. FINER used [this training revision](https://github.com/Aiolus-X/FrontierAI-Bench/tree/84b55894d4c813e5f9fe045b70955e7b8b093847/image-fitting). SIREN and PE-MLP used [this training revision](https://github.com/Aiolus-X/FrontierAI-Bench/tree/9fac5dbb25923fcbd3ba22379268da7974583ed9/image-fitting).

The following native-resolution center crops show the same four development images for FINER, SIREN and PE-MLP (top to bottom). Each label gives the PSNR on the full image.

![Center crops reconstructed by three methods](method-comparison.png)

[FINER test-subset reconstructions](test-reconstructions.png)

## Single-GPU concurrency

FINER on four development images, 1,000 steps each, on one A800-SXM4-80GB. Wall time includes worker startup. Device memory is the board-wide peak sampled by `nvidia-smi` at 1 Hz.

| Concurrent fits | Wall time (s) | Image-steps/s | Peak device memory (MiB) |
| ---: | ---: | ---: | ---: |
| 1 | 77.89 | 51.35 | 4,144 |
| 2 | 89.94 | 44.47 | 8,286 |
| 4 | 90.37 | 44.26 | 16,568 |

One fit at a time had the highest throughput. All three modes produced the same mean PSNR and SSIM at 1,000 steps. [Measurements](baseline/parallelism.json)
