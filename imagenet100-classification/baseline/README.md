# ResNet-18 baseline

Install the [environment](../env/README.md) and prepare the [dataset](../data/README.md). Run training and scoring from `imagenet100-classification/`.

```bash
bash baseline/run.sh
python evaluator/score.py
```

For a single prediction, run `python result/infer.py path/to/image.jpg`. Set `CUDA_VISIBLE_DEVICES` to select the GPU on a multi-GPU host.

| Parameter | Value |
| --- | --- |
| Input | 96 × 96 RGB, scaled to [−1, 1] |
| Training augmentation | Random resized crop (area scale 0.35–1.0), random horizontal flip |
| Evaluation transform | Resize short side to 112, center crop to 96 |
| Optimizer | Nesterov SGD, momentum 0.9, weight decay 0.0001 |
| Learning rate | Peak 0.1 × batch size / 256, 5% warmup, cosine decay |
| Loss | Cross-entropy with label smoothing 0.05 |
| Batch size / seed | 128 / 42 |

Training saves the checkpoint with the best complete validation accuracy. If time expires before the first validation completes, it saves the latest trained weights. Use `--result-dir` to select a fresh output directory for another run.
