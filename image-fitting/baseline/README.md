# FINER baseline

From `image-fitting/`, activate the [environment](../env/README.md) and prepare the [data](../data/README.md).

```bash
bash baseline/run.sh --split dev
python evaluator/score.py --split dev > result/dev.json
bash baseline/run.sh --split test
python evaluator/score.py --split test > result/test.json
```

Fit a fresh FINER per image with seed 42 + numeric image ID. Each update uses all 262,144 pixels and minimizes MSE on RGB normalized to [−1, 1]. Use fused Adam and decay the learning rate exponentially from 0.0005 to one tenth over 10,000 steps. Each activation is sin(30 × (1 + |z|) × z), with the amplitude factor detached. Training uses FP32 tensors with TF32 matrix multiplication enabled. Scoring uses full FP32 precision.

Fitting time covers the synchronized optimizer loop. Peak memory is the per-image maximum allocated by PyTorch from target and model allocation through the final step. Use `--result-dir` to keep separate runs and `--steps` for short development checks.

Use `--jobs 4` to fit four images concurrently on the same GPU. Each fit runs in its own process with a separate model, optimizer, seed and memory counter. The trainer saves split wall time and aggregate image-steps/s in `result/<split>/timing.json`. Per-image fit times overlap during concurrent runs.

The single-GPU reference uses `--jobs 1`, the fastest of the three measured settings on A800. [Concurrency comparison](../result/README.md#single-gpu-concurrency)
