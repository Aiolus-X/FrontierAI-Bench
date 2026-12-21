# Split-FINER

From `image-fitting/`, activate the [environment](../env/README.md) and download the [data](../data/README.md).

```bash
bash baseline/run.sh --split dev
python evaluator/score.py --split dev
bash baseline/run.sh --split all
python evaluator/score.py --split all > result/score.json
```

Each image starts from a fresh seed (42 + numeric image ID). At each step, sample 4,096 pixel coordinates uniformly with replacement and minimize MSE on RGB rescaled to [−1, 1]. Use fused Adam for 10,000 steps with learning rate 0.0002 exponentially decayed to one tenth. The variable-periodic activation uses ω = 30 and detached amplitude scaling. Training uses FP32 tensors and enables TF32 matrix multiplication on A100. The evaluator renders the full coordinate grid with full FP32 precision.

The split network has two affine projections per hidden layer and 397,059 parameters. The corresponding single-branch FINER has 198,915. Use `--result-dir` for separate experiments and `--steps` for shorter development runs.
