# Image-fitting baselines

[TASK.md](../TASK.md) is the agent-facing specification. [task.json](../task.json) defines the runner inputs, resource limits, scoring population and stored baseline scores.

From `image-fitting/`, activate the [environment](../env/README.md) and prepare the [data](../data/README.md). Run a method on both splits and score the sixteen saved decoders.

```bash
method=siren  # finer, siren, or pe
out="result/runs/$method"
for split in dev test; do
    bash baseline/run.sh --method "$method" --split "$split" --result-dir "$out"
done
python evaluator/score.py --split all --result-dir "$out" --compare-baselines > "$out/all.json"
```

| `--method` | Initial learning rate | Training target | Architecture |
| --- | ---: | --- | --- |
| `finer` (default) | 0.0005 | RGB scaled to [−1, 1] | FINER, ω = 30, detached amplitude factor |
| `siren` | 0.0005 | RGB scaled to [−1, 1] | Sine activations, first and hidden ω = 30 |
| `pe` | 0.001 | RGB in [0, 1] | Ten fixed frequency bands, raw coordinates, ReLU activations |

Each fit starts from seed 42 + numeric image ID. Fused Adam uses all 262,144 pixels per update and exponentially decays the learning rate to one tenth over 10,000 steps. Training uses FP32 tensors with TF32 matrix multiplication enabled. All exported decoders return RGB in the same units. The independent evaluator uses full FP32 precision. [FINER recipe](https://github.com/liuzhen0212/FINER/blob/51a9254e371b1cbfacc408aee7a6d215d6fa0057/run_finer.sh) · [SIREN recipe](https://github.com/liuzhen0212/FINER/blob/51a9254e371b1cbfacc408aee7a6d215d6fa0057/run_siren.sh) · [PE-MLP recipe](https://github.com/liuzhen0212/FINER/blob/51a9254e371b1cbfacc408aee7a6d215d6fa0057/run_pemlp.sh)

Use `--split dev` or `--split test` on the evaluator for subset diagnostics. For `--split all`, it requires both directories and checks that all 16 models completed 10,000 steps. The optional comparison reads the [baseline scores in task.json](../task.json).

Without an explicit `--result-dir`, FINER writes to `result/<split>/`; SIREN and PE-MLP write to `result/runs/<method>/<split>/`. Pass the same output root to the evaluator.

Fitting time covers the synchronized optimizer loop. Peak memory is the per-image maximum allocated by PyTorch from target and model allocation through the final step. Use `--result-dir` to keep separate runs and `--steps` for short development checks.

Use `--jobs 4` to fit four images concurrently on the same GPU. Each fit runs in its own process with a separate model, optimizer, seed and memory counter. The trainer saves split wall time and aggregate image-steps/s in `result/<split>/timing.json`. Per-image fit times overlap during concurrent runs.

The single-GPU reference uses `--jobs 1`, the fastest of the three measured settings on A800. [Concurrency comparison](../result/README.md#single-gpu-concurrency)
