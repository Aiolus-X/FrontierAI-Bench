# Image fitting on Natural-Image-16

Fit a separate coordinate-to-RGB network to each 512 × 512 image. The official score is the arithmetic mean of 16 reconstruction PSNR values. Use four images for development and fit the remaining twelve with the frozen recipe.

| Baseline | Representation |
| --- | --- |
| FINER | Variable-periodic sine activations |
| SIREN | Sine activations with frequency-aware weight initialization |
| PE-MLP | Fixed positional encoding followed by a ReLU network |

[TASK.md](TASK.md) is the task prompt for the agent. [task.json](task.json) is the machine-readable specification for resources, image IDs, entry points and measured baseline scores. [Reference results](result/README.md) contains the trained decoders, timings and per-image measurements.

## Run a baseline

Activate the [environment](env/README.md) and run these commands from this directory.

```bash
python baseline/data_prepare.py
method=siren  # finer, siren, or pe
out="result/runs/$method"
for split in dev test; do
    bash baseline/run.sh --method "$method" --split "$split" --result-dir "$out"
done
python evaluator/score.py --split all --result-dir "$out" --compare-baselines > "$out/all.json"
```

For an agent submission, pass its output directory to the same scorer. The comparison reads the best measured reference from `task.json`. [Training recipes](baseline/README.md) · [Data preparation](data/README.md)
