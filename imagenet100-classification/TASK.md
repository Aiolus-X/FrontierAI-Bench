# imagenet100-classification

## 1. Task Description

Predict the WordNet synset ID (WNID) of the main object in an image. Each image has one label among 100 classes.

## 2. Dataset

| ImageNet-100 split | Images | Use |
| --- | ---: | --- |
| Train | 121,689 | Fit model parameters |
| Validation | 5,000 | Select the checkpoint |
| Test | 5,000 | Compute the final score |

[Download and split definition](data/README.md)

## 3. Evaluation Metric

Top-1 accuracy is the number of correct predictions divided by the number of test images. The evaluator uses one center crop per image and reports accuracy in [0, 1].

## 4. Baseline

Train a ResNet-18 with a 100-class output layer from random initialization using FP16 mixed precision on one NVIDIA GPU. [ResNet paper](https://arxiv.org/abs/1512.03385) · [Training recipe and commands](baseline/README.md)

## 5. Expected Output

| File | Contents |
| --- | --- |
| `result/model.pt` | Model weights and ordered WNIDs |
| `result/infer.py` | Model definition and single-image inference entry point |

## 6. Constraints

- Use only the designated training images for parameter updates. External data, pretrained weights, teacher models and ensembles are prohibited.
- Use one 16 GB GPU, up to 8 CPU cores, 32 GB RAM and 20 GB of writable disk.
- Stop after 10 epochs or 600 seconds, whichever comes first. Training, validation and checkpoint writing share the time budget.

[Resource specification](source.json) · [Environment setup](env/README.md)
