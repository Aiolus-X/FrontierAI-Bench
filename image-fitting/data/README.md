# Natural-Image-16

Use the 16 original `00.png`–`15.png` files in FINER's DIV2K `test_data` directory. Each is 512 × 512 RGB. The manifest pins the upstream revision and individual PNG checksums. [Download](https://github.com/liuzhen0212/FINER/tree/51a9254e371b1cbfacc408aee7a6d215d6fa0057/data/div2k/test_data) · [File checksums](manifest.json) · [Split IDs](../task.json)

From `image-fitting/` run the data preparation command.

```bash
python baseline/data_prepare.py
```

Development IDs are the sorted result of `random.Random(42).sample(sorted(ids), 4)`: `00`, `03`, `04`, `11`. The twelve test IDs are `01, 02, 05, 06, 07, 08, 09, 10, 12, 13, 14, 15`. Use the original resolution on both splits.

The official score weights all 16 images equally: four from development and twelve from the test subset.
