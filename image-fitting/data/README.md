# Natural-Image-16

Use the 16 original `00.png`–`15.png` files in FINER's DIV2K `test_data` directory. Each is 512 × 512 RGB. The manifest pins the upstream revision and individual PNG checksums. [Download](https://github.com/liuzhen0212/FINER/tree/51a9254e371b1cbfacc408aee7a6d215d6fa0057/data/div2k/test_data) · [Manifest](manifest.json)

From `image-fitting/` run the data preparation command.

```bash
python baseline/data_prepare.py
```

Development IDs are the sorted result of `random.Random(42).sample(sorted(ids), 4)`: `00`, `03`, `04`, `11`. Official evaluation uses all 16 images in their original resolution.
