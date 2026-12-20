# ImageNet-100

Download the ten ZIP archives from the pinned CMC subset release (8.49 GB). Use of the images is subject to the ImageNet terms. [Dataset download](https://huggingface.co/datasets/asafaa/imagenet100-cmc/tree/6cc705b814f3a19af8e801d25bb55995ef0ce13e) · [CMC class list](https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt) · [ImageNet terms](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

Run from `imagenet100-classification/`.

```bash
set -e
mkdir -p data/archives
base='https://huggingface.co/datasets/asafaa/imagenet100-cmc/resolve/6cc705b814f3a19af8e801d25bb55995ef0ce13e'
while read -r digest file; do
  curl -fL --retry 3 -C - -o "data/archives/$file" "$base/$file"
done < data/SHA256SUMS
(cd data/archives && sha256sum --check ../SHA256SUMS)
python baseline/data_prepare.py --archives data/archives --output data/prepared
```

The output layout is `data/prepared/{train,val,test}/<wnid>/*.jpg`. Within each original training class, rank filenames by their SHA-256 digest, breaking ties by filename. Reserve the first 50 for validation and use the rest for training. The original validation images form the test set. Class indices follow lexicographic WNID order.
