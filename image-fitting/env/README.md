# Environment

Linux x86-64, Python 3.11 and one NVIDIA A100 with a CUDA 12.4-compatible driver. Run from `image-fitting/`.

```bash
conda env create --prefix ./.conda --file env/environment.yml
conda activate "$PWD/.conda"
python -m pip install -r env/requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```
