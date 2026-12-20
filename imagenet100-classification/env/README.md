# Environment

Linux x86-64 (glibc 2.28+), Python 3.11, GNU coreutils, curl and one 16 GB NVIDIA GPU with a CUDA 12.8-compatible driver.

Run these commands from `imagenet100-classification/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r env/requirements.txt
```
