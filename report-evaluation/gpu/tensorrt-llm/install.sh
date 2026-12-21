#!/bin/bash
# Recreate the Linux venv in a fresh volume attached to finqa-trt-base:cu128.
# Run inside that image with this directory mounted at /work and a new volume at /cache.
set -euo pipefail
export UV_HTTP_TIMEOUT=900 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=6 UV_LINK_MODE=hardlink UV_CACHE_DIR=/cache/uv
export NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1
test ! -e /cache/runtime || { echo "Refusing to overwrite an existing runtime"; exit 1; }
cd /work
/opt/trt/bin/uv venv --python /usr/bin/python3 /cache/runtime
export VIRTUAL_ENV=/cache/runtime
export PATH=$VIRTUAL_ENV/bin:/opt/trt/bin:$PATH
uv pip install --no-deps 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' --index-url https://download.pytorch.org/whl/cu128
uv pip install --no-deps 'https://pypi.nvidia.com/tensorrt-llm/tensorrt_llm-1.0.0-cp312-cp312-linux_x86_64.whl#sha256=60f20d80450bfc0676e4a19fe53bbf54bf29359d65b6515a3a0fa7c95d9fc52b' 'https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-10.11.0.33-py2.py3-none-manylinux_2_28_x86_64.whl#sha256=81ace8d3284fdbef0804c444a4d7555343ee079370e79c93cb328c7d9b08f968' 'https://pypi.nvidia.com/tensorrt-cu12-bindings/tensorrt_cu12_bindings-10.11.0.33-cp312-none-manylinux_2_28_x86_64.whl#sha256=a8f374f6d752ce4b0d4a8303d29c3ba9904eb29da0dc95b4db6b75c501997e4a'
grep -Ev '^(torch==|torchvision==|tensorrt-llm @ |tensorrt-cu12-(libs|bindings) @ )' installed.txt > /tmp/locked-remaining.txt
uv pip install --no-deps -r /tmp/locked-remaining.txt
uv pip check
