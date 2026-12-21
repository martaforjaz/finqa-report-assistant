#!/bin/bash
set -eu
export VIRTUAL_ENV=/cache/runtime
export PATH=$VIRTUAL_ENV/bin:$PATH
lib=$VIRTUAL_ENV/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$lib/tensorrt_libs:$lib/torch/lib:$(echo $lib/nvidia/*/lib | tr ' ' ':'):/usr/local/cuda/lib64:/usr/lib/wsl/lib"
export CUDA_HOME=/usr/local/cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=2 MAX_JOBS=4
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export TLLM_LOG_LEVEL=INFO
export TLLM_WORKER_USE_SINGLE_PROCESS=1
export OMPI_MCA_btl_tcp_if_include=lo
export OMPI_MCA_oob_tcp_if_include=lo
export NCCL_SOCKET_IFNAME=lo
cd /bench
exec python -u /bench/server.py
