FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-pip python3-dev python3-venv openmpi-bin libopenmpi-dev libnuma1 git \
    libgl1 libglib2.0-0 ninja-build cmake && \
    python3 -m venv /opt/trt && /opt/trt/bin/python -m pip install --no-cache-dir uv==0.14.0
ENTRYPOINT ["/bin/bash"]
