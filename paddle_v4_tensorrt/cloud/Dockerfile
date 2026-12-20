FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.12 and minimal OpenCV/system runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install pinned Python packages: CUDA 12 + cuDNN 9 + TensorRT 10.9 + ONNX Runtime 1.23.2
RUN pip3 install --no-cache-dir --break-system-packages \
    "numpy>=1.26,<2.3" \
    onnxruntime-gpu==1.23.2 \
    tensorrt-cu12==10.9.0.34 \
    pypdfium2==5.15.2 \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.30.0" \
    opencv-python-headless>=4.10.0 \
    pyclipper>=1.3.0 \
    psutil>=6.0.0 \
    loguru>=0.7.2 \
    pydantic>=2.0.0 \
    aiofiles>=24.0.0

# Copy models and server code
COPY models/ ./models/
COPY cloud/server.py .

# Create TRT engine cache directory
RUN mkdir -p /app/trt_cache

# Environment variables
ENV CUDA_VISIBLE_DEVICES=0
ENV PYTHONUNBUFFERED=1
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/tensorrt_libs:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:$LD_LIBRARY_PATH
ENV CUDA_MODULE_LOADING=LAZY

# TensorRT engine cache (persisted via Docker volume)
ENV TRT_ENGINE_CACHE_PATH=/app/trt_cache

# Default configuration
ENV NUM_WORKERS=8
ENV NUM_ENGINES=2
ENV DPI=100
ENV SERVER_PORT=8000
ENV INSTANCE_ID=v5_tensorrt

EXPOSE 8000

CMD ["python3", "server.py"]
