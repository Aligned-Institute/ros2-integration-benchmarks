FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa

WORKDIR /app

# Minimal headless rendering libs for MuJoCo CPU physics + C++20 SIMD toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    make \
    libgl1 \
    libosmesa6 \
    libglfw3 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY cpp ./cpp
COPY hdc_robotics ./hdc_robotics
COPY ros2 ./ros2
COPY examples ./examples
COPY sandbox ./sandbox
COPY tests ./tests

RUN make -C cpp CXX=g++ all && pip install --no-cache-dir -e ".[dev,sim]"

CMD ["sh", "-c", "./cpp/build/bench_kernel && python -m unittest discover -s tests -v && python sandbox/step4_benchmark_baselines.py"]
