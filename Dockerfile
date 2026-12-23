FROM debian:trixie-slim

# install build dependencies, Eigen3, BLAS, and Python3
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-venv \
    libeigen3-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# copy repo
COPY . .

# make sure we create these folders from scratch
RUN rm -rf build
RUN rm -rf model


# build C++ program
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --config Release

# run tests
RUN ctest --test-dir build --output-on-failure

# create venv for python and install packages
RUN python3 -m venv /app/.venv
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# export the ResNet18 model
RUN python export_resnet.py
