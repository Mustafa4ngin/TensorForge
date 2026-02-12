FROM gcc:13.3

# Quality note: image of the task needs to be reproducible from the pinned checkout - no source patch on the Dockerfile is to be applied.

ENTRYPOINT []

RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed/TensorForge

COPY . .

RUN mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc)

RUN cd build && ctest --output-on-failure
