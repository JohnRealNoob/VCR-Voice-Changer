FROM rust:1.96.1-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libasound2 libgl1 libwayland-client0 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/target/release/vc-rust /usr/local/bin/vc-rust
WORKDIR /data
ENTRYPOINT ["/usr/local/bin/vc-rust"]
CMD ["--server-only"]
