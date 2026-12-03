FROM rust:bookworm AS build
WORKDIR /workspace
COPY crates/draft-core/ crates/draft-core/
COPY crates/draft-service/Cargo.toml crates/draft-service/Cargo.lock crates/draft-service/
COPY crates/draft-service/src/ crates/draft-service/src/
RUN cargo build --locked --release --manifest-path crates/draft-service/Cargo.toml --target-dir /build

FROM debian:bookworm-slim
COPY --from=build /build/release/draft-service /usr/local/bin/draft-service
COPY infrastructure/seeders/heroes.json infrastructure/seeders/scoring_seed.json /data/
ENV DRAFT_SEED_DIR=/data DRAFT_LISTEN_ADDR=0.0.0.0:8090
USER 65534:65534
EXPOSE 8090
ENTRYPOINT ["/usr/local/bin/draft-service"]
