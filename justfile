# Canonical task entrypoint for AI coding agents

default:
  @just --list

fmt:
  cargo fmt --all

check:
  cargo fmt --check
  cargo clippy --locked --workspace --all-targets --all-features -- -D warnings

test:
  cargo test --locked --workspace --all-features
  cargo test --locked --no-default-features

release:
  cargo build --locked --release --workspace

kani:
  cargo kani -p rscaling-vk-layer --output-format terse
  cargo kani -p rscaling --no-default-features --output-format terse

verus:
  verus verus/rscaling_proofs.rs

cov:
  cargo llvm-cov --all-features --workspace

audit:
  cargo deny check
  cargo audit
  cargo machete
