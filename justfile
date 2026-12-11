# List the recipes.
default:
    @just --list

# Everything CI checks, except semver-checks, which compares with the release on crates.io. Each
# build is with the default features and with every feature (`serde`).
check: lint test examples book
    cargo fmt --all --check
    cargo +1.88 check --locked
    cargo +1.88 check --all-features --locked
    RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --no-deps --locked
    RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --no-deps --all-features --locked
    cargo publish --dry-run --locked --allow-dirty
    cargo deny --locked check
    zizmor .github/workflows

# Format the code.
fmt:
    cargo fmt --all

# Lint and type-check, with the default features and with every feature.
lint:
    cargo clippy --all-targets --locked -- -D warnings
    cargo clippy --all-targets --all-features --locked -- -D warnings

# Run every test, doc tests included, with the default features and with every feature.
test:
    cargo nextest run --locked
    cargo test --doc --locked
    cargo nextest run --all-features --locked
    cargo test --doc --all-features --locked

# Run every example: each checks what the book says about it.
examples:
    for example in examples/*.rs; do cargo run --quiet --all-features --locked --example "$(basename "$example" .rs)" > /dev/null; done

# Build the book into docs/book. `mdbook serve docs --open` previews it as you edit.
book:
    mdbook build docs
