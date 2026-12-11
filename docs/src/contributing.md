# Development

How to build, check and contribute is in
[CONTRIBUTING.md](https://github.com/BenjaminLucier/reinforcement/blob/main/CONTRIBUTING.md): the
toolchain, the commands CI runs, and how pull requests and commit messages are written.

The repository has four kinds of documentation, each with one job:

| Where | What | Checked by |
|---|---|---|
| `docs/` | this book: how to use the crate and why it works as it does | `mdbook build docs` |
| `src/` | the API reference, with an example for each item | doc tests |
| `spec/` | how each feature behaves, rule by rule, for maintainers and tests | the tests each page lists |
| `examples/` | the programs this book shows | `cargo run --example`, with `assert!`s |

The spec says how a feature behaves, precisely, for the people who change it; the book explains it
for the people who use it. A change to how something behaves updates the spec, the rustdoc and the
book in the same pull request.

## Examples

Code shown in the book lives in `examples/`, and is pulled into a page by anchor:

````markdown
```rust,ignore
{{#rustdoc_include ../../examples/dyna_q.rs:cliff}}
```
````

with `// ANCHOR: cliff` and `// ANCHOR_END: cliff` around the lines in the example. Each example
checks what its page says about it with `assert!`, so the book can't drift from the code. They run
offline, in seconds, and give the same output every time, with fixed seeds. CI runs them all:

```sh
for example in examples/*.rs; do cargo run --all-features --locked --example "$(basename "$example" .rs)"; done
```

`saving` needs the `serde` feature, and says so in `Cargo.toml`.

## Building the book

It needs mdBook with its Mermaid and KaTeX preprocessors, at the versions CI uses:

```sh
cargo install --locked mdbook@0.5.4 mdbook-mermaid@0.17.1 mdbook-katex@0.10.0
mdbook serve docs --open
```

`mdbook serve` rebuilds and reloads as you edit; `mdbook build docs` writes the book to
`docs/book/`. Invalid TeX fails the build. A broken link between pages doesn't, so read the
build's warnings.

Maths is `$...$` inline and `$$...$$` on lines of their own, rendered at build time by
mdbook-katex, with the notation of the [introduction](index.html#notation). Diagrams are Mermaid,
with no colours of their own, so that they follow the book's light or dark theme. Rustdoc has no
maths, so doc comments use plain notation and link to the book, at
`https://benjaminlucier.github.io/reinforcement/`, for the rest.

The book is published to
[benjaminlucier.github.io/reinforcement](https://benjaminlucier.github.io/reinforcement/) when a
version is released, so it describes the same version as the
[API docs on docs.rs](https://docs.rs/reinforcement/latest/reinforcement/).
