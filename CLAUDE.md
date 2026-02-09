# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

dd-bm25 is a Rust library that implements BM25 full-text search ranking as a custom container/layout for differential dataflow. It enables incremental, streaming full-text search over arranged collections with support for fuzzy matching via Levenshtein edit distance.

## Build Commands

```bash
cargo build                    # Debug build
cargo build --release          # Optimized build
cargo test                     # Run all tests
cargo test <test_name>         # Run a single test by name
cargo fmt --check              # Check formatting
cargo clippy                   # Lint
cargo run                      # Run the example in main.rs
```

## Architecture

The library extends differential dataflow's storage layer by implementing custom containers that embed a BM25 inverted index alongside the stored keys.

### Key modules and data flow

- **`tokenize`** — Pluggable `Tokenizer` trait with `DefaultTokenizer` (alphanumeric split + lowercase, Tantivy-compatible) and `SimpleTokenizer` (whitespace split).
- **`index`** — `Bm25Index` holds the inverted index (postings lists, document lengths, FST for fuzzy matching). Built from the keys stored in a container.
- **`container`** — `Bm25Container<K, T>` implements differential dataflow's `BatchContainer` trait. Wraps a `Vec<K>` and an embedded `Bm25Index`. Parameterized by key type and tokenizer.
- **`search`** — `Score(f32)` wrapper that implements `Ord` for use in dataflow. Contains the BM25 IDF/TF scoring functions.
- **`operators`** — Glues everything into differential dataflow:
  - `Bm25Layout` — Custom `Layout` that uses `Bm25Container` for keys and standard `Vec` for vals/times/diffs.
  - `Bm25IndexBuilder` — Wraps `OrdValBuilder`; triggers `build_index()` at `done()`/`seal()` time.
  - `Bm25Search` — Extension trait on `Arranged` collections providing `bm25_search(query, edit_distance)`.

### Integration pattern

1. Insert `(K, V)` tuples into a differential dataflow `Collection`
2. Arrange with `Bm25Batcher`/`Bm25Builder`/`Bm25Spine` type aliases
3. At seal time, the builder constructs the inverted index from stored keys
4. Call `.bm25_search(query, edit_distance)` on the arranged trace
5. Results are a `Collection` of `((K, V, Score), T, R)` tuples

### BM25 parameters

Default values: `k1 = 1.2`, `b = 0.75`. Fuzzy matching uses the `fst` crate's Levenshtein automaton; `edit_distance = 0` uses fast exact lookups and skips FST overhead.

## Dependencies

- `differential-dataflow` 0.18 / `timely` 0.25 — Incremental dataflow framework
- `fst` 0.4.7 — Finite state transducers for fuzzy term matching
- `serde` / `serde_json` — Serialization (used in the example for JSON order data)
- `thiserror` — Error derive macros
