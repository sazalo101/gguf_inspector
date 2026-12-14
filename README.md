# gguf_inspector

Fast, zero-copy Rust library, CLI, and Python extension (PyO3) for inspecting GGUF model headers, tensor quantization breakdowns, KV-cache RAM requirements, and running pure-Rust Q4_0/Q8_0 dot-product kernels.

## Verified Benchmarks (4 GB RAM Laptop, CPU-only)

Model: qwen2.5-0.5b-instruct-q4_k_m.gguf (291 tensors, 462.96 MB weights, n_ctx=1024)

- Estimated runtime RAM: 725.0 MB | Actual peak RSS: 599.2 MB
- Generation speed: 22.4 tok/s (standard) vs 17.6 tok/s (prompt-lookup speculative)
- Eval pass rate: 3/3

## CLI Usage

    cargo run -- path/to/model.gguf

## Python Usage

    pip install maturin
    maturin develop --release

In Python:

    import gguf_inspector
    print(gguf_inspector.inspect_gguf("path/to/model.gguf", n_ctx=1024))
