# gguf_inspector

Zero-dependency Rust library, CLI, and Python extension (PyO3) for inspecting GGUF v3 model headers, tensor quantization breakdowns, KV-cache RAM requirements, and running pure-Rust quantized transformer primitives.

## Features

- GGUF v3 Header & Tensor Parser: Streams metadata and tensor descriptors in < 1 MB RAM without loading weights.
- Pre-flight RAM Estimator: Calculates exact weight bytes and FP16 KV-cache memory for any n_ctx.
- Pure-Rust Quantized Kernels (src/quant.rs): IEEE-754 f16 decoding plus Q4_0 and Q8_0 dot-product kernels.
- Transformer Layer Primitives (src/transformer.rs): RMSNorm, RoPE, Grouped-Query Attention (GQA), Softmax, and SwiGLU MLP on Q8_0 weights.
- Python Bindings (PyO3): Call inspect_gguf directly from Python before loading models.

## Verified Benchmarks (4 GB RAM Laptop, CPU-only)

Model: qwen2.5-0.5b-instruct-q4_k_m.gguf (291 tensors, 462.96 MB weights, n_ctx=1024)

- Estimated runtime RAM: 725.0 MB | Actual peak RSS: 599.2 MB
- Generation speed: 22.4 tok/s (standard) vs 17.6 tok/s (prompt-lookup speculative)
- Eval pass rate: 3/3
- Rust release test suite: 10/10 passed in 0.00s

## CLI Usage

    cargo run -- path/to/model.gguf

## Rust Tests

    cargo test --release

## Python Usage

    pip install maturin
    maturin develop --release

In Python:

    import gguf_inspector
    print(gguf_inspector.inspect_gguf("path/to/model.gguf", n_ctx=1024))
