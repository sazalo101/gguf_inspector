# gguf_inspector

Fast, zero-copy Rust library, CLI, and Python extension (PyO3) for inspecting GGUF model headers, metadata, tensor quantization breakdowns, and runtime RAM requirements.

## CLI Usage

    cargo run -- path/to/model.gguf

## Python Usage

    pip install maturin
    maturin develop --release

In Python:

    import gguf_inspector
    info = gguf_inspector.inspect_gguf("path/to/model.gguf", n_ctx=1024)
    print(info)
