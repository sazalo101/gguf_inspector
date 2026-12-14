use gguf_inspector::inspect_file;
use std::collections::BTreeMap;
use std::env;
use std::process;

fn to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn main() {
    let path = env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: cargo run -- <path/to/model.gguf>");
        process::exit(1);
    });

    match inspect_file(&path) {
        Ok(summary) => {
            println!("GGUF v{} | {} tensors | {} metadata keys",
                summary.header.version,
                summary.header.tensor_count,
                summary.header.metadata_kv_count
            );

            // Group tensor counts and sizes by quantization type
            let mut by_type: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
            for t in &summary.tensors {
                let entry = by_type.entry(t.type_name).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += t.byte_size;
            }

            println!("\nQuantization breakdown:");
            for (qtype, (count, bytes)) in &by_type {
                println!("  {qtype:<8} {count:>4} tensors  {:>7.2} MB", to_mb(*bytes));
            }

            println!("\nFirst 10 tensors:");
            for t in summary.tensors.iter().take(10) {
                println!("  {:<30} {:?} [{}] -> {:.2} MB",
                    t.name, t.dimensions, t.type_name, to_mb(t.byte_size)
                );
            }

            let n_ctx = 1024;
            let weights_mb = to_mb(summary.total_tensor_bytes());
            let kv_mb = to_mb(summary.estimate_kv_cache_bytes(n_ctx).unwrap_or(0));
            let total_mb = to_mb(summary.estimate_total_ram_bytes(n_ctx));

            println!("\nRAM estimate (n_ctx={n_ctx}):");
            println!("  Weights on disk/RAM: {weights_mb:.2} MB");
            println!("  KV cache (FP16):     {kv_mb:.2} MB");
            println!("  Est. total runtime:  {total_mb:.2} MB (~{:.2} GB)", total_mb / 1024.0);
        }
        Err(err) => {
            eprintln!("Failed to inspect '{path}': {err}");
            process::exit(1);
        }
    }
}
