use crate::quant::dot_q8_0_f32;

/// Root Mean Square Layer Normalization (used in Qwen2, Llama, and SmolLM2).
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&xi, &wi)| xi * inv_rms * wi)
        .collect()
}

/// Applies Rotary Position Embedding (RoPE) in-place across all heads.
pub fn rope_apply(vec: &mut [f32], pos: usize, head_dim: usize, freq_base: f32) {
    assert!(head_dim % 2 == 0 && vec.len() % head_dim == 0);
    for head in vec.chunks_exact_mut(head_dim) {
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0 / freq_base.powf((i as f32) / (head_dim as f32));
            let theta = (pos as f32) * freq;
            let (sin, cos) = theta.sin_cos();
            let x0 = head[i];
            let x1 = head[i + 1];
            head[i] = x0 * cos - x1 * sin;
            head[i + 1] = x0 * sin + x1 * cos;
        }
    }
}

/// Numerically stable in-place softmax.
pub fn softmax(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in logits.iter_mut() {
        *v *= inv_sum;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Matrix-vector multiply using raw Q8_0 quantized rows.
pub fn matvec_q8_0(w_q8: &[u8], x: &[f32], out_dim: usize) -> Vec<f32> {
    let in_dim = x.len();
    assert!(in_dim % 32 == 0, "in_dim must be a multiple of 32");
    let row_bytes = (in_dim / 32) * 34;
    assert_eq!(w_q8.len(), out_dim * row_bytes);

    let mut out = Vec::with_capacity(out_dim);
    for row in w_q8.chunks_exact(row_bytes) {
        out.push(dot_q8_0_f32(row, x));
    }
    out
}

/// Grouped-Query Attention (GQA) for a single token against a KV cache.
/// `k_cache` and `v_cache` hold `[seq_len][n_kv_heads * head_dim]`.
pub fn gqa_attention(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), v_cache.len());
    let seq_len = k_cache.len();
    let group_size = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut out = vec![0.0f32; n_heads * head_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..n_heads {
        let kv_h = h / group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];

        for t in 0..seq_len {
            let k_head = &k_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
            let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
            scores[t] = dot * scale;
        }

        softmax(&mut scores);

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for t in 0..seq_len {
            let v_head = &v_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
            let w = scores[t];
            for d in 0..head_dim {
                out_head[d] += w * v_head[d];
            }
        }
    }

    out
}

/// SwiGLU Feed-Forward Network using Q8_0 weights.
pub fn swiglu_mlp_q8_0(
    x: &[f32],
    w_gate: &[u8],
    w_up: &[u8],
    w_down: &[u8],
    hidden_dim: usize,
    inter_dim: usize,
) -> Vec<f32> {
    let gate = matvec_q8_0(w_gate, x, inter_dim);
    let up = matvec_q8_0(w_up, x, inter_dim);
    let act: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    matvec_q8_0(w_down, &act, hidden_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_q8_matrix(rows: usize, cols: usize) -> Vec<u8> {
        let row_bytes = (cols / 32) * 34;
        let mut buf = vec![0u8; rows * row_bytes];
        for block in buf.chunks_exact_mut(34) {
            block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // scale = 0.5
            for i in 0..32 {
                block[2 + i] = 1u8; // weight = 0.5
            }
        }
        buf
    }

    #[test]
    fn rmsnorm_normalizes_unit_scale() {
        let x = vec![3.0, 4.0];
        let w = vec![1.0, 1.0];
        let y = rmsnorm(&x, &w, 1e-6);
        let rms = (y.iter().map(|v| v * v).sum::<f32>() / 2.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn rope_preserves_vector_norm() {
        let mut q = vec![1.5, -2.0, 0.5, 3.0];
        let norm_before: f32 = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        rope_apply(&mut q, 7, 4, 1_000_000.0);
        let norm_after: f32 = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        softmax(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn full_quantized_transformer_layer_forward_pass() {
        // Scaled Qwen2-style dimensions (divisible by 32)
        let dim = 64;
        let n_heads = 2;
        let n_kv_heads = 1; // GQA 2:1
        let head_dim = 32;
        let inter_dim = 128;

        let x = vec![0.1f32; dim];
        let norm_w = vec![1.0f32; dim];

        // 1. Attention block
        let h = rmsnorm(&x, &norm_w, 1e-6);
        let wq = fake_q8_matrix(n_heads * head_dim, dim);
        let wk = fake_q8_matrix(n_kv_heads * head_dim, dim);
        let wv = fake_q8_matrix(n_kv_heads * head_dim, dim);
        let wo = fake_q8_matrix(dim, n_heads * head_dim);

        let mut q = matvec_q8_0(&wq, &h, n_heads * head_dim);
        let mut k = matvec_q8_0(&wk, &h, n_kv_heads * head_dim);
        let v = matvec_q8_0(&wv, &h, n_kv_heads * head_dim);

        rope_apply(&mut q, 0, head_dim, 1_000_000.0);
        rope_apply(&mut k, 0, head_dim, 1_000_000.0);

        let attn_out = gqa_attention(&q, &[k], &[v], n_heads, n_kv_heads, head_dim);
        let proj = matvec_q8_0(&wo, &attn_out, dim);
        let x_mid: Vec<f32> = x.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();

        // 2. SwiGLU MLP block
        let h2 = rmsnorm(&x_mid, &norm_w, 1e-6);
        let w_gate = fake_q8_matrix(inter_dim, dim);
        let w_up = fake_q8_matrix(inter_dim, dim);
        let w_down = fake_q8_matrix(dim, inter_dim);
        let mlp_out = swiglu_mlp_q8_0(&h2, &w_gate, &w_up, &w_down, dim, inter_dim);

        let out: Vec<f32> = x_mid.iter().zip(mlp_out.iter()).map(|(a, b)| a + b).collect();
        assert_eq!(out.len(), dim);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
