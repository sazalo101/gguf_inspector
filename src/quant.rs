/// Converts an IEEE-754 half-precision (f16) bit pattern to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp_f32 = ((e + 127) as u32) << 23;
        let mant_f32 = (m & 0x03FF) << 13;
        return f32::from_bits(sign | exp_f32 | mant_f32);
    }

    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }

    let exp_f32 = (exp + 112) << 23;
    f32::from_bits(sign | exp_f32 | (mant << 13))
}

/// Dequantizes Q8_0 blocks (34 bytes per 32 weights: 2-byte f16 scale + 32 i8 weights).
pub fn dequantize_q8_0(raw: &[u8]) -> Vec<f32> {
    assert!(raw.len() % 34 == 0, "Q8_0 buffer must be a multiple of 34 bytes");
    let mut out = Vec::with_capacity((raw.len() / 34) * 32);
    for block in raw.chunks_exact(34) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &q in &block[2..34] {
            out.push(d * (q as i8 as f32));
        }
    }
    out
}

/// Computes dot product between Q8_0 quantized weights and an f32 input vector without full allocation.
pub fn dot_q8_0_f32(raw: &[u8], x: &[f32]) -> f32 {
    assert!(raw.len() % 34 == 0);
    assert_eq!((raw.len() / 34) * 32, x.len());

    let mut total = 0.0f32;
    for (block, x_chunk) in raw.chunks_exact(34).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut block_sum = 0.0f32;
        for i in 0..32 {
            block_sum += (block[2 + i] as i8 as f32) * x_chunk[i];
        }
        total += d * block_sum;
    }
    total
}

/// Computes dot product between Q4_0 quantized weights (18 bytes per 32 weights) and an f32 vector.
pub fn dot_q4_0_f32(raw: &[u8], x: &[f32]) -> f32 {
    assert!(raw.len() % 18 == 0);
    assert_eq!((raw.len() / 18) * 32, x.len());

    let mut total = 0.0f32;
    for (block, x_chunk) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut block_sum = 0.0f32;
        for j in 0..16 {
            let byte = block[2 + j];
            let lo = ((byte & 0x0F) as i8) - 8;
            let hi = ((byte >> 4) as i8) - 8;
            block_sum += (lo as f32) * x_chunk[j];
            block_sum += (hi as f32) * x_chunk[j + 16];
        }
        total += d * block_sum;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_f16_values() {
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn q8_0_dot_matches_dequantized_dot() {
        let mut block = [0u8; 34];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // scale = 0.5
        for i in 0..32 {
            block[2 + i] = (i as i8 - 16) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();

        let fast = dot_q8_0_f32(&block, &x);
        let deq = dequantize_q8_0(&block);
        let reference: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((fast - reference).abs() < 1e-4);
    }

    #[test]
    fn q4_0_dot_computes_correctly() {
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale = 1.0
        // Set all nibbles to 9 -> (9 - 8) = +1
        for j in 0..16 {
            block[2 + j] = 0x99;
        }
        let x = vec![2.0f32; 32];
        let res = dot_q4_0_f32(&block, &x);
        assert!((res - 64.0).abs() < 1e-5);
    }
}
