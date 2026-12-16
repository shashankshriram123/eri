//! Low-precision quantization with reconstruction scales: real ≈ integer × scale.
//!
//! Uses BitNet-style absmean weights and symmetric INT8 activations.
//! Unlike the paper's epsilon denominator, zero data is handled explicitly.
//! Reference: <https://arxiv.org/abs/2402.17764>.

/// Quantizes rectangular finite `weights` to ternary values and a shared scale.
///
/// The scale is the mean absolute magnitude; values are divided by it, rounded
/// with ties away from zero, and clipped to [-1, 1]. Empty or all-zero matrices
/// preserve shape and return scale 1.0. Panics on ragged or non-finite input.
/// Statistics use `f64`; a positive scale below the `f32` range is clamped to
/// the smallest positive subnormal so the returned scale remains usable.
pub fn absmean_quantize(weights: &[Vec<f32>]) -> (Vec<Vec<i8>>, f32) {
    let cols = weights.first().map_or(0, Vec::len);
    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for row in weights {
        assert_eq!(row.len(), cols, "Ragged weight matrix");
        for &weight in row {
            assert!(weight.is_finite(), "Non-finite weight");
            total += f64::from(weight).abs();
            count += 1;
        }
    }
    let scale = if total == 0.0 {
        1.0
    } else {
        positive_scale(total / count as f64)
    };
    let quantized = weights
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| (f64::from(w) / f64::from(scale)).round().clamp(-1.0, 1.0) as i8)
                .collect()
        })
        .collect();
    (quantized, scale)
}

/// Quantizes finite `activations` symmetrically to [-127, 127].
///
/// Returns a same-length vector and reconstruction scale max(abs(x)) / 127.
/// Ties round away from zero; -128 is unused. Empty or all-zero inputs return
/// scale 1.0. A positive subnormal scale is clamped as in `absmean_quantize`.
/// Panics on NaN or infinity.
pub fn absmax_quantize(activations: &[f32]) -> (Vec<i8>, f32) {
    let mut maximum = 0.0_f64;
    for &value in activations {
        assert!(value.is_finite(), "Non-finite activation");
        maximum = maximum.max(f64::from(value).abs());
    }
    let limit = f64::from(i8::MAX);
    let scale = if maximum == 0.0 {
        1.0
    } else {
        positive_scale(maximum / limit)
    };
    let quantized = activations
        .iter()
        .map(|&value| {
            (f64::from(value) / f64::from(scale))
                .round()
                .clamp(-limit, limit) as i8
        })
        .collect();
    (quantized, scale)
}

/// Reconstructs ternary `weights` using a finite, nonnegative `scale`.
///
/// Returns a same-shaped float matrix. Empty shapes are preserved and scale zero
/// yields zeros. Panics on ragged rows, non-ternary values, or invalid scales.
pub fn dequantize_weights(weights: &[Vec<i8>], scale: f32) -> Vec<Vec<f32>> {
    validate_scale(scale);
    let cols = weights.first().map_or(0, Vec::len);
    weights
        .iter()
        .map(|row| {
            assert_eq!(row.len(), cols, "Ragged weight matrix");
            row.iter()
                .map(|&weight| {
                    assert!((-1..=1).contains(&weight), "Invalid ternary weight");
                    f32::from(weight) * scale
                })
                .collect()
        })
        .collect()
}

/// Reconstructs `output` using both finite, nonnegative reconstruction scales.
///
/// Returns one `f32` per integer; empty output stays empty and a zero scale
/// yields zeros. Uses `f64` intermediates to avoid premature overflow/underflow,
/// then rounds to `f32`. Panics on invalid scales or a non-finite final result.
pub fn rescale_output(output: &[i32], weight_scale: f32, activation_scale: f32) -> Vec<f32> {
    validate_scale(weight_scale);
    validate_scale(activation_scale);
    output
        .iter()
        .map(|&value| {
            let scaled =
                (f64::from(value) * f64::from(weight_scale) * f64::from(activation_scale)) as f32;
            assert!(scaled.is_finite(), "Non-finite rescaled output");
            scaled
        })
        .collect()
}

/// Converts a positive `f64` scale to a nonzero `f32`, protecting subnormal inputs.
fn positive_scale(scale: f64) -> f32 {
    (scale as f32).max(f32::from_bits(1))
}

/// Rejects negative or non-finite reconstruction `scale`; zero is valid.
fn validate_scale(scale: f32) {
    assert!(
        scale.is_finite() && scale >= 0.0,
        "Invalid reconstruction scale"
    );
}
