//! Deterministic fixtures test numerical contracts; seeded cases test equivalence.
use eri::{matrix::*, quantization::*, reference::*};
use rand::{RngExt, SeedableRng, rngs::StdRng};

/// Compares finite results using relative and absolute tolerance for float rounding.
fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(a.is_finite() && e.is_finite());
        assert!((a - e).abs() <= 1e-5 * e.abs().max(1.0), "{a} != {e}");
    }
}

/// Verifies ternary membership without requiring any particular random sample.
#[test]
fn test_generate_ternary() {
    assert!(
        generate_ternary(16, 32)
            .iter()
            .flatten()
            .all(|w| (-1..=1).contains(w))
    );
}

/// Verifies generator dimensions, empty shapes, finite float bounds, and vector length.
#[test]
fn test_matrix_dimensions() {
    for rows in 0..4 {
        for cols in 0..4 {
            let ternary = generate_ternary(rows, cols);
            let floats = generate_float(rows, cols);
            assert_eq!(ternary.len(), rows);
            assert_eq!(floats.len(), rows);
            assert!(ternary.iter().all(|r| r.len() == cols));
            assert!(floats.iter().all(|r| r.len() == cols));
            assert!(
                floats
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite() && (-1.0..=1.0).contains(x))
            );
        }
    }
    for size in 0..16 {
        assert_eq!(generate_activations(size).len(), size);
    }
}

/// Checks absmean scaling, clipping, zero rounding, and ties away from zero.
#[test]
fn test_absmean_quantization() {
    let (q, scale) = absmean_quantize(&[vec![-0.5, 0.5], vec![-2.0, 1.0]]);
    assert_eq!(q, vec![vec![-1, 1], vec![-1, 1]]);
    assert_eq!(scale, 1.0);
    assert_eq!(
        absmean_quantize(&[vec![0.1, -0.1, 2.9, -2.9]]).0,
        vec![vec![0, 0, 1, -1]]
    );
}

/// Checks symmetric bounds, reconstruction scale, and rounding ties.
#[test]
fn test_absmax_quantization() {
    let (q, scale) = absmax_quantize(&[-127.0, -0.5, 0.0, 0.5, 127.0]);
    assert_eq!(q, [-127, -1, 0, 1, 127]);
    assert_eq!(scale, 1.0);
    let (q, scale) = absmax_quantize(&[-2.0, 2.0]);
    assert_eq!(q, [-127, 127]);
    assert_close(&[scale], &[2.0 / 127.0]);
}

/// Checks the unit-scale convention for zeros and empty inputs, preserving shape.
#[test]
fn test_zero_quantization() {
    assert_eq!(
        absmean_quantize(&vec![vec![0.0; 3]; 2]),
        (vec![vec![0; 3]; 2], 1.0)
    );
    assert_eq!(absmean_quantize(&[]), (vec![], 1.0));
    assert_eq!(
        absmean_quantize(&[vec![], vec![]]),
        (vec![vec![], vec![]], 1.0)
    );
    assert_eq!(absmax_quantize(&[0.0, -0.0]), (vec![0, 0], 1.0));
    assert_eq!(absmax_quantize(&[]), (vec![], 1.0));
}

/// Checks reconstruction, zero scale, and empty shapes.
#[test]
fn test_dequantize_weights() {
    assert_eq!(
        dequantize_weights(&[vec![-1, 0, 1]], 0.25),
        vec![vec![-0.25, 0.0, 0.25]]
    );
    assert_eq!(
        dequantize_weights(&[vec![1, -1]], 0.0),
        vec![vec![0.0, 0.0]]
    );
    assert!(dequantize_weights(&[], 1.0).is_empty());
    assert_eq!(dequantize_weights(&[vec![]], 1.0), vec![Vec::<f32>::new()]);
}

/// Checks a hand-calculated integer product and empty dimensions.
#[test]
fn test_standard_matvec() {
    assert_eq!(
        standard_matvec(&[vec![2, -3], vec![4, 5]], &[7, -2]),
        [20, 18]
    );
    assert!(standard_matvec(&[], &[]).is_empty());
    assert_eq!(standard_matvec(&[vec![], vec![]], &[]), [0, 0]);
}

/// Checks known ternary results independently of the standard implementation.
#[test]
fn test_ternary_equivalence() {
    let weights = vec![vec![-1, 0, 1], vec![1, -1, -1]];
    let inputs = [-4, 2, 7];
    assert_eq!(ternary_matvec(&weights, &inputs), [11, -13]);
    assert_eq!(standard_matvec(&weights, &inputs), [11, -13]);
    assert!(ternary_matvec(&[], &[]).is_empty());
    assert_eq!(ternary_matvec(&[vec![]], &[]), [0]);
}

/// Uses a fixed seed for reproducible shape and value variation.
#[test]
fn test_randomized_equivalence() {
    let mut rng = StdRng::seed_from_u64(0);
    for rows in 0..16 {
        for cols in 0..32 {
            let weights: Vec<Vec<i8>> = (0..rows)
                .map(|_| (0..cols).map(|_| rng.random_range(-1..=1)).collect())
                .collect();
            let inputs: Vec<i8> = (0..cols).map(|_| rng.random()).collect();
            assert_eq!(
                standard_matvec(&weights, &inputs),
                ternary_matvec(&weights, &inputs)
            );
        }
    }
}

/// Checks widening before negation/multiplication at both INT8 endpoints.
#[test]
fn test_extreme_activations() {
    let weights = [vec![-1, 1], vec![1, -1]];
    let inputs = [i8::MIN, i8::MAX];
    assert_eq!(ternary_matvec(&weights, &inputs), [255, -255]);
    assert_eq!(standard_matvec(&weights, &inputs), [255, -255]);
    assert_eq!(standard_matvec(&[vec![i8::MIN]], &[i8::MIN]), [16384]);
}

/// Checks a float fixture and empty dimensions.
#[test]
fn test_float_matvec() {
    assert_close(
        &float_matvec(&[vec![0.5, -2.0], vec![1.0, 3.0]], &[4.0, 0.5]),
        &[1.0, 5.5],
    );
    assert!(float_matvec(&[], &[]).is_empty());
    assert_eq!(float_matvec(&[vec![]], &[]), [0.0]);
}

/// Checks scale composition and separates reconstruction from original-weight error.
#[test]
fn test_rescaling() {
    assert_close(&rescale_output(&[-4, 0, 8], 0.5, 0.25), &[-0.5, 0.0, 1.0]);
    assert_eq!(rescale_output(&[i32::MAX], 0.0, f32::MAX), [0.0]);
    assert!(rescale_output(&[], 1.0, 1.0).is_empty());
    let weights = [vec![0.1, 1.9]];
    let inputs = [127.0, 127.0];
    let (w, ws) = absmean_quantize(&weights);
    let (x, xs) = absmax_quantize(&inputs);
    let integer = standard_matvec(&w, &x);
    assert_eq!(integer, ternary_matvec(&w, &x));
    let result = rescale_output(&integer, ws, xs);
    let reconstructed_inputs: Vec<f32> = x.iter().map(|&v| f32::from(v) * xs).collect();
    assert_close(
        &result,
        &float_matvec(&dequantize_weights(&w, ws), &reconstructed_inputs),
    );
    assert_ne!(result, float_matvec(&weights, &inputs));
}

/// Checks rejection of ragged matrices and incompatible vector dimensions.
#[test]
fn test_invalid_dimensions() {
    assert!(std::panic::catch_unwind(|| absmean_quantize(&[vec![1.0], vec![]])).is_err());
    assert!(std::panic::catch_unwind(|| dequantize_weights(&[vec![1], vec![]], 1.0)).is_err());
    for weights in [vec![vec![1], vec![]], vec![vec![1, 0]]] {
        assert!(std::panic::catch_unwind(|| standard_matvec(&weights, &[1])).is_err());
        assert!(std::panic::catch_unwind(|| ternary_matvec(&weights, &[1])).is_err());
    }
    assert!(std::panic::catch_unwind(|| float_matvec(&[vec![1.0], vec![]], &[1.0])).is_err());
    assert!(std::panic::catch_unwind(|| float_matvec(&[vec![1.0]], &[])).is_err());
}

/// Checks NaN/infinity rejection and invalid reconstruction scales and ternary values.
#[test]
fn test_invalid_values() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(std::panic::catch_unwind(|| absmean_quantize(&[vec![value]])).is_err());
        assert!(std::panic::catch_unwind(|| absmax_quantize(&[value])).is_err());
        assert!(std::panic::catch_unwind(|| float_matvec(&[vec![value]], &[1.0])).is_err());
        assert!(std::panic::catch_unwind(|| float_matvec(&[], &[value])).is_err());
    }
    for scale in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(std::panic::catch_unwind(|| dequantize_weights(&[], scale)).is_err());
        assert!(std::panic::catch_unwind(|| rescale_output(&[], scale, 1.0)).is_err());
        assert!(std::panic::catch_unwind(|| rescale_output(&[], 1.0, scale)).is_err());
    }
    for weight in [i8::MIN, -2, 2, i8::MAX] {
        assert!(std::panic::catch_unwind(|| ternary_matvec(&[vec![weight]], &[0])).is_err());
        assert!(std::panic::catch_unwind(|| dequantize_weights(&[vec![weight]], 1.0)).is_err());
    }
}

/// Checks scale robustness for extreme finite magnitudes and subnormal values.
#[test]
fn test_scale_extremes() {
    let tiny = f32::from_bits(1);
    for magnitude in [tiny, f32::MIN_POSITIVE, f32::MAX] {
        let (weights, ws) = absmean_quantize(&[vec![-magnitude, magnitude]]);
        assert_eq!(weights, vec![vec![-1, 1]]);
        assert_eq!(ws, magnitude);
        let (inputs, xs) = absmax_quantize(&[-magnitude, magnitude]);
        assert!(xs.is_finite() && xs > 0.0);
        assert!(inputs[0] < 0 && inputs[1] > 0);
    }
    assert_eq!(absmean_quantize(&[vec![tiny, 0.0, 0.0]]).1, tiny);
    // Multiplying scales in f32 first would underflow or overflow unnecessarily.
    let small = rescale_output(&[i32::MAX], 1e-30, 1e-20)[0];
    assert!(small > 0.0);
    assert!((f64::from(small) / 2.147483647e-41 - 1.0).abs() < 1e-4);
    assert_eq!(rescale_output(&[0], f32::MAX, f32::MAX), [0.0]);
}

/// Checks checked accumulation and rejection of non-finite float results.
#[test]
fn test_overflow_rejection() {
    let count = (i32::MAX as usize / (128 * 128)) + 1;
    assert!(
        std::panic::catch_unwind(|| standard_matvec(
            &[vec![i8::MIN; count]],
            &vec![i8::MIN; count]
        ))
        .is_err()
    );
    let count = (i32::MAX as usize / 128) + 1;
    assert!(
        std::panic::catch_unwind(|| ternary_matvec(&[vec![-1; count]], &vec![i8::MIN; count]))
            .is_err()
    );
    assert!(std::panic::catch_unwind(|| float_matvec(&[vec![f32::MAX]], &[2.0])).is_err());
    assert!(std::panic::catch_unwind(|| float_matvec(&[vec![f32::MAX; 2]], &[1.0; 2])).is_err());
    assert!(std::panic::catch_unwind(|| rescale_output(&[2], f32::MAX, 1.0)).is_err());
}
