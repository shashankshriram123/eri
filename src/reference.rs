//! Reference computations for later compiler verification.
//!
//! Integer equivalence is exact and separate from floating-point quantization error.
//! All matrix rows must match the input vector length. Empty matrices yield empty
//! outputs; rows with zero columns paired with empty inputs yield zero outputs.

/// Computes conventional integer matrix-vector multiplication of `weights` and `inputs`.
///
/// Returns one `i32` accumulation per weight row. All `i8` values are valid.
/// Operands must be widened before arithmetic, and accumulation must detect
/// `i32` overflow rather than silently wrap.
///
/// The implementation must panic on ragged rows, incompatible dimensions, or
/// accumulator overflow. Initial workloads are small enough to fit in `i32`.
pub fn standard_matvec(weights: &[Vec<i8>], inputs: &[i8]) -> Vec<i32> {
    let mut output = Vec::with_capacity(weights.len());

    for row in weights {
        // Panics on ragged rows or incompatible dimensions
        assert_eq!(
            row.len(),
            inputs.len(),
            "Row length {} does not match input length {}",
            row.len(),
            inputs.len()
        );

        let mut sum: i32 = 0;
        for i in 0..inputs.len() {
            // Widen to i32 BEFORE multiplying so i8 cannot overflow
            let product = (row[i] as i32) * (inputs[i] as i32);

            // Detect i32 overflow instead of silently wrapping in release mode
            sum = sum.checked_add(product).expect("i32 accumulator overflow");
        }

        output.push(sum);
    }

    output
}

/// Computes matrix-vector multiplication with ternary `weights` and INT8 `inputs`.
///
/// Returns one `i32` accumulation per row, exactly matching `standard_matvec`
/// for valid ternary weights, using no multiplication operations. Widen operands
/// before arithmetic, including negation of the minimum INT8 activation (-128).
///
/// The implementation must panic on weights outside -1, 0, +1, ragged rows,
/// incompatible dimensions, or `i32` accumulator overflow.
pub fn ternary_matvec(weights: &[Vec<i8>], inputs: &[i8]) -> Vec<i32> {
    let mut output = Vec::with_capacity(weights.len());

    for row in weights {
        assert_eq!(
            row.len(),
            inputs.len(),
            "Row length {} does not match input length {}",
            row.len(),
            inputs.len()
        );

        let mut sum: i32 = 0;
        for i in 0..inputs.len() {
            // Widen to i32 BEFORE any arithmetic (handles -128 safely)
            let input = inputs[i] as i32;

            sum = match row[i] {
                1 => sum.checked_add(input).expect("i32 accumulator overflow"),
                -1 => sum.checked_sub(input).expect("i32 accumulator overflow"),
                0 => sum,
                invalid => panic!("Invalid ternary weight: {}", invalid),
            };
        }

        output.push(sum);
    }

    output
}

/// Computes conventional floating-point matrix-vector multiplication.
///
/// Takes rectangular `weights` and a compatible `inputs` vector, returning one
/// `f32` accumulation per row as a baseline for measuring quantization error.
/// Floating-point comparisons require a tolerance rather than integer equality.
///
/// The implementation must panic on ragged rows, incompatible dimensions,
/// non-finite operands, or non-finite arithmetic results. Finite arithmetic
/// may still round or underflow according to `f32` semantics.
pub fn float_matvec(weights: &[Vec<f32>], inputs: &[f32]) -> Vec<f32> {
    // Validate inputs upfront (also catches non-finite inputs if weights has 0 rows)
    for &x in inputs {
        assert!(x.is_finite(), "Non-finite input value: {}", x);
    }

    let mut output = Vec::with_capacity(weights.len());

    for row in weights {
        assert_eq!(
            row.len(),
            inputs.len(),
            "Row length {} does not match input length {}",
            row.len(),
            inputs.len()
        );

        let mut sum: f32 = 0.0;
        for i in 0..inputs.len() {
            let w = row[i];
            assert!(w.is_finite(), "Non-finite weight value: {}", w);

            let product = w * inputs[i];
            assert!(product.is_finite(), "Non-finite product overflow");

            sum += product;
            assert!(sum.is_finite(), "Non-finite accumulator overflow");
        }

        output.push(sum);
    }

    output
}
