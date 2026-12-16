use eri::{
    matrix::generate_float,
    quantization::{absmax_quantize, absmean_quantize, rescale_output},
    reference::{float_matvec, standard_matvec, ternary_matvec},
};

/// Demonstrates the numerical pipeline for command-line dimensions: `eri ROWS COLS`.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: eri ROWS COLS (positive integers)".into());
    }
    let rows: usize = args[0].parse()?;
    let cols: usize = args[1].parse()?;
    if rows == 0 || cols == 0 {
        return Err("Demo dimensions must be positive".into());
    }
    let weights = generate_float(rows, cols);
    let inputs = generate_float(1, cols).remove(0);
    let (quantized_weights, weight_scale) = absmean_quantize(&weights);
    let (quantized_inputs, activation_scale) = absmax_quantize(&inputs);
    let standard = standard_matvec(&quantized_weights, &quantized_inputs);
    let ternary = ternary_matvec(&quantized_weights, &quantized_inputs);
    assert_eq!(
        standard, ternary,
        "Integer implementations must match exactly"
    );

    let reconstructed = rescale_output(&standard, weight_scale, activation_scale);
    let reference = float_matvec(&weights, &inputs);
    let squared_error: f64 = reconstructed
        .iter()
        .zip(&reference)
        .map(|(&actual, &expected)| (f64::from(actual) - f64::from(expected)).powi(2))
        .sum();
    println!("Matrix: {rows} × {cols}; integer results match exactly");
    println!("Weight scale: {weight_scale}; activation scale: {activation_scale}");
    println!("Quantization output MSE: {}", squared_error / rows as f64);
    Ok(())
}
