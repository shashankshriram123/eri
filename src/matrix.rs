//! Synthetic numerical inputs sampled using the thread-local random generator.

use rand::RngExt;

/// Generates a rectangular matrix with `rows` rows and `cols` columns.
///
/// Returns random weights restricted to -1, 0, and +1. Zero rows produce an
/// empty matrix; zero columns produce empty rows. Values are sampled uniformly.
/// Results are not seeded for reproducibility.
pub fn generate_ternary(rows: usize, cols: usize) -> Vec<Vec<i8>> {
    let mut rng = rand::rng();
    let mut matrix = Vec::with_capacity(rows);

    for _ in 0..rows {
        let mut row = Vec::with_capacity(cols);

        for _ in 0..cols {
            row.push(rng.random_range(-1..=1));
        }
        matrix.push(row);
    }
    matrix
}

/// Generates a rectangular floating-point weight matrix of shape `rows` by `cols`.
///
/// Returns uniformly sampled finite `f32` weights in [-1.0, 1.0]. Zero rows
/// produce an empty matrix; zero columns produce empty rows. Results are not
/// seeded for reproducibility.
pub fn generate_float(rows: usize, cols: usize) -> Vec<Vec<f32>> {
    let mut rng = rand::rng();
    let mut matrix = Vec::with_capacity(rows);

    for _ in 0..rows {
        let mut row = Vec::with_capacity(cols);

        for _ in 0..cols {
            row.push(rng.random_range(-1.0..=1.0));
        }
        matrix.push(row);
    }
    matrix
}

/// Generates `size` random signed 8-bit activations.
///
/// Returns a vector of length `size`, allowing the full range -128 through 127.
/// A zero size produces an empty vector. Values are sampled uniformly.
/// Results are not seeded for reproducibility.
pub fn generate_activations(size: usize) -> Vec<i8> {
    let mut rng = rand::rng();
    let mut activations = Vec::with_capacity(size);

    for _ in 0..size {
        activations.push(rng.random());
    }

    activations
}
