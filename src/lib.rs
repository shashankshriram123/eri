//! Numerical engine for eri: synthetic inputs, quantization, and reference operations.
//!
//! Quantization may introduce approximation error; equivalent integer reference
//! computations must agree exactly.

pub mod matrix;
pub mod quantization;
pub mod reference;
