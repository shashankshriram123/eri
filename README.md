# eri (எரி)

**Burning intelligence into silicon.**

eri is an early-stage, educational project exploring a hardware-aware optimizing compiler for extreme low-bit neural networks. It aims to exploit model weights known at compile time to discover efficient implementations of neural network operations.

The initial focus is constant matrix-vector multiplication with ternary weights (−1, 0, +1), inspired by BitNet b1.58. The central question is: how much more efficient can inference become when the compiler knows the model's weights before execution?

Stage 1 numerical engine is implemented and ready for review: synthetic inputs, absmean ternary weight quantization, symmetric INT8 activation quantization, reference matrix-vector computations, and an end-to-end numerical demo. No compiler passes or code generation are implemented, and no performance improvements are claimed.

## Roadmap

The v0.1 goal is a minimal end-to-end compiler that:

- Accepts small ternary weight matrices.
- Converts matrix-vector computations into an arithmetic IR.
- Applies basic arithmetic and graph optimizations.
- Generates synthesizable Verilog.
- Verifies correctness against a Rust reference implementation.
- Measures synthesis results using Yosys.

Later goals include e-graph optimization with egg or Egglog, hardware-aware cost models, optimized CUDA kernels, and compiler-driven CUDA generation. Compiling an entire LLM is outside the initial scope.

## Development

The core compiler and numerical engine will use Rust. Planned tools include Verilog, Yosys / ABC, Icarus Verilog, CUDA / C++, and Python / PyTorch where appropriate. Initial development targets an Apple Silicon Mac, with NVIDIA hardware used for later CUDA experiments.

With a Rust toolchain installed:

```sh
cargo run -- 4 8
cargo check --all-targets
cargo test
```

The demo accepts positive row and column counts and reports exact integer equivalence and output mean squared quantization error. Demo inputs are random; randomized equivalence tests use a fixed seed.

Scales reconstruct values as `integer × scale`. Weight scales use the mean absolute weight; activation scales use the maximum absolute activation divided by `i8::MAX`. Both quantizers round ties away from zero and use scale `1.0` for empty or all-zero inputs. Positive scales too small for `f32` are clamped to its smallest positive subnormal. Statistics and rescaling use `f64` intermediates; outputs and scales remain `f32`.

Invalid dimensions, non-finite values, invalid ternary weights, and overflow panic as documented. Integer equivalence is exact; quantization and floating-point reconstruction can introduce error. Weight quantization follows the [BitNet absmean formulation](https://arxiv.org/html/2402.17764v1#S2.SS0.SSS0.Px1), with explicit zero handling instead of an epsilon denominator.

## References

eri builds on existing ideas in fixed-weight compilation and low-bit inference; it does not claim to invent them.

- [BitNet b1.58](https://arxiv.org/abs/2402.17764) and [BitNet.cpp](https://github.com/microsoft/BitNet)
- [da4ml](https://arxiv.org/abs/2507.04535)
- [ROVER](https://arxiv.org/abs/2406.12421)
- [Unrolling Ternary Neural Networks](https://arxiv.org/abs/1909.04509)
- [egg](https://github.com/egraphs-good/egg) and [Egglog](https://github.com/egraphs-good/egglog)
- [Luminal](https://github.com/luminal-ai/luminal)
