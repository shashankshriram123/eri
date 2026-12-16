# eri (எரி)

Tagline: **Burning intelligence into silicon.**

## Project context

eri is a hardware-aware optimizing compiler for extreme low-bit neural networks. It explores how knowing fixed model weights at compile time can enable efficient mathematical implementations, eventually producing specialized synthesizable Verilog circuits and optimized CUDA kernels.

Start with constant matrix-vector multiplication using ternary weights (−1, 0, +1), inspired by Microsoft's BitNet b1.58. The research question is: how much more efficient can inference become when the compiler knows the model's weights before execution?

This is primarily an educational and portfolio project for learning ML compilers, quantization, e-graphs, GPU programming, and hardware optimization, targeting engineering opportunities at Partcl (EDA), Luminal (ML compilers), and Lamb Labs (model-specific inference silicon). Research novelty is not an initial requirement.

## Planned architecture

1. Numerical engine: ternary matrix generation, absmean weight quantization, absmax activation quantization, integer arithmetic, scaling, and reference matrix-vector multiplication.
2. Compiler frontend: lower fixed weight matrices into an arithmetic IR.
3. Optimization engine: constant folding, arithmetic simplification, common subexpression elimination, graph rewriting, equality saturation, and hardware-aware cost models.
4. RTL backend: generate specialized synthesizable Verilog with weights encoded directly into computation.
5. GPU backend: optimized CUDA kernels, followed eventually by compiler-driven CUDA generation.
6. Verification and benchmarking: numerical correctness, circuit area and timing, GPU latency and throughput, memory consumption, and compiler runtime, compared with existing implementations where appropriate.

These are long-term goals, not authorization to implement them.

## Tools and environment

- Rust for the core compiler and numerical engine.
- egg or Egglog for e-graphs and equality saturation.
- Verilog, Yosys / ABC, and Icarus Verilog for hardware generation, synthesis, and simulation.
- CUDA / C++ for GPU kernels.
- Python / PyTorch for model extraction, experiments, and benchmarking where appropriate.
- Primary development on an Apple Silicon MacBook; NVIDIA hardware for later CUDA experiments.

## Initial milestone: v0.1

Accept small ternary matrices, lower matrix-vector operations into an IR, perform basic arithmetic and graph optimizations, emit synthesizable Verilog, verify against a Rust reference, and measure Yosys synthesis results. Basic e-graph optimization and an initial CUDA kernel follow this milestone. Do not attempt to compile an entire LLM initially.

## Collaboration and implementation rules

- Prioritize learning and understanding over producing large amounts of code.
- Keep the user heavily involved in engineering at every stage. Unless the user explicitly asks Codex to take over, implement only the skeleton for the requested step: minimal interfaces, signatures, and clearly marked TODOs as needed, leaving the substantive logic for the user to work through.
- Explain each skeleton's purpose, expected behavior, and relevant reasoning so the user can determine how to implement it. Offer incremental hints, review, debugging, and verification without supplying the full solution unasked.
- Implement features only when explicitly requested. Do not independently expand scope or change the roadmap.
- A separate ChatGPT conversation owns project planning, architecture decisions, and next steps. Codex primarily assists with implementation, debugging, testing, and repository management.
- When the user is implementing something themselves, provide hints and explanations before complete solutions.
- Explain the mathematical and architectural reasoning behind technical decisions.
- Keep implementations minimal, modular, and readable. Avoid premature abstractions, unnecessary dependencies, and placeholder modules.
- Code must be easy to read and explain simply. If justifying an implementation takes more than two sentences, it is too complicated: simplify it, split it into understandable parts, introduce a focused abstraction, or replace or remove it.
- Avoid hardcoded values and special-case behavior unless needed to handle an explicit edge case. Derive values from inputs or use appropriate parameters; document any necessary edge-case exception.
- Prioritize correctness before performance. Compiler optimization must not introduce additional numerical errors.
- Never claim performance improvements without measurements.
- Maintain reproducible tests and benchmarks as functionality is introduced.

## Current state

Stage 1 numerical engine is implemented for user review: synthetic generators, quantization and reconstruction, integer and float reference computations, a numerical demo, and active integration tests. The only dependency is `rand`; no IR, optimization passes, CUDA kernels, or Verilog generation are implemented. The user explicitly authorized completion of this numerical engine; future work still defaults to skeletons unless explicitly authorized.

## Learning resources and eventual baselines

Fixed-weight compilation and low-bit inference are existing fields; do not claim eri invented them.

- BitNet b1.58: https://arxiv.org/abs/2402.17764
- BitNet.cpp: https://github.com/microsoft/BitNet
- da4ml: https://arxiv.org/abs/2507.04535
- ROVER: https://arxiv.org/abs/2406.12421
- Unrolling Ternary Neural Networks: https://arxiv.org/abs/1909.04509
- egg: https://github.com/egraphs-good/egg
- Egglog: https://github.com/egraphs-good/egglog
- Luminal: https://github.com/luminal-ai/luminal
