# Opt-in cubic pivot: matched cascade benchmark

Research-only benchmark for #129. Source it measures: `d50cf4a1ec06ed8e4337dca51131544aa3f2b7c0`. No dispatcher or release change.

```sh
cargo build --release --locked
rustc --edition 2024 -O tools/cubic_pivot_benchmark.rs --extern tensor_geometry=target/release/libtensor_geometry.rlib -L dependency=target/release/deps -o target/cubic_pivot_benchmark
./target/cubic_pivot_benchmark
```

AMD EPYC 9V74 cloud Linux x86_64, Rust 1.85.0, optimized build, default limits. Nine measured runs per arm after warmup, alternating evaluation order; matrix construction is untimed. The pivot arm includes the pivot's sparse scans and sort plus the same component/leaf/cycle rank backend as baseline. Every successful timed result is checked against the exact rank 2n+7 for n layers. A limit failure is printed separately, not used as a completed timing. No automatic candidate discovery is measured.

At 256 layers (1,567 input edges), representative median elapsed time:

| Field | Pivot sign | Baseline | One cubic pivot + baseline | Leaf pivots after cubic |
|---|---:|---:|---:|---:|
| ℚ | +1 | 2,504 μs | 76.7 μs | 518 |
| ℚ | −1 | 2,492 μs | 2,508 μs | 0 |
| F₃ | +1 | 359 μs | 77.8 μs | 518 |
| F₃ | −1 | 364 μs | 374 μs | 0 |

Repeat run: positive-case speedup about 33× over ℚ and 4.7× over F₃. Negative-case timing was approximately 1% slower over ℚ and 3–7% slower over F₃ across process runs. Both signs have exact rank 519. The positive pivot eliminates all 271,441 admitted fallback cells; the negative pivot still needs 270,400.

At 512 layers (3,103 edges), the positive pivot is the only arm to finish under the 1,000,000-cell per-block budget, in both fields. It peels 1,030 leaves, uses no fallback cells, and returns rank 1,031. The negative control still returns a typed block-budget error even after the pivot. These are synthetic data, not a population-wide speedup or a case for default candidate selection. They do support the opt-in caller-selected path.
