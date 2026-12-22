# Certified planar cut-rank integration

`expression::certified_planar_rank_integral` measures how much exact
flattening rank a structured tensor places across straight-line cuts at a
fixed integer placement. The report lists each cut, its exact rank, its
geometric mass, and its contribution to the whole integral:

**I = Σ (Crofton mass of cut A) × log₂(rank of A).**

The line measure is dθ dt / 2 for normals in [0, π). The report also includes
κ, the same geometry-only comparison factor as
[`planar_kappa_mst`](research/planar-kappa-reference.md#mst-backed-analyzer-development).
This certifies I, **not** the spectral cost S, a gap I−S, or an optimizing
placement. The [small two-term gap certificate](certified-planar-gaps.md)
is a separate result with more restrictive inputs.

## Run it

```sh
cargo run --locked --example certified_planar_rank
```

Four collinear sites lie at 0, 2, 5 and 9. One binary wire joins 0 to 5,
one quaternary wire joins 2 to 9, and the root is their product. The three
adjacent gaps have widths 2, 3, and 4; the exact ranks are 2, 8, and 4. The
reported interval contains 19 = 2×1 + 3×3 + 4×2.

## Scope and evidence

- The root uses 2–64 distinct sites. Both coordinates of every root site
  must be exactly representable as i32; fractional values or out-of-range
  integers are rejected rather than rounded. Unused arena sites are ignored.
- Cut masks use the canonical root order and always place bit zero on the
  indicated side. A positive true mass can have a zero lower endpoint.
- An exact rank is an arbitrary-limb integer within the caller's cap.
  Units, diagonals, lifts, independent products, full counted block sums and
  powers use the existing exact recurrences, without materializing dense
  tensors or expanding copies. The graph plan is reused across cuts.
- Geometry/site budget, graph budget and a shared exact-work budget are
  explicit. A failure returns a typed error and no partial report.

The exact sweep enumerates all open angular cells and gives exact separable
cuts with outward fixed-point mass intervals. The report converts those
mass endpoints via outward limb accumulation and the exact dyadic scale
2⁻³¹. The existing integer logarithm bounds `log₂(rank)`; for a wide rank it
uses bracketing leading integers and includes the exact power-of-two shift.
Outward nonnegative multiplication and addition then enclose each
contribution and their sum. In particular, no result depends on the platform
floating-point logarithm. Tests independently calibrate the mass of lines
separating a wire's endpoints by that wire's Euclidean length, verify
non-collinear products, and exercise 64 sites and wide ranks.
