# Certified planar cost experiment

Refs #75 and #66. This standalone research package is excluded from the
production crate, unpublished, and dependency-free beyond the existing
local `adelica` library. It does not change ordinary binary64 estimates.

It supplies tight finite dyadic intervals for distances, outward bounds for
convex-hull half-perimeters, rigorous positive integer logarithms, and
enclosures for checked planar expression plans. Arithmetic does not depend
on the rounding of platform transcendental functions. Mixed full-block
sums can give wide enclosures rather than falsely tight estimates.
It distinguishes proved overflow from failure to certify a finite upper
bound. See [the derivation and limitations](PROOF.md).

From the repository root:

```sh
cd experiments/certified-costs
cargo test --workspace --locked
cargo build --locked --release --example probe
python tools/independent_probe.py target/release/examples/probe
```

Append `.exe` to the probe path on Windows when needed. The standalone
workspace does not alter root manifests, features, or release metadata.
