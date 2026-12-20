# Projection gap sweep performance

## What changes

The sorted site IDs, exact projection ties, gap endpoints and width
arithmetic are unchanged. The sweep first produces eight gaps by testing
each cut directly. It then considers a switch only when at least 32 sorted
sites remain, at least eight indices exist, a bounded suffix probe finds at
least eight distinct projected positions, and nonsingleton supports contain
at least 256 entries. These empirical thresholds affect work, not results.
The iterator never builds an event cache if dropped before the switch.

For an index with first sorted position `a` and last position `b`, a gap
with `i` sites on its lower side is crossed exactly when `a < i ≤ b`.
The event path adds the index at `a` and removes it at `b`. It processes
all events from positions below `i` before yielding; equal projections
therefore never produce an intermediate rank. The active map is keyed by
index ID, so repeated supports, repeated cardinalities and cardinality-one
factors retain their original insertion order. Nonrepresentable widths
and rank overflow follow the same rules as on the direct path.

Let `s` be the total number of support entries, `m` the number of
nonsingleton indices, `n` the number of sites, and `a_i` the number of
crossing factors written for gap `i`. After sorting, event setup takes
`O(n+s)` time and `O(n+m)` extra space. The updates cost
`O(m log(m+1))` in total. Returning the owned factor lists still costs
`O(sum a_i)`, and evaluating each gap width still takes work. The
first eight direct scans cost up to `O(s)` each. A full direct scan
without switching has worst-case `O(ns)` support work, although
its per-support search can stop at an early crossing.

## Matched local benchmark

Both binaries used exactly the same [example](../examples/projection_gap_perf.rs)
on the pinned alpha.3 baseline `49b8f7a32fc7278a0e6334dfefe701810a3912be`
and this candidate. Linux x86_64, AMD EPYC 9V74, Rust 1.100.1, release profile.
Three interleaved pairs (baseline/candidate, candidate/baseline,
baseline/candidate), each with nine samples. The table shows medians of
the three per-run medians, in microseconds per scan. All 40 case/mode
combinations matched the output counts and digests (including endpoint
IDs, left counts, width bits and each factor in order).

| Fixture | Sites | Indices | Full baseline, µs | Full candidate, µs | Baseline / candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small sparse | 16 | 32 | 5.23 | 5.01 | 1.04× |
| Small dense | 16 | 64 | 8.51 | 8.28 | 1.03× |
| Medium sparse | 64 | 256 | 71.06 | 39.29 | 1.81× |
| Medium dense | 64 | 256 | 189.23 | 78.48 | 2.41× |
| Large sparse | 512 | 2048 | 3079.23 | 356.43 | 8.64× |
| Large dense | 512 | 768 | 16841.14 | 1894.69 | 8.89× |
| Large tied, 7 gaps | 512 | 2048 | 127.66 | 121.69 | 1.05× |
| Large tied tail, 15 gaps | 512 | 2048 | 196.55 | 188.97 | 1.04× |
| Large, four short indices | 512 | 4 | 196.92 | 195.03 | 1.01× |
| Large, no indices | 512 | 0 | 197.69 | 204.32 | 0.97× |

The first-gap and eight-gap paths did not initialize events. Their
timings varied in both directions, for example 148 to 161 µs for the
empty fixture's first gap and 521.6 to 528.0 µs for the large dense
eight-gap prefix. Stopping at gap nine can pay setup without enough further
gaps to amortize it: medium dense rose from 35.8 to 40.8 µs; large dense
from 564.3 to 693.2 µs. Dense full sweeps still emitted 244,955 factors,
so output materialization is not eliminated. These are synthetic
measurements on one host, not production or cross-platform speed claims.

To rerun from this branch in an existing checkout, use the same benchmark
source and compiler for both binaries:

```sh
git worktree add --detach ../adelica-projection-baseline 49b8f7a32fc7278a0e6334dfefe701810a3912be
cp examples/projection_gap_perf.rs ../adelica-projection-baseline/examples/
cargo build --locked --release --example projection_gap_perf
(cd ../adelica-projection-baseline && cargo build --locked --release --example projection_gap_perf)
../adelica-projection-baseline/target/release/examples/projection_gap_perf 9
target/release/examples/projection_gap_perf 9
```

Alternate execution order on repeat pairs and compare all CSV columns
except `median_ns` before comparing timings. The integration tests also
compare exact generated gap sequences to direct `cut_rank` and check
unrepresentable widths on both sides of the rank-one condition.
