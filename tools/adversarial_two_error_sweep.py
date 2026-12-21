#!/usr/bin/env python3
"""Emit a deterministic Rust cutoff sweep, using no adelica computations.

Example from the guarded checkout:
    python3 tools/adversarial_two_error_sweep.py > tests/adversarial_gate_generated.rs
    cargo test --release --locked --test adversarial_gate_generated -- --nocapture
Do not commit the generated test. The baseline intentionally fails this
strict-domain test; guarded implementations must reject every outside case.
"""

from decimal import Decimal as D, localcontext
import math
import random
import struct

from adversarial_two_error_oracle import Case, absolute_sign, decimal_margin, sign


classify = """// Generated independent cutoff matrix.
use tensor_geometry::{FrobeniusResidual, Point, TensorProduct, TwoErrorDecomposition};
type Probe = (&'static [u32], u64, u64, bool, u64, i32);
const CASES: &[Probe] = &[
"""
TEST = """];

#[test]
fn no_false_acceptance_and_far_inside_controls_accept() {
    let a = Point::new(0.0, 0.0).unwrap();
    let b = Point::new(1.0, 0.0).unwrap();
    let (mut outside, mut far_inside, mut uncertain, mut uncertain_accepted) = (0, 0, 0, 0);
    for &(factors, bbits, qbits, is_log, bits, expectation) in CASES {
        let mut t = TensorProduct::new([a, b]);
        for &d in factors {
            t.add_index(&[0, 1], d).unwrap();
        }
        let x = f64::from_bits(bits);
        let residual = if is_log { FrobeniusResidual::Log2(x) } else { FrobeniusResidual::Absolute(x) };
        let result = t.evaluate_two_error_bound(TwoErrorDecomposition {
            residual,
            denominator_bits: bbits,
            congruence_bits: qbits,
        });
        let data = (factors, bbits, qbits, residual);
        match expectation {
            1 => { outside += 1; assert!(result.is_err(), "invalid accepted: {data:?}: {result:?}"); }
            -1 => { far_inside += 1; assert!(result.is_ok(), "comfortably valid rejected: {data:?}: {result:?}"); }
            _ => { uncertain += 1; uncertain_accepted += usize::from(result.is_ok()); }
        }
        if let Ok(value) = result { assert!(value.retained_fraction > 0.0); }
    }
    eprintln!("{outside} outside rejected, {far_inside} far-inside accepted, {uncertain} near-inside (accepted: {uncertain_accepted})");
}
"""


def float_bits(x):
    return int.from_bytes(struct.pack(">d", x), "big")


def cases():
    rng = random.Random(0xADE11CA)
    for i in range(96):
        fs = [rng.choice([2, 3, 5, 9, 16, 27, 225, (1 << 31) + 17])
              for _ in range(rng.randint(1, 5))]
        support = math.prod(fs)
        b, q = ((0, 1), (1, 4), ((1 << 64) - 1, 1), (1, (1 << 64) - 1),
                (rng.randint(1, 31), rng.randint(1, 31)),
                (rng.randrange(1 << 64), rng.randrange(1, 1 << 64)))[i % 6]
        with localcontext() as ctx:
            ctx.prec = 120
            log2 = D(2).ln()
            target = D(support).sqrt() * ((D(q) / D(b + q) * log2).exp() - 1) / 3
            threshold_log = target.ln() / log2
            controls = [
                (False, float(target), float(target * (1 - D(2) ** -24))),
                (True, float(threshold_log), float(threshold_log - D(2) ** -24)),
            ]
        for log, x, safely_below in controls:
            near = [x]
            a, z = x, x
            for _ in range(2):
                a, z = math.nextafter(a, -math.inf), math.nextafter(z, math.inf)
                near.extend([a, z])
            for value, far in [(v, False) for v in dict.fromkeys(near)] + [(safely_below, True)]:
                case = Case("seeded cutoff", support, b, q, value, log)
                if not log and b + q <= 64:
                    verdict = absolute_sign(case)
                else:
                    aa, bb = decimal_margin(case, 120), decimal_margin(case, 180)
                    # Reject any fixture that this independent reference
                    # cannot classify robustly, rather than invent a sign.
                    if sign(aa) != sign(bb) or abs(bb) < D("1e-95"):
                        continue
                    verdict = sign(bb)
                if far:
                    assert verdict < 0
                expected = 1 if verdict >= 0 else (-1 if far else 0)
                yield fs, b, q, log, value, expected


def main():
    print(classify, end="")
    for fs, b, q, log, x, expected in cases():
        print(f"    (&{fs}, {b}, {q}, {str(log).lower()}, 0x{float_bits(x):016x}, {expected}),")
    print(TEST, end="")


if __name__ == "__main__":
    main()
