#!/usr/bin/env python3
"""Independent unbounded-Q differential controls for a temporary Rust test."""

from fractions import Fraction
from random import Random
import sys


def rank_q(a, rows, columns):
    columns_data = [list(map(Fraction, a[j::columns])) for j in range(columns)]
    pivots = {}
    for original in columns_data:
        v = original
        if not any(v):
            continue
        while (i := next((i for i in range(rows) if v[i]), None)) is not None:
            if i not in pivots:
                pivots[i] = [x / v[i] for x in v]
                break
            v = [x - v[i] * y for x, y in zip(v, pivots[i])]
    return len(pivots)


def render(out):
    rng = Random(0x0401_1610_06)
    inputs = []
    for case in range(144):
        rows = rng.randint(4, 12)
        cols = rng.randint(5, 14)
        if case % 3 == 0:
            k = rng.randint(1, min(rows, cols))
            u = [[rng.randint(-2, 2) for _ in range(k)] for _ in range(rows)]
            v = [[rng.randint(-2, 2) for _ in range(cols)] for _ in range(k)]
            a = [sum(u[i][t] * v[t][j] for t in range(k)) for i in range(rows) for j in range(cols)]
        elif case % 3 == 1:
            a = [rng.randint(-2, 2) if rng.randrange(4) == 0 else 0 for _ in range(rows * cols)]
        else:
            a = [rng.randint(-3, 3) for _ in range(rows * cols)]
        inputs.append((a, rows, cols, rank_q(a, rows, cols), False))
    p = (1 << 63) - 1
    for case in range(32):
        rows = rng.randint(4, 7)
        cols = rng.randint(5, 8)
        a = [rng.randint(-2, 2) for _ in range(rows * cols)]
        for row_idx in range(0,rows,2):
            for col in range(cols):
                original = a[row_idx * cols + col]
                a[row_idx * cols + col] = original * (p // 2 - rng.randrange(30))
        inputs.append((a, rows, cols, rank_q(a, rows, cols), True))
    out.write("""use adelica::explicit::{DenseTensor,Error,Field,Limits};
#[test]
fn differential_q_rank_matches_unbounded_reference() {
    let l = Limits::default();
    let mut typed_overflow = 0;
    let inputs: &[(&[i64], usize, usize, usize, bool)] = &[
""")
    for a, rows, cols, r, huge in inputs:
        out.write(f"({a!r}.as_slice(), {rows}, {cols}, {r}, {str(huge).lower()}),\n")
    out.write("""    ];
    for &(a, rows, cols, expected, may_overflow) in inputs {
        let d = DenseTensor::new(&[rows, cols], a, l).unwrap();
        let m = d.flatten(&[true,false],l).unwrap();
        let s = d.to_sparse(l).unwrap().flatten(&[true,false],l).unwrap();
        for found in [m.rank(Field::Rational,l),s.rank(Field::Rational,l)] {
            match found {
                Ok(rank) => assert_eq!(rank,expected,"{rows}x{cols}; {a:?}"),
                Err(Error::ArithmeticOverflow) if may_overflow => typed_overflow+=1,
                Err(error) => panic!("unexpected {error:?}; {rows}x{cols}; {a:?}"),
            }
        }
    }
    println!("{} cases x two storage paths; {typed_overflow} typed high-range overflows",inputs.len());
}
""")


if __name__ == "__main__":
    render(sys.stdout)
