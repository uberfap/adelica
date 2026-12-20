use super::super::storage::{DenseTensor, SparseTensor};
use super::{Error, Field, Limits, Resource};

const FIELDS: [Field; 3] = [Field::Rational, Field::F2, Field::F3];

fn determinant(a: &[i128], n: usize) -> i128 {
    if n == 0 {
        return 1;
    }
    let mut total = 0;
    for c in 0..n {
        let minor: Vec<_> = a[n..]
            .chunks_exact(n)
            .flat_map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(j, _)| *j != c)
                    .map(|(_, v)| *v)
            })
            .collect();
        let term = a[c] * determinant(&minor, n - 1);
        total += if c & 1 == 0 { term } else { -term };
    }
    total
}

fn minor_rank(a: &[i64], rows: usize, cols: usize, field: Field) -> usize {
    let extractions = |n: usize, order: usize| {
        (1usize..1usize << n)
            .filter(move |m| m.count_ones() as usize == order)
            .map(move |m| (0..n).filter(|i| ((m >> *i) & 1) == 1).collect::<Vec<_>>())
    };
    for n in (1..=rows.min(cols)).rev() {
        for rs in extractions(rows, n) {
            for cs in extractions(cols, n) {
                let minor: Vec<_> = rs
                    .iter()
                    .flat_map(|r| cs.iter().map(move |c| i128::from(a[r * cols + c])))
                    .collect();
                let d = determinant(&minor, n);
                let live = match field {
                    Field::Rational => d != 0,
                    Field::F2 => d.rem_euclid(2) != 0,
                    Field::F3 => d.rem_euclid(3) != 0,
                };
                if live {
                    return n;
                }
            }
        }
    }
    0
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn explicit_field_can_change_rank() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[3, 3], &[1, 1, 0, 1, 0, 1, 0, 1, 1], limits).unwrap();
    let a = a.flatten(&[true, false], limits).unwrap();
    assert_eq!(a.rank(Field::Rational, limits), Ok(3));
    assert_eq!(a.rank(Field::F2, limits), Ok(2));
    assert_eq!(a.rank(Field::F3, limits), Ok(3));

    let b = DenseTensor::new(
        &[4, 4],
        &[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0],
        limits,
    )
    .unwrap();
    let b = b
        .to_sparse(limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    assert_eq!(b.rank(Field::Rational, limits), Ok(4));
    assert_eq!(b.rank(Field::F2, limits), Ok(4));
    assert_eq!(b.rank(Field::F3, limits), Ok(3));
}

#[test]
fn exact_dense_and_sparse_ranks_match_independent_minors() {
    let mut state = 0x7169_197c_26d8_a64d;
    let limits = Limits::default();
    for case in 0_usize..720 {
        let rows = 1 + case % 5;
        let cols = 1 + case / 5 % 5;
        let mut a: Vec<_> = (0..rows * cols)
            .map(|_| (rng(&mut state) % 13) as i64 - 6)
            .collect();
        if case.checked_rem(3) == Some(0) {
            for value in a.iter_mut() {
                if rng(&mut state) & 3 != 0 {
                    *value = 0;
                }
            }
        }
        if case.checked_rem(5) == Some(0) && rows > 1 {
            for c in 0..cols {
                a[(rows - 1) * cols + c] = -2 * a[c];
            }
        }
        let dense = DenseTensor::new(&[rows, cols], &a, limits).unwrap();
        let sparse = dense
            .to_sparse(limits)
            .unwrap()
            .flatten(&[true, false], limits)
            .unwrap();
        let dense = dense.flatten(&[true, false], limits).unwrap();
        for field in FIELDS {
            let expected = Ok(minor_rank(&a, rows, cols, field));
            assert_eq!(
                dense.rank(field, limits),
                expected,
                "dense case {case} {field:?}"
            );
            assert_eq!(
                sparse.rank(field, limits),
                expected,
                "sparse case {case} {field:?}"
            );
        }
    }
}

fn scalar_binary_rank(a: &[i64], cols: usize) -> usize {
    let mut basis = vec![None; cols];
    let mut count = 0;
    for input in a.chunks_exact(cols) {
        let mut row: Vec<bool> = input.iter().map(|x| x.rem_euclid(2) != 0).collect();
        while let Some(c) = row.iter().position(|&x| x) {
            if let Some(p) = &basis[c] {
                for (x, y) in row.iter_mut().zip(p) {
                    *x ^= y;
                }
            } else {
                basis[c] = Some(row);
                count += 1;
                break;
            }
        }
    }
    count
}

#[test]
fn packed_binary_matches_scalar_reference_across_words() {
    let mut state = 0x0814_b115_9d65_dd23;
    let limits = Limits::default();
    for cols in [1_usize, 63, 64, 65, 127, 128, 129, 199] {
        let rows = 43;
        let mut entries: Vec<_> = (0..rows * cols).map(|_| rng(&mut state) as i64).collect();
        for c in 0..cols {
            entries[(rows - 1) * cols + c] = entries[c] ^ entries[cols + c];
            if c.checked_rem(11) != Some(0) {
                for row in entries.chunks_exact_mut(cols) {
                    row[c] &= !1;
                }
            }
        }
        let expected = Ok(scalar_binary_rank(&entries, cols));
        let input = DenseTensor::new(&[rows, cols], &entries, limits).unwrap();
        assert_eq!(
            input
                .flatten(&[true, false], limits)
                .unwrap()
                .rank(Field::F2, limits),
            expected
        );
        assert_eq!(
            input
                .to_sparse(limits)
                .unwrap()
                .flatten(&[true, false], limits)
                .unwrap()
                .rank(Field::F2, limits),
            expected
        );
    }
}

#[test]
fn field_zero_compaction_and_sparse_fill_admission() {
    let limits = Limits::default();
    let n = 64;
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push(([i, i], 1));
        entries.push(([i, (i + 1) % n], 2));
    }
    // A compact 64² buffer is smaller than the ambient matrix but would
    // exceed this workstream's chosen entry budget. Binary reduction removes
    // the second support and exposes a simple diagonal with no fill scratch.
    let a = SparseTensor::new(&[20_000, 20_000], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let strict = Limits {
        max_entries: 2 * n,
        ..limits
    };
    assert_eq!(a.rank(Field::F2, strict), Ok(n));
    assert_eq!(
        a.rank(Field::Rational, strict),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    assert_eq!(
        a.rank(Field::F3, strict),
        Err(Error::LimitExceeded(Resource::Entries))
    );

    let b = SparseTensor::new(
        &[4, 4],
        &[([0, 1], i64::MIN), ([1, 1], 6), ([3, 2], -12)],
        limits,
    )
    .unwrap()
    .flatten(&[true, false], limits)
    .unwrap();
    assert_eq!(b.rank(Field::Rational, limits), Ok(2));
    assert_eq!(b.rank(Field::F2, limits), Ok(0));
    assert_eq!(b.rank(Field::F3, limits), Ok(1));
}

#[test]
fn binary_byte_savings_do_not_change_logical_entry_admission() {
    let limits = Limits::default();
    let n = 65;
    let mut entries = vec![0; n * n];
    for i in 0..n {
        entries[i * n + i] = 1;
    }
    let a = DenseTensor::new(&[n, n], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let byte_cap = Limits {
        max_bytes: n * 2 * size_of::<u64>(),
        ..limits
    };
    assert_eq!(a.rank(Field::F2, byte_cap), Ok(n));
    assert_eq!(
        a.rank(Field::F3, byte_cap),
        Err(Error::LimitExceeded(Resource::Bytes))
    );
    let entry_cap = Limits {
        max_entries: n * n - 1,
        ..byte_cap
    };
    assert_eq!(
        a.rank(Field::F2, entry_cap),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    let work_cap = Limits {
        max_work: 0,
        ..limits
    };
    for field in FIELDS {
        assert_eq!(
            a.rank(field, work_cap),
            Err(Error::LimitExceeded(Resource::Work))
        );
    }
}

#[test]
fn rational_growth_overflow_does_not_substitute_modular_rank() {
    let limits = Limits::default();
    let m = i64::MAX;
    let a = DenseTensor::new(
        &[3, 3],
        &[
            m,
            m - 1,
            m - 2,
            -(m - 4),
            m - 8,
            m - 14,
            m - 18,
            -(m - 24),
            m - 30,
        ],
        limits,
    )
    .unwrap()
    .flatten(&[true, false], limits)
    .unwrap();
    assert_eq!(
        a.rank(Field::Rational, limits),
        Err(Error::ArithmeticOverflow)
    );
    assert_eq!(a.rank(Field::F2, limits), Ok(2));

    let b = DenseTensor::new(&[2, 2], &[m, m, m, -m], limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    assert_eq!(b.rank(Field::Rational, limits), Ok(2));
}

#[test]
fn scalar_and_trivial_flattenings_use_the_selected_field() {
    let limits = Limits::default();
    for (shape, mask) in [
        (&[][..], &[][..]),
        (&[1, 1][..], &[false, false][..]),
        (&[1, 1][..], &[true, true][..]),
    ] {
        let a = DenseTensor::new(shape, &[-6], limits).unwrap();
        let a = a.flatten(mask, limits).unwrap();
        assert_eq!(a.rank(Field::Rational, limits), Ok(1));
        assert_eq!(a.rank(Field::F2, limits), Ok(0));
        assert_eq!(a.rank(Field::F3, limits), Ok(0));
    }
}
