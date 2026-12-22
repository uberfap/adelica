use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Limits, SmithNormalForm, SmithNormalFormError as Error,
    SmithNormalFormLimits, SmithNormalFormResource, SmithOperation, SmithOperationAxis,
    SparseMatrix, SparseTensor,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}

fn int(value: i128) -> BigInt {
    BigInt::from_i128(value, &mut budget()).unwrap()
}

fn dense(rows: usize, columns: usize, entries: &[i64]) -> DenseMatrix {
    let limits = Limits::default();
    DenseTensor::new(&[rows, columns], entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn sparse(rows: usize, columns: usize, entries: &[i64]) -> SparseMatrix {
    let limits = Limits::default();
    let coordinates: Vec<_> = entries
        .iter()
        .enumerate()
        .filter(|&(_, &value)| value != 0)
        .map(|(index, &value)| ([index / columns, index % columns], value))
        .collect();
    SparseTensor::new(&[rows, columns], &coordinates, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn factors(result: &SmithNormalForm) -> Vec<i128> {
    result
        .invariant_factors()
        .iter()
        .map(|factor| factor.try_to_i128().unwrap())
        .collect()
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

// Independent, exponential exact oracle: minors via Laplace expansion, then
// gcd of all k-minors. It does not use integer row operations or bigint.
fn minor(entries: &[i64], width: usize, rows: &[usize], columns: &[usize]) -> i128 {
    let Some((&row, other_rows)) = rows.split_first() else {
        return 1;
    };
    columns
        .iter()
        .enumerate()
        .map(|(k, &col)| {
            let other_columns: Vec<_> = columns.iter().copied().filter(|&c| c != col).collect();
            let sign = if k & 1 == 0 { 1 } else { -1 };
            sign * i128::from(entries[row * width + col])
                * minor(entries, width, other_rows, &other_columns)
        })
        .sum()
}

fn combinations(size: usize, count: usize) -> Vec<Vec<usize>> {
    (0..1_usize << size)
        .filter(|selection| selection.count_ones() as usize == count)
        .map(|selection| (0..size).filter(|i| selection & (1 << i) != 0).collect())
        .collect()
}

fn oracle(rows: usize, columns: usize, entries: &[i64]) -> Vec<i128> {
    let mut previous = 1;
    let mut result = Vec::new();
    for k in 1..=rows.min(columns) {
        let mut divisor = 0;
        for row_set in combinations(rows, k) {
            for column_set in combinations(columns, k) {
                divisor = gcd(divisor, minor(entries, columns, &row_set, &column_set));
            }
        }
        if divisor == 0 {
            break;
        }
        assert_eq!(divisor % previous, 0);
        result.push(divisor / previous);
        previous = divisor;
    }
    result
}

fn independent_replay(rows: usize, columns: usize, values: &[i64], result: &SmithNormalForm) {
    // Separate layout (nested rows) and machine-integer arithmetic. This test
    // helper is restricted to the small-input oracle, not the wide test below.
    let mut matrix: Vec<Vec<i128>> = values
        .chunks_exact(columns)
        .map(|row| row.iter().map(|&x| i128::from(x)).collect())
        .collect();
    for operation in result.operations() {
        use SmithOperation::{AddMultiple, Negate, Swap};
        use SmithOperationAxis::{Column, Row};
        match operation {
            Swap {
                axis: Row,
                first,
                second,
            } => matrix.swap(*first, *second),
            Swap {
                axis: Column,
                first,
                second,
            } => {
                for row in &mut matrix {
                    row.swap(*first, *second);
                }
            }
            Negate { axis: Row, index } => {
                for value in &mut matrix[*index] {
                    *value = -*value;
                }
            }
            Negate {
                axis: Column,
                index,
            } => {
                for row in &mut matrix {
                    row[*index] = -row[*index];
                }
            }
            AddMultiple {
                axis: Row,
                target,
                source,
                multiplier,
            } => {
                let q = multiplier.try_to_i128().unwrap();
                for col in 0..columns {
                    matrix[*target][col] += q * matrix[*source][col];
                }
            }
            AddMultiple {
                axis: Column,
                target,
                source,
                multiplier,
            } => {
                let q = multiplier.try_to_i128().unwrap();
                for row in &mut matrix {
                    row[*target] += q * row[*source];
                }
            }
        }
    }
    assert_eq!(matrix.len(), rows);
    let known = factors(result);
    for (r, row) in matrix.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            assert_eq!(
                value,
                if r == c {
                    *known.get(r).unwrap_or(&0)
                } else {
                    0
                }
            );
        }
    }
}

fn check_small(rows: usize, columns: usize, entries: &[i64]) {
    let limits = SmithNormalFormLimits::default();
    let dense = dense(rows, columns, entries);
    let sparse = sparse(rows, columns, entries);
    let result = dense.smith_normal_form(limits, &mut budget()).unwrap();
    let expected = oracle(rows, columns, entries);
    assert_eq!(result.shape(), (rows, columns));
    assert_eq!(result.rank(), expected.len());
    assert_eq!(factors(&result), expected, "{rows}x{columns}: {entries:?}");
    assert_eq!(
        result,
        sparse.smith_normal_form(limits, &mut budget()).unwrap()
    );
    independent_replay(rows, columns, entries, &result);
    for status in [
        dense.verify_smith_normal_form(
            result.invariant_factors(),
            result.operations(),
            limits,
            &mut budget(),
        ),
        sparse.verify_smith_normal_form(
            result.invariant_factors(),
            result.operations(),
            limits,
            &mut budget(),
        ),
    ] {
        status.unwrap();
    }
}

#[test]
fn exhaustive_and_seeded_rectangular_cases_agree_with_gcd_of_minors() {
    for mut key in 0..3_usize.pow(6) {
        let entries = [(); 6].map(|()| {
            let value = [-2, 0, 3][key % 3];
            key /= 3;
            value
        });
        check_small(2, 3, &entries);
    }
    let mut state = 0xb761_d2a8_fd08_f099_u64;
    for rows in 1..=4 {
        for columns in 1..=4 {
            for _ in 0..25 {
                let entries: Vec<_> = (0..rows * columns)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state % 17) as i64 - 8
                    })
                    .collect();
                check_small(rows, columns, &entries);
            }
        }
    }
}

#[test]
fn matched_determinant_and_entry_gcd_do_not_fix_middle_invariant() {
    let limits = SmithNormalFormLimits::default();
    let a = dense(3, 3, &[6, 0, 0, 0, 10, 0, 0, 0, 15]);
    let b = dense(3, 3, &[1, 0, 0, 0, 1, 0, 0, 0, 900]);
    assert_eq!(
        factors(&a.smith_normal_form(limits, &mut budget()).unwrap()),
        [1, 30, 30]
    );
    assert_eq!(
        factors(&b.smith_normal_form(limits, &mut budget()).unwrap()),
        [1, 1, 900]
    );
    check_small(4, 2, &[0, -6, 0, 12, 0, 0, 0, 18]);
    check_small(2, 5, &[0; 10]);
    check_small(1, 1, &[i64::MIN]);
}

#[test]
fn bigint_coefficients_and_results_are_not_clamped_to_i128() {
    let n = i64::MAX;
    let matrix = dense(3, 3, &[n, 0, 0, 0, n - 1, 0, 0, 0, n - 2]);
    let limits = SmithNormalFormLimits::default();
    let result = matrix.smith_normal_form(limits, &mut budget()).unwrap();
    assert_eq!(&result.invariant_factors()[..2], &[int(1), int(1)]);
    assert_eq!(
        result.invariant_factors()[2]
            .to_decimal(&mut budget())
            .unwrap(),
        "784637716923335094969050127519550606919189611815754530810"
    );
    matrix
        .verify_smith_normal_form(
            result.invariant_factors(),
            result.operations(),
            limits,
            &mut budget(),
        )
        .unwrap();
    let mut tight = BigIntBudget::new(BigIntLimits {
        max_limbs: 2,
        ..BigIntLimits::default()
    });
    assert_eq!(
        matrix.smith_normal_form(limits, &mut tight),
        Err(Error::Arithmetic(BigIntError::LimbLimit))
    );
}

#[test]
fn verifier_refuses_forged_diagonal_or_tape_entries() {
    let limits = SmithNormalFormLimits::default();
    let matrix = dense(2, 3, &[1, 0, 0, 0, 2, 1]);
    let verify = |factors: &[BigInt], tape: &[SmithOperation]| {
        matrix.verify_smith_normal_form(factors, tape, limits, &mut budget())
    };
    assert_eq!(
        verify(&[int(1), int(2)], &[]),
        Err(Error::ReplayMismatch { row: 1, column: 2 })
    );
    assert_eq!(
        verify(&[int(1)], &[]),
        Err(Error::ReplayMismatch { row: 1, column: 1 })
    );
    assert_eq!(
        verify(&[int(2), int(3)], &[]),
        Err(Error::InvalidInvariantFactor { index: 1 })
    );
    assert_eq!(
        verify(&[int(-1)], &[]),
        Err(Error::InvalidInvariantFactor { index: 0 })
    );
    assert_eq!(
        verify(&[int(0)], &[]),
        Err(Error::InvalidInvariantFactor { index: 0 })
    );
    assert_eq!(
        verify(&[int(1), int(1), int(1)], &[]),
        Err(Error::InvalidInvariantFactor { index: 2 })
    );
    for bad in [
        SmithOperation::Swap {
            axis: SmithOperationAxis::Row,
            first: 0,
            second: 2,
        },
        SmithOperation::Swap {
            axis: SmithOperationAxis::Column,
            first: 1,
            second: 1,
        },
        SmithOperation::Negate {
            axis: SmithOperationAxis::Column,
            index: 3,
        },
        SmithOperation::AddMultiple {
            axis: SmithOperationAxis::Row,
            target: 0,
            source: 0,
            multiplier: int(-1),
        },
        SmithOperation::AddMultiple {
            axis: SmithOperationAxis::Column,
            target: 0,
            source: 2,
            multiplier: int(0),
        },
    ] {
        assert_eq!(
            verify(&[int(1), int(1)], &[bad]),
            Err(Error::InvalidOperation { operation_index: 0 })
        );
    }
    let result = matrix.smith_normal_form(limits, &mut budget()).unwrap();
    let different = dense(2, 3, &[1, 0, 0, 0, 2, -1]);
    assert_ne!(
        different.verify_smith_normal_form(
            result.invariant_factors(),
            result.operations(),
            limits,
            &mut budget()
        ),
        Ok(())
    );
}

#[test]
fn every_resource_cap_is_typed_and_no_partial_result_escapes() {
    let limits = SmithNormalFormLimits::default();
    let matrix = sparse(2, 3, &[1, 0, 0, 0, 2, 1]);
    let result = matrix.smith_normal_form(limits, &mut budget()).unwrap();
    for (tight, resource) in [
        (
            SmithNormalFormLimits {
                max_rows: 1,
                ..limits
            },
            SmithNormalFormResource::Rows,
        ),
        (
            SmithNormalFormLimits {
                max_columns: 2,
                ..limits
            },
            SmithNormalFormResource::Columns,
        ),
        (
            SmithNormalFormLimits {
                max_entries: 5,
                ..limits
            },
            SmithNormalFormResource::Entries,
        ),
        (
            SmithNormalFormLimits {
                max_operations: result.operations().len() - 1,
                ..limits
            },
            SmithNormalFormResource::Operations,
        ),
    ] {
        assert_eq!(
            matrix.smith_normal_form(tight, &mut budget()),
            Err(Error::LimitExceeded(resource))
        );
        assert_eq!(
            matrix.verify_smith_normal_form(
                result.invariant_factors(),
                result.operations(),
                tight,
                &mut budget()
            ),
            Err(Error::LimitExceeded(resource))
        );
    }
    for (limit, resource) in [
        (
            BigIntLimits {
                max_bytes: 0,
                ..BigIntLimits::default()
            },
            BigIntError::ByteLimit,
        ),
        (
            BigIntLimits {
                max_work: 0,
                ..BigIntLimits::default()
            },
            BigIntError::WorkLimit,
        ),
    ] {
        assert_eq!(
            matrix.smith_normal_form(limits, &mut BigIntBudget::new(limit)),
            Err(Error::Arithmetic(resource))
        );
        assert_eq!(
            matrix.verify_smith_normal_form(
                result.invariant_factors(),
                result.operations(),
                limits,
                &mut BigIntBudget::new(limit)
            ),
            Err(Error::Arithmetic(resource))
        );
    }
    let mut ample = budget();
    matrix.smith_normal_form(limits, &mut ample).unwrap();
    let mut shared = BigIntBudget::new(BigIntLimits {
        max_work: ample.work_used(),
        ..BigIntLimits::default()
    });
    matrix.smith_normal_form(limits, &mut shared).unwrap();
    assert_eq!(
        matrix.smith_normal_form(limits, &mut shared),
        Err(Error::Arithmetic(BigIntError::WorkLimit))
    );
}
